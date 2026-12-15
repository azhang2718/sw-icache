"""Chaining, returns/indirect jumps and indirect pre-screening (plan 4.3-4.5).

Chaining patches a direct CFI so it jumps straight to the destination's SRAM
slot, bypassing the manager on later executions.  Modeled the way [1]/[2]
implement it:

**Flush** -- chain every direct transfer whose destination is resident
(``chain_create`` cycles).  No tracking: a flush discards every chain at once.

**FIFO, paper mode** --

* *older -> newer* (source loaded before destination): the source is always
  evicted first, so the chain never needs undoing; create it unrecorded.
* *newer -> older*: the destination may be evicted while the source is still
  resident, so the chain must be recorded in the destination's **single**
  back-pointer slot ([2] 6.2, Fig. 6-3).  Slot empty -> record it.  Slot full
  -> ``abort`` (don't chain) or ``replace`` (unchain the old source, record the
  new one).
* every FIFO chain decision costs ``fifo_chain_record`` cycles ("up to 24
  additional cycles", [1] 2.3.3), whether or not the chain is recorded.
* on eviction, if the block's back-pointer slot is occupied, unchain that one
  source (``unchain`` cycles).  Its own outgoing chains disappear with it.

**FIFO, unlimited mode** -- an idealized variant with a full reverse map (any
number of incoming chains per block, never rejected), charging ``unchain`` per
link.  Used only to measure what the one-slot restriction costs.

**Returns / indirect jumps** always enter the manager and are never chained
([2] 4.1.2).  With ``indirect_prescreen`` each indirect site remembers up to 3
recent targets ([1] 2.3.3); a match costs 3 cycles ([2] 7.1.5).
"""
from __future__ import annotations

from .config import SimConfig
from .manager import CacheManager
from .partition import Partition
from .policies.base import ReplacementPolicy
from .stats import Stats

PRESCREEN_WAYS = 3


class ChainingManager(CacheManager):
    def __init__(self, cfg: SimConfig, part: Partition, policy: ReplacementPolicy, stats: Stats,
                 n_slots: int | None = None) -> None:
        super().__init__(cfg, part, policy, stats, n_slots)
        self.chaining = cfg.chaining
        self.prescreen = cfg.indirect_prescreen
        # FIFO-specific bookkeeping only applies when blocks are evicted one at a time.
        self.fifo = cfg.policy == "fifo"
        self.unlimited = cfg.fifo_chain_mode == "unlimited"
        self.replace = cfg.fifo_slot_full == "replace"
        self.chains: dict[int, set[int]] = {}      # src -> chained destinations (<= 2)
        self.backptr: dict[int, int] = {}          # dst -> recorded src (paper mode, one slot)
        self.incoming: dict[int, set[int]] = {}    # dst -> recorded srcs (unlimited mode)
        self.recorded_as_src: dict[int, set[int]] = {}  # src -> dsts holding a record of it
        self.sites: dict[int, list[tuple[int, int]]] = {}  # indirect site -> [(dst, load seq)]

    # ---- transfers --------------------------------------------------------------------
    def direct_transfer(self, src: int | None, dst: int) -> None:
        if self.chaining:
            outs = self.chains.get(src)
            if outs is not None and dst in outs:  # patched jmp, mgr never sees it
                self.stats.chained += 1
                return
            self.invoke(src, dst)
            if src is not None:
                self.try_chain(src, dst)
        else:
            self.invoke(src, dst)

    def indirect_transfer(self, src: int | None, dst: int) -> None:
        if self.prescreen and src is not None:
            site = self.sites.get(src)
            if site is not None:
                lut = self.lut
                for d, sq in site:
                    # same load seq => blk wasn't evicted+reloaded since we saw it
                    if d == dst and d in lut and self.policy.load_order(d) == sq:
                        self.stats.prescreen_hits += 1
                        return
            self.invoke(src, dst)
            if src in self.lut:  # remember this target at the site (MRU first)
                entry = (dst, self.policy.load_order(dst))
                lst = [e for e in (site or []) if e[0] != dst]
                lst.insert(0, entry)
                self.sites[src] = lst[:PRESCREEN_WAYS]
            return
        self.invoke(src, dst)

    # ---- chain creation ---------------------------------------------------------------
    def try_chain(self, src: int, dst: int) -> None:
        lut = self.lut
        if src not in lut or dst not in lut:
            return  # a flush (or FIFO evicting the source itself) removed it
        st = self.stats
        st.chain_attempts += 1
        if not self.fifo:  # flush: just chain it
            self._link(src, dst)
            return
        st.fifo_chain_decisions += 1
        order = self.policy.load_order
        if src == dst or order(src) < order(dst):
            st.chains_old_to_new += 1      # source leaves first: never needs undoing
            self._link(src, dst)
            return
        # newer -> older: must be recorded
        if self.unlimited:
            self.incoming.setdefault(dst, set()).add(src)
            self.recorded_as_src.setdefault(src, set()).add(dst)
            st.chains_recorded += 1
            self._link(src, dst)
            return
        old = self.backptr.get(dst)
        if old is None:
            st.chains_recorded += 1
        elif not self.replace:
            st.chains_rejected_slot_full += 1
            return
        else:
            st.chains_replaced += 1
            self._unlink(old, dst)
            st.unchains += 1
            self._drop_record(old, dst)
        self.backptr[dst] = src
        self.recorded_as_src.setdefault(src, set()).add(dst)
        self._link(src, dst)

    def _link(self, src: int, dst: int) -> None:
        self.chains.setdefault(src, set()).add(dst)
        self.stats.chains_created += 1

    def _unlink(self, src: int, dst: int) -> None:
        outs = self.chains.get(src)
        if outs is not None:
            outs.discard(dst)
            if not outs:
                del self.chains[src]

    def _drop_record(self, src: int, dst: int) -> None:
        r = self.recorded_as_src.get(src)
        if r is not None:
            r.discard(dst)
            if not r:
                del self.recorded_as_src[src]

    # ---- eviction hooks ---------------------------------------------------------------
    def _before_evict(self, cb: int) -> None:
        st = self.stats
        # undo recorded chains *into* the evicted block
        if self.unlimited:
            srcs = self.incoming.pop(cb, None)
            if srcs:
                for s in srcs:
                    self._unlink(s, cb)
                    self._drop_record(s, cb)
                st.unchains += len(srcs)
        else:
            s = self.backptr.pop(cb, None)
            if s is not None:
                self._unlink(s, cb)
                self._drop_record(s, cb)
                st.unchains += 1
        # its own outgoing chains disappear with it
        self.chains.pop(cb, None)
        # records naming it as a source are stale now (can't happen under FIFO order,
        # since a recorded source is always newer than its destination; kept for safety)
        for d in self.recorded_as_src.pop(cb, ()):
            if self.backptr.get(d) == cb:
                del self.backptr[d]
            inc = self.incoming.get(d)
            if inc is not None:
                inc.discard(cb)
        self.sites.pop(cb, None)

    def _after_flush(self) -> None:
        self.chains.clear()
        self.backptr.clear()
        self.incoming.clear()
        self.recorded_as_src.clear()
        self.sites.clear()

    def check(self) -> None:
        super().check()
        lut = self.lut
        for s, outs in self.chains.items():
            assert s in lut, f"chain source {s} not resident"
            for d in outs:
                assert d in lut, f"chain {s}->{d}: destination not resident"
        for d, s in self.backptr.items():
            assert d in lut and s in lut and d in self.chains.get(s, ())
        assert all(len(v) <= 2 for v in self.chains.values()), "a block has at most 2 chainable exits"
