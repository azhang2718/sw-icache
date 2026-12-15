"""Chaining + indirect prescreen (plan 4.3-4.5).

Chain = patch a direct CFI to jump straight to dst's SRAM slot, skipping the mgr.

- Flush: chain anything resident, no tracking (flush wipes all chains anyway)
- FIFO paper mode: old->new never needs undoing; new->old goes in dst's single
  back-ptr slot ([2] 6.2). slot full -> abort or replace. every decision costs
  fifo_chain_record ([1] 2.3.3)
- FIFO unlimited: full reverse map, only to measure what the 1-slot limit costs
- rets / indirect jumps never chain ([2] 4.1.2); prescreen keeps 3 recent
  targets per site ([1] 2.3.3)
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
        # stale records w/ it as src (shouldn't happen under FIFO, just in case)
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
