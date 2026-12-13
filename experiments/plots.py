#!/usr/bin/env python3
"""Every figure in the paper, plus the sensitivity table, from results/*.csv (no simulation).

    python -m experiments.plots           # all figures + table, prints a layout audit
    python -m experiments.plots 2 3       # just some

Writes results/figures/<name>.{pdf,png}; each PDF is exactly its printed width
(3.5 in single column, 7.16 in double column). Shared style: experiments/style.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402

from experiments import style as ps  # noqa: E402
from experiments.summary import with_slowdown  # noqa: E402
from experiments.sensitivity import gmean  # noqa: E402

RESULTS = ROOT / "results"
KB = [1, 2, 4, 8, 16, 32]
SW = [("fifo", False), ("flush", False), ("fifo", True), ("flush", True)]


def _short(f: str) -> str:
    return f.split("/", 1)[1] if "/" in f else f


def load():
    main = pd.read_csv(RESULTS / "main.csv")
    fc = pd.read_csv(RESULTS / "fifo_chain.csv")
    cl = pd.read_csv(RESULTS / "cliff.csv")
    tr = pd.read_csv(RESULTS / "traces.csv")
    return main, fc, cl, tr


def real(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.source == "real"]


# =======================================================================================
# Fig. 1
# =======================================================================================
def fig1(main: pd.DataFrame) -> dict:
    """Chaining is what makes the software cache viable: it cuts the Embench geo-mean slowdown
    from ~7-9x to ~2x vs a same-size HW cache, but code that can't be chained (returns, very
    short blocks) stays far from the paper's ~10% target."""
    sw = with_slowdown(real(main))
    sw = sw[(sw.block_size == 16) & (sw.area_scale == 1.0) & sw.policy.isin(["fifo", "flush"])]
    sw["kb"] = sw.hw_equiv_bytes / 1024

    fig, axes = plt.subplots(1, 4, figsize=(ps.DOUBLE, 2.3), layout="constrained",
                             gridspec_kw={"width_ratios": [1.6, 1, 1, 1]})
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03)
    a = axes[0]
    for pol, ch in SW:
        d = sw[(sw.policy == pol) & (sw.chaining == ch)].groupby("kb").slowdown.apply(gmean)
        a.plot(d.index, d.values, label=ps.series_label(pol, ch), **ps.policy_style(pol, ch))
    med = sw[(sw.policy == "flush") & (sw.chaining)].groupby("kb").slowdown.median()
    a.plot(med.index, med.values, color=ps.COLORS["ref"], ls=":", lw=0.9, zorder=1)
    ps.direct_label(a, med.index[-1], med.values[-1], "median", ps.COLORS["ref"], dx=3, dy=0)
    ps.kb_axis(a)
    ps.log_axis(a, "y", ticks=(1, 2, 5, 10))
    a.set_ylim(0.9, 14)
    a.set_xlim(0.85, 58)
    ps.ref_line(a, y=1.0)
    ps.ref_line(a, y=1.1, ls=":", text="HW = 1, paper \u2248 1.1\u00d7", where="left", text_offset=(2, 0.5))
    a.set_ylabel("Slowdown vs. HW cache (\u00d7, log scale)")
    a.set_xlabel("Capacity (KB)")
    nc = gmean(sw[(sw.policy == "flush") & (~sw.chaining) & (sw.kb == 4)].slowdown)
    chv = gmean(sw[(sw.policy == "flush") & (sw.chaining) & (sw.kb == 4)].slowdown)
    a.annotate("", xy=(4, chv * 1.08), xytext=(4, nc * 0.92),
               arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#333333"})
    a.text(4.5, np.sqrt(nc * chv), f"chaining:\n{nc:.1f}\u00d7 \u2192 {chv:.1f}\u00d7",
           fontsize=ps.SMALL_PT, va="center", ha="left", color="#333333")
    a.text(0.03, 0.97, "Embench geo-mean (19 benchmarks)", transform=a.transAxes, ha="left",
           va="top", fontsize=ps.SMALL_PT, color=ps.COLORS["text2"])
    ps.panel_label(a, "(a)")

    cases = [("embench/matmult-int", "(b)", "matmult-int: loop kernel\n\u2192 reaches HW (FIFO = Flush)", "tl"),
             ("embench/crc32", "(c)", "crc32: 33% returns\n\u2192 unchainable (FIFO = Flush)", "tl"),
             ("embench/nsichneu", "(d)", "nsichneu: 2.2-instr blocks\n\u2192 padding; HW improves", "br")]
    for ax, (bench, lab, note, where) in zip(axes[1:], cases):
        d0 = sw[sw.workload == bench]
        for pol, ch in SW:
            d = d0[(d0.policy == pol) & (d0.chaining == ch)].sort_values("kb")
            ax.plot(d.kb, d.slowdown, **ps.policy_style(pol, ch))
        ps.kb_axis(ax)
        ps.log_axis(ax, "y", ticks=(1, 2, 5, 10, 20, 50))
        ax.set_ylim(0.9, 90)
        ax.set_xlim(0.85, 40)
        ps.ref_line(ax, y=1.0)
        ps.ref_line(ax, y=1.1, ls=":")
        x, y, ha, va = (0.04, 0.97, "left", "top") if where == "tl" else (0.97, 0.06, "right", "bottom")
        ax.text(x, y, note, transform=ax.transAxes, ha=ha, va=va,
                fontsize=ps.SMALL_PT, color=ps.COLORS["text2"], linespacing=1.1)
        ax.set_xlabel("Capacity (KB)")
        ps.panel_label(ax, lab)
        if ax is not axes[1]:
            ax.sharey(axes[1])
            ax.tick_params(labelleft=False)
    axes[1].set_ylabel("Slowdown vs. HW (\u00d7, log scale)")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper left", ncol=4, borderaxespad=0.0, handlelength=2.2)
    return ps.save(fig, "fig1_slowdown_vs_capacity")


# =======================================================================================
# Fig. 2
# =======================================================================================
def fig2(main: pd.DataFrame, tr: pd.DataFrame) -> dict:
    """Chaining removes 1-4 orders of magnitude of cache-manager calls on most benchmarks;
    the exceptions are explained by returns or by thrashing."""
    d = real(main)
    d = d[(d.sram_bytes == 4096) & (d.block_size == 16) & (d.area_scale == 1.0)].copy()
    d["pki"] = 1000 * d.invocations / d.instr_executed
    f = d[d.policy == "fifo"].pivot_table(index="workload", columns="chaining", values="pki")
    cov = d[(d.policy == "fifo") & d.chaining].set_index("workload").chain_coverage
    fl = d[(d.policy == "flush") & d.chaining].set_index("workload").pki
    f["red"] = f[False] / f[True]
    f = f.sort_values("red")                      # largest reduction at the top
    t = tr.set_index("benchmark")

    fig, ax = plt.subplots(figsize=(ps.SINGLE, 3.4), layout="constrained")
    y = np.arange(len(f))
    c = ps.COLORS["fifo"]
    ax.hlines(y, f[True], f[False], color="#AAAAAA", lw=0.8, zorder=1)
    ax.plot(f[False], y, **{**ps.policy_style("fifo", False), "linestyle": "none"},
            label="FIFO, no chain", zorder=3)
    ax.plot(f[True], y, **{**ps.policy_style("fifo", True), "linestyle": "none"},
            label="FIFO + chain", zorder=3)
    ax.plot(fl.reindex(f.index), y, ls="none", marker="|", color=ps.COLORS["flush"], ms=6, mew=1.1,
            label="Flush + chain", zorder=4)
    ax.set_yticks(y, [_short(w) for w in f.index])
    ax.tick_params(axis="y", length=0)
    ps.log_axis(ax, "x", ticks=(0.01, 0.1, 1, 10, 100, 1000))
    ax.set_xlim(0.004, 1000)
    ax.set_ylim(-0.7, len(f) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Manager calls per 1K instr. (log scale)")
    tf = ax.get_yaxis_transform()
    for yi, w in zip(y, f.index):
        r = f.loc[w, "red"]
        txt = f"{r:,.0f}\u00d7" if r >= 10 else f"{r:.1f}\u00d7"
        if r < 3:
            why = []
            if t.loc[w, "ret_or_indirect_frac"] > 0.1:
                why.append(f"returns {100 * t.loc[w, 'ret_or_indirect_frac']:.0f}%")
            if cov[w] < 0.2:
                why.append("thrashing")
            if why:
                txt += f" ({', '.join(why)})"
        ax.text(1.02, yi, txt, transform=tf, va="center", ha="left", fontsize=ps.SMALL_PT,
                color=ps.COLORS["text2"], clip_on=False)
    ax.text(1.02, len(f) - 0.3, "reduction", transform=tf, va="bottom", ha="left",
            fontsize=ps.SMALL_PT, color=ps.COLORS["text2"], style="italic")
    fig.legend(loc="outside upper left", ncol=3, handlelength=1.2, columnspacing=0.9,
              borderaxespad=0.0, handletextpad=0.4)
    return ps.save(fig, "fig2_manager_calls")


# =======================================================================================
# Fig. 3
# =======================================================================================
CAT_C = [  # (label, columns, color, hatch)
    ("execution", ["cyc_exec", "cyc_inserted", "cyc_chained"], "#CCCCCC", None),
    ("manager hits", ["cyc_mgr_hit", "cyc_prescreen"], "#7FA7C9", None),
    ("misses", ["cyc_miss"], "#2B5F8A", None),
    ("chain bookkeeping", ["cyc_chain_create", "cyc_fifo_record", "cyc_unchain"], "#D55E00", "//////"),
    ("flush", ["cyc_flush"], "#E6A85C", None),
]


def fifo_chain_4k(fc: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Rows of fifo_chain.csv at 4 KB, B = 16, chaining on, one per (workload, variant)."""
    f = real(fc)
    f = f[(f.sram_bytes == 4096)]
    hw = f[f.policy == "hw"].drop_duplicates("workload").set_index("workload").cycles
    f = f[(f.block_size == 16) & (f.chaining) & (f.indirect_prescreen == False)]  # noqa: E712
    var = np.select([(f.policy == "fifo") & (f.fifo_chain_mode == "paper") & (f.fifo_slot_full == "abort"),
                     (f.policy == "fifo") & (f.fifo_chain_mode == "paper") & (f.fifo_slot_full == "replace"),
                     (f.policy == "fifo") & (f.fifo_chain_mode == "unlimited"),
                     f.policy == "flush"], ["abort", "replace", "unlimited", "flush"], "other")
    f = f.assign(variant=var)
    f = f[f.variant != "other"].drop_duplicates(["workload", "variant"])
    return f, hw


def h4_table(fc: pd.DataFrame) -> pd.DataFrame:
    f, _ = fifo_chain_4k(fc)
    c = f.pivot_table(index="workload", columns="variant", values="cycles")
    t = pd.DataFrame({"abort_over_unlimited": c["abort"] / c["unlimited"],
                      "abort_over_flush": c["abort"] / c["flush"],
                      "replace_over_abort": c["replace"] / c["abort"]})
    t.index = [_short(w) for w in t.index]
    return t


def fig3(fc: pd.DataFrame) -> dict:
    """FIFO's single back-pointer slot is harmless on most benchmarks; where it rejects many
    chains (ud, md5sum, qrduino, sglib-combined) FIFO pays up to 2.2x more cycles and Flush wins."""
    f, hw = fifo_chain_4k(fc)
    t = h4_table(fc)
    keep = t[(t.abort_over_unlimited > 1.02) | (t.abort_over_flush > 1.05)]
    keep = keep.sort_values("abort_over_flush")          # largest FIFO penalty at the top
    variants = [("abort", "FIFO, 1 slot"), ("unlimited", "FIFO, unlimited"), ("flush", "Flush")]
    nb, gap = len(variants), 0.6
    plt.rcParams["hatch.color"] = "white"
    plt.rcParams["hatch.linewidth"] = 0.6
    fig, ax = plt.subplots(figsize=(ps.SINGLE, 3.6), layout="constrained")
    yc = []
    for gi, bench in enumerate(keep.index):
        base = gi * (nb + gap)
        yc.append(base + (nb - 1) / 2)
        for vi, (v, vname) in enumerate(variants):
            row = f[(f.workload == "embench/" + bench) & (f.variant == v)].iloc[0]
            y = base + (nb - 1 - vi)
            left = 0.0
            for lab, cols, col, hatch in CAT_C:
                w = row[cols].sum() / hw["embench/" + bench]
                ax.barh(y, w, left=left, height=0.86, color=col, edgecolor="white", linewidth=0.3,
                        hatch=hatch, label=lab if (gi == 0 and vi == 0) else None)
                left += w
            parts = []
            if gi == len(keep) - 1:     # variant names on the top group only
                parts.append(vname)
            if v == "abort":            # coverage of both FIFO variants, one label per group
                cu = f[(f.workload == "embench/" + bench) & (f.variant == "unlimited")].chain_coverage.iloc[0]
                parts.append(f"cov. {row.chain_coverage:.2f} (unlim. {cu:.2f})")
            if parts:
                ax.text(left + 0.08, y, ": ".join(parts), va="center", ha="left",
                        fontsize=ps.MIN_PT, color=ps.COLORS["text2"])
    ax.set_yticks(yc, list(keep.index))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(keep) * (nb + gap) - gap - 0.4)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, None)
    ax.set_xlabel("Cycles \u00f7 HW cycles (\u00d7)")
    ax.axvline(1.0, color=ps.COLORS["ref"], lw=0.6, zorder=1)
    ax.annotate("HW = 1", (1.0, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 1),
                textcoords="offset points", ha="center", va="bottom", fontsize=ps.SMALL_PT,
                color=ps.COLORS["ref"])
    h, lab = ax.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2]       # column-major fill -> rows: exec, hits, misses / bookkeeping, flush
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="outside upper left", ncol=3,
               handlelength=1.2, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.0)
    return ps.save(fig, "fig3_fifo_chain_overhead")


# =======================================================================================
# Fig. 4
# =======================================================================================
GRAY_RAMP = {1024: "#B0B0B0", 4096: "#6E6E6E", 16384: "#1A1A1A"}   # light -> dark = small -> large
GRAY_MARK = {1024: "^", 4096: "o", 16384: "s"}


def block_size_data(main: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sw = with_slowdown(real(main))
    sw = sw[(sw.area_scale == 1.0) & sw.chaining & sw.policy.isin(["fifo", "flush"])]
    best = sw.groupby(["sram_bytes", "block_size", "workload"]).slowdown.min().reset_index()
    g = best.groupby(["sram_bytes", "block_size"]).slowdown.apply(gmean).unstack()
    four = sw[(sw.sram_bytes == 4096) & (sw.policy == "fifo")]
    pad = four.groupby("block_size").padding_overhead.mean()      # mean over benchmarks
    return g, pad


def fig4(main: pd.DataFrame) -> dict:
    """Embench basic blocks average ~5 instructions, so most of every cache block is padding;
    B = 8 and B = 16 tie, and B = 32 loses."""
    g, pad = block_size_data(main)
    Bs = [8, 16, 32]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.SINGLE, 2.4), layout="constrained",
                               gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(Bs))
    for kb in (1024, 4096, 16384):
        y = g.loc[kb, Bs].values
        a.plot(x, y, color=GRAY_RAMP[kb], lw=1.4, marker=GRAY_MARK[kb], ms=3.8)
        ps.direct_label(a, x[-1], y[-1], f"{kb // 1024} KB", "#222222", dx=4)
    a.set_xticks(x, [str(B) for B in Bs])
    a.set_xlim(-0.3, len(Bs) - 0.4)
    a.set_ylim(1.0, None)
    a.set_xlabel("Block size $B$ (instr.)")
    a.set_ylabel("Slowdown vs. HW (\u00d7, geo-mean)")
    ps.panel_label(a, "(a)")

    useful = 1 - pad.loc[Bs].values
    over = pad.loc[Bs].values
    b.bar(x, useful, width=0.62, color="#2B5F8A", label="useful instr.")
    b.bar(x, over, width=0.62, bottom=useful, color="#D9D9D9", label="padding + jumps")
    for xi, u, o in zip(x, useful, over):
        b.text(xi, u + o / 2, f"{100 * o:.0f}%", ha="center", va="center", fontsize=ps.SMALL_PT,
               color="#222222")
        b.text(xi, u / 2, f"{100 * u:.0f}%", ha="center", va="center", fontsize=ps.SMALL_PT,
               color="white")
    b.set_xticks(x, [str(B) for B in Bs])
    b.set_ylim(0, 1)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    b.set_xlabel("Block size $B$ (instr.)")
    b.set_ylabel("Loaded slots at 4 KB (%)")
    ps.panel_label(b, "(b)")
    fig.legend(*b.get_legend_handles_labels(), loc="outside upper right", ncol=2,
               handlelength=1.0, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.0)
    return ps.save(fig, "fig4_block_size")


# =======================================================================================
# Fig. 5
# =======================================================================================
def cliff_data(cl: pd.DataFrame):
    c = cl.copy()
    c["body"] = c.workload.str.extract(r"body_instr=(\d+)").astype(int)
    c["cpi"] = c.cycles / c.instr_executed
    sw = c[(c.policy != "hw") & (c.block_size == 16)]
    hw = c[c.policy == "hw"].sort_values("body")
    sram = int(c.sram_bytes.iloc[0])
    nominal = sram // 4
    fc = sw[(sw.policy == "fifo") & sw.chaining].sort_values("body")
    floor = fc.cpi.min()
    below = fc[fc.cpi < 1.5 * floor].body.max()               # last body before the cliff
    r = fc[fc.body == below].iloc[0]
    useful_per_slot = 1 - r.overhead_slots_loaded / r.slots_loaded
    eff = nominal * useful_per_slot
    return sw, hw, nominal, eff, below, useful_per_slot


def fig5(cl: pd.DataFrame) -> dict:
    """The software cache falls off its cliff at ~40% of its nominal capacity, because padding
    inflates the loop's footprint; the HW cache degrades only past 100%, and gradually."""
    sw, hw, nominal, eff, below, ups = cliff_data(cl)
    fig, ax = plt.subplots(figsize=(ps.SINGLE, 2.3), layout="constrained")
    ax.axvspan(eff, nominal, color="#F2F2F2", zorder=0, lw=0)
    ax.axvline(nominal, color=ps.COLORS["ref"], lw=0.7, zorder=1)
    ax.axvline(eff, color=ps.COLORS["ref"], lw=0.7, ls=(0, (4, 2)), zorder=1)
    series = [("fifo", True), ("flush", True), ("fifo", False)]
    ends = {}
    for pol, ch in series:
        d = sw[(sw.policy == pol) & (sw.chaining == ch)].sort_values("body")
        ax.plot(d.body, d.cpi, **{**ps.policy_style(pol, ch), "markersize": 3.0})
        ends[(pol, ch)] = d.cpi.iloc[-1]
    ax.plot(hw.body, hw.cpi, **{**ps.policy_style("hw"), "markersize": 3.0})
    ps.log_axis(ax, "y", ticks=(1, 2, 5, 10, 20))
    ax.set_ylim(0.9, 30)
    ax.set_xlim(0, 2048)
    ax.set_xticks([0, 512, 1024, 1536, 2048])
    ax.set_xlabel("Loop body size (instr.)")
    ax.set_ylabel("Cycles per useful instr. (log scale)")
    # direct labels at the right end; the three SW lines end within 25% of each other, so
    # spread the labels and draw short leaders
    xe = 2048
    spots = {("fifo", True): 27.0, ("flush", True): 17.5, ("fifo", False): 11.5}
    for (pol, ch), yl in spots.items():
        st = ps.policy_style(pol, ch)
        ax.annotate(ps.series_label(pol, ch), (xe, ends[(pol, ch)]), xytext=(xe + 90, yl),
                    textcoords="data", color=st["color"], fontsize=ps.SMALL_PT, va="center",
                    ha="left", annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": st["color"],
                                "shrinkA": 0, "shrinkB": 1})
    ps.direct_label(ax, xe, hw.cpi.iloc[-1], "HW 2-way", ps.COLORS["hw"], dx=6)
    ax.text(eff + 25, 4.2, f"SW effective\n\u2248 {eff:.0f} instr.", fontsize=ps.SMALL_PT,
            color=ps.COLORS["ref"], ha="left", va="center", linespacing=1.05)
    ax.text(nominal + 25, 1.75, f"nominal capacity\n({nominal} instr.)", fontsize=ps.SMALL_PT,
            color=ps.COLORS["ref"], ha="left", va="center", linespacing=1.05)
    return ps.save(fig, "fig5_loop_cliff")


# =======================================================================================
# Table 1
# =======================================================================================
CONCL = [  # (column, short label for a 3.5 in column)
    ("slowdown", "SW\\,/\\,HW slowdown"),
    ("fifo_flush_chain", "FIFO\\,/\\,Flush, chain"),
    ("fifo_flush_nochain", "FIFO\\,/\\,Flush, no chain"),
    ("chain_speedup_fifo", "Chain speedup, FIFO"),
    ("chain_speedup_flush", "Chain speedup, Flush"),
    ("best_B", "Best $B$"),
]
PARAM_TEX = {"mgr_miss_extra": "miss", "chained_jump": "jump", "unchain": "unchain",
             "flush": "flush", "hw_miss": "HW miss", "dram_latency": "DRAM",
             "fifo_chain_record": "rec."}
PARAM_LONG = {"miss": "manager miss extra", "jump": "chained jump", "unchain": "unchain",
              "flush": "flush", "HW miss": "HW miss penalty", "DRAM": r"DRAM latency (26 vs.\ 60)",
              "rec.": r"FIFO chain record (24 vs.\ 12)"}


def table1(main: pd.DataFrame) -> dict:
    """Every numeric conclusion keeps its direction across all swept cost settings; only the
    best block size moves (8 -> 16 from chained jump x1.5), and 8 vs 16 is a near-tie."""
    sens = pd.read_csv(RESULTS / "sensitivity.csv")
    fp = pd.read_csv(RESULTS / "sensitivity_flip_points.csv")
    fl = pd.read_csv(RESULTS / "sensitivity_flips.csv")
    base = sens[sens.param == "baseline"].iloc[0]
    sw = sens[sens.param != "baseline"]
    g, _ = block_size_data(main)
    gap = 100 * (g.loc[4096, 16] / g.loc[4096, 8] - 1)     # B = 16 vs B = 8 at the baseline
    rows, report = [], {}
    for col, label in CONCL:
        b = base[col]
        if col == "best_B":
            bs = f"{int(b)}"
            rng = r"\,--\,".join(str(v) for v in sorted(sw[col].astype(int).unique()))
            moved = sw[sw[col].astype(int) != int(b)].param.unique()
            big = ", ".join(PARAM_TEX[p] for p in moved) or "--"
        else:
            bs = f"{b:.2f}"
            rng = rf"{sw[col].min():.2f}\,--\,{sw[col].max():.2f}"
            dev = sw.assign(d=(sw[col] - b).abs()).groupby("param").d.max()
            big = rf"{PARAM_TEX[dev.idxmax()]} ({100 * dev.max() / b:.0f}\%)"
        within = bool(fl[f"flip_{col}"].any())
        f = fp[fp.conclusion == col].dropna(subset=["flips_above_factor"])
        f = f.sort_values("flips_above_factor")
        flip = "Y" if within else "N"
        if len(f):
            r = f.iloc[0]
            flip += rf" (\texttimes{r.flips_above_factor:.3g} {PARAM_TEX[r.param]})"
        rows.append(rf"{label} & {bs} & {rng} & {big} & {flip} \\")
        report[col] = {"baseline": bs, "range": rng, "largest": big, "flip": flip}
    abbrev = "; ".join(f"{k} = {v}" for k, v in PARAM_LONG.items())
    tex = (r"""% Generated by experiments/plots.py (table1); do not edit by hand.
\begin{table}[t]
\centering
\caption{Sensitivity of the conclusions to the assumed cycle costs (Embench geo-mean, 4\,KB, $B{=}16$).}
\label{tab:sensitivity}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Conclusion & Base & Min--max\textsuperscript{a} & Largest swing & Flips?\textsuperscript{b} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\columnwidth}{\scriptsize
\textsuperscript{a}\,Over every swept setting: each cost scaled \texttimes0.5--\texttimes4, or set to its alternative value.
Costs: """ + abbrev + r""".
\textsuperscript{b}\,A flip is the slowdown crossing 1.10 (H1), a ratio crossing 1, or best $B$ changing. Y/N: flips inside the swept range. In parentheses: the smallest factor (scan \texttimes1/16--\texttimes64) at which it flips.
Best $B$ moves from 8 to 16 at chained jump \texttimes1.5, but at the baseline $B{=}8$ and $B{=}16$ are within """
           + f"{gap:.1f}" + r"""\,\% of each other: a near-tie, not a fragile result.}
\end{table}
""")
    ps.OUT.mkdir(parents=True, exist_ok=True)
    out = ps.OUT / "table1_sensitivity.tex"
    out.write_text(tex)
    report["best_B_gap_pct"] = round(gap, 2)
    report["path"] = str(out)
    return report


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "table": table1}


def main(argv=None) -> int:
    ps.apply_style()
    data = load()
    main_df, fc, cl, tr = data
    args = {"1": (main_df,), "2": (main_df, tr), "3": (fc,), "4": (main_df,), "5": (cl,), "table": (main_df,)}
    which = (list(argv) if argv is not None else sys.argv[1:]) or list(FIGS)
    reports = {}
    for k in which:
        reports[k] = FIGS[k](*args[k])
    print(json.dumps(reports, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
