#!/usr/bin/env python3
"""Regenerate every figure and the summary table from results/*.csv (plan 8.4).

Figures (results/figures/*.png and .pdf):

1. fig1_slowdown_vs_capacity  -- slowdown vs HW across capacity, per policy, chaining on/off
2. fig2_invocations           -- manager invocations with/without chaining (log scale)
3. fig3_fifo_chain_breakdown  -- FIFO chaining bookkeeping (plan 8.2)
4. fig4_block_size            -- slowdown, miss rate, padding overhead vs B at equal SRAM
5. fig5_cliff                 -- synthetic loop thrashing cliff
6. fig6_sensitivity           -- tornado plots of each tracked conclusion
7. summary.md                 -- headline numbers and hypotheses vs [1]/[2]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.sensitivity import NUMERIC, family_gmean, gmean  # noqa: E402

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"

# Reference categorical palette (dataviz skill), assigned by entity in fixed order.
C = {"fifo": "#257de0", "flush": "#f47230", "hw": "#00b894", "opt": "#6a4ce2",
     "infinite": "#ee7fac"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
POLICY_LABEL = {"fifo": "FIFO", "flush": "Flush", "hw": "HW 2-way", "opt": "OPT", "infinite": "Infinite"}
FAMILIES = ["mixed", "call_ret", "branchy", "phased", "sequential"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 5, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.titlesize": 10, "axes.titleweight": "bold",
})


def logfmt(ax, axis: str = "y") -> None:
    """Plain numbers on a log axis (1, 2, 5, 10 ...) instead of 10^x."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def load(name: str) -> pd.DataFrame | None:
    p = RESULTS / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def families_in(df: pd.DataFrame) -> list[str]:
    fams = [f for f in FAMILIES if f in set(df.family)]
    return sorted(set(df.loc[df.source == "real", "family"])) + fams


def primary(df: pd.DataFrame) -> pd.DataFrame:
    """Real traces are the main evidence when present (plan 5.1); else synthetic."""
    return df[df.source == "real"] if (df.source == "real").any() else df


def short(f: str) -> str:
    return f.split("/", 1)[1] if "/" in f else f


def with_slowdown(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the HW cycles at the same (HW-equivalent) capacity -> slowdown column."""
    hw = df[df.policy == "hw"][["workload", "seed", "sram_bytes", "cycles"]].rename(
        columns={"sram_bytes": "hw_equiv_bytes", "cycles": "hw_cycles"})
    sw = df[df.policy != "hw"].merge(hw, on=["workload", "seed", "hw_equiv_bytes"], how="left")
    sw["slowdown"] = sw["cycles"] / sw["hw_cycles"]
    return sw


def agg(df: pd.DataFrame, by: list[str], col: str) -> pd.DataFrame:
    """Per family: geo-mean and min/max over seeds; 'all': geo-mean over family geo-means."""
    g = df.groupby(by + ["family"])[col].agg([gmean, "min", "max"]).reset_index()
    allf = g.groupby(by)["gmean"].apply(gmean).reset_index()
    allf["family"] = "all"
    allf["min"] = allf["max"] = allf["gmean"]
    return pd.concat([g, allf], ignore_index=True)


# ---------------------------------------------------------------------------------------
def fig1(main: pd.DataFrame) -> None:
    sw = with_slowdown(main)
    sw = sw[sw.block_size == 16]
    real = sorted(set(main.loc[main.source == "real", "family"]))
    panels = []  # (title, frame, family-or-'all')
    if real:
        panels.append(("Embench (geo-mean)", sw[sw.source == "real"], "all"))
    panels.append(("synthetic (geo-mean)", sw[sw.source == "synthetic"], "all"))
    for f in ["embench/nsichneu", "embench/statemate", "embench/crc32", "embench/wikisort"]:
        if f in real:
            panels.append((short(f), sw, f))
    if not real:
        panels += [(f, sw, f) for f in families_in(main)]
    n = len(panels)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 3.0 * rows), sharex=True, squeeze=False)
    variants = [("fifo", True, 1.0, "-", "o"), ("flush", True, 1.0, "-", "s"),
                ("fifo", False, 1.0, "--", "o"), ("flush", False, 1.0, "--", "s"),
                ("fifo", True, 1.25, ":", "^"), ("opt", False, 1.0, "-.", "D")]
    for ax, (title, frame, fam) in zip(axes.flat, panels):
        for pol, ch, scale, ls, mk in variants:
            d = frame[(frame.policy == pol) & (frame.chaining == ch) & (frame.area_scale == scale)]
            if d.empty:
                continue
            a = agg(d, ["hw_equiv_bytes"], "slowdown")
            a = a[a.family == fam].sort_values("hw_equiv_bytes")
            x = a.hw_equiv_bytes / 1024
            lab = f"{POLICY_LABEL[pol]}{' + chain' if ch else ', no chain'}{' (1.25x area)' if scale != 1 else ''}"
            if pol == "opt":
                lab = "OPT bound (no chain)"
            ax.plot(x, a["gmean"], ls=ls, marker=mk, color=C[pol], label=lab)
            if fam != "all" and not fam.startswith("embench/"):
                ax.fill_between(x, a["min"], a["max"], color=C[pol], alpha=0.12, lw=0)
        ax.axhline(1.0, color=TEXT2, lw=1)
        ax.axhline(1.1, color=TEXT2, lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        logfmt(ax)
        ax.set_title(title)
        ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("cycles / HW cycles")
    for ax in axes[-1, :]:
        ax.set_xlabel("capacity (KB, HW-equivalent)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Fig. 1  Software I-cache slowdown vs a same-size 2-way HW I-cache (B = 16)",
                 y=1.09, fontweight="bold")
    save(fig, "fig1_slowdown_vs_capacity")


def fig2(main: pd.DataFrame, sram=4096) -> None:
    d = main[main.policy.isin(["fifo", "flush"]) & (main.block_size == 16) & (main.sram_bytes == sram)
             & (main.area_scale == 1.0)].copy()
    d["inv_pki"] = 1000 * d.invocations / d.instr_executed
    fams = families_in(primary(main))
    bars = [("fifo", False), ("fifo", True), ("flush", False), ("flush", True)]
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(fams) + 2), 3.4))
    w = 0.2
    for i, (pol, ch) in enumerate(bars):
        vals, lo, hi = [], [], []
        for f in fams:
            v = d[(d.family == f) & (d.policy == pol) & (d.chaining == ch)].inv_pki
            vals.append(gmean(v))
            lo.append(max(0.0, gmean(v) - v.min()))
            hi.append(max(0.0, v.max() - gmean(v)))
        x = np.arange(len(fams)) + (i - 1.5) * w
        ax.bar(x, vals, w * 0.9, yerr=[lo, hi], color=C[pol], alpha=1.0 if ch else 0.45,
               hatch=None if ch else "//", edgecolor="white", linewidth=0.5, capsize=2,
               error_kw={"elinewidth": 0.8, "ecolor": TEXT2},
               label=f"{POLICY_LABEL[pol]} {'with' if ch else 'without'} chaining")
    ax.set_yscale("log")
    logfmt(ax)
    ax.set_xticks(range(len(fams)), [short(f) for f in fams], rotation=40 if len(fams) > 6 else 0,
                  ha="right" if len(fams) > 6 else "center")
    ax.set_ylabel("manager invocations / 1K instr")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    ax.set_title(f"Fig. 2  Manager invocations with and without chaining ({sram // 1024} KB, B = 16)",
                 pad=40)
    save(fig, "fig2_invocations")


BREAK_CATS = [("exec", "useful instr"), ("inserted", "inserted jumps"), ("mgr_hit", "manager hits"),
              ("miss", "misses"), ("chain_create", "chain create"), ("fifo_record", "FIFO record"),
              ("unchain", "unchain"), ("flush", "flush")]


def _fig3_row(fc, sram, ax, ax2, fams, legend):
    d = fc[fc.sram_bytes == sram].copy()
    hw = d[d.policy == "hw"].set_index(["workload", "seed"])["cycles"]
    d = d[d.policy != "hw"].copy()
    d["hw"] = d.set_index(["workload", "seed"]).index.map(hw)
    d["variant"] = np.where(d.policy == "flush", "Flush",
                            "FIFO " + d.fifo_chain_mode.astype(str) + np.where(
                                d.fifo_chain_mode == "paper", "/" + d.fifo_slot_full.astype(str), ""))
    order = ["FIFO paper/abort", "FIFO paper/replace", "FIFO unlimited", "Flush"]
    tag = {"FIFO paper/abort": "abort", "FIFO paper/replace": "replace",
             "FIFO unlimited": "unlim.", "Flush": "Flush"}
    w = 0.2
    tot = d.assign(t=d.cycles / d.hw).groupby(["family", "variant"]).t.mean().groupby("family").max()
    tops = sorted(tot.values)
    cap = None
    if len(tops) > 2 and tops[-1] > 3 * tops[-2]:      # one outlier would flatten everything else
        cap = tops[-2] * 1.35
    for vi, v in enumerate(order):
        dd = d[d.variant == v]
        bottom = np.zeros(len(fams))
        x = np.arange(len(fams)) + (vi - 1.5) * w
        for ci, (cat, lab) in enumerate(BREAK_CATS):
            vals = np.array([(dd[dd.family == f][f"cyc_{cat}"] / dd[dd.family == f]["hw"]).mean()
                             for f in fams])
            ax.bar(x, vals, w * 0.92, bottom=bottom, color=SERIES[ci], edgecolor="white", linewidth=0.6,
                   label=lab if (vi == 0 and legend) else None)
            bottom += vals
        for xi, b in zip(x, bottom):
            if cap is not None and b > cap:
                ax.text(xi, cap, f"{b:.0f}x", ha="center", va="bottom", fontsize=6, color=TEXT,
                        rotation=90, fontweight="bold")
            else:
                ax.text(xi, b, tag[v], ha="center", va="bottom", fontsize=6, color=TEXT2, rotation=90)
    rot = 40 if len(fams) > 6 else 0
    ax.set_xticks(range(len(fams)), [short(f) for f in fams], rotation=rot, ha="right" if rot else "center")
    ax.set_ylabel("cycles / HW cycles")
    ax.set_ylim(0, (cap * 1.15) if cap is not None else ax.get_ylim()[1] * 1.12)
    ax.set_title(f"{sram // 1024} KB: cycle breakdown (chaining on, B = 16)", loc="left")
    x = np.arange(len(fams))
    for off, v, col, alpha, hatch in [(-0.27, "FIFO paper/abort", C["fifo"], 1, None),
                                      (0, "FIFO unlimited", C["fifo"], 0.45, "//"),
                                      (0.27, "Flush", C["flush"], 1, None)]:
        dd = d[d.variant == v]
        ax2.bar(x + off, [dd[dd.family == f].chain_coverage.mean() for f in fams], 0.26, color=col,
                alpha=alpha, hatch=hatch, edgecolor="white", label=v if legend else None)
    ax2.set_xticks(x, [short(f) for f in fams], rotation=60 if len(fams) > 6 else 30, ha="right")
    ax2.set_ylabel("chained / direct transfers")
    ax2.set_ylim(0, 1)
    ax2.set_title(f"{sram // 1024} KB: chain coverage", loc="left")


def fig3(fc: pd.DataFrame, sizes=(4096, 32768)) -> None:
    fc = primary(fc)
    fams = families_in(fc)
    sizes = [s for s in sizes if s in set(fc.sram_bytes)]
    wide = len(fams) > 6
    fig, axes = plt.subplots(len(sizes), 2, figsize=(16 if wide else 11, 3.6 * len(sizes)),
                             gridspec_kw={"width_ratios": [3, 1.3]}, squeeze=False)
    for i, s in enumerate(sizes):
        _fig3_row(fc, s, axes[i, 0], axes[i, 1], fams, legend=(i == 0))
    h, l = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 1].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), fontsize=8)
    fig.suptitle("Fig. 3  Where FIFO's chaining overhead goes", fontweight="bold", y=1.05)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig3_fifo_chain_breakdown")


def fig4(main: pd.DataFrame) -> None:
    sw = with_slowdown(primary(main))
    sw = sw[(sw.area_scale == 1.0) & sw.policy.isin(["fifo", "flush"]) & (sw.chaining == True)]  # noqa: E712
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    sizes = [1024, 4096, 16384]
    styles = {1024: (":", "^"), 4096: ("-", "o"), 16384: ("--", "s")}
    for ax, col, lab in zip(axes, ["slowdown", "miss_rate", "padding_overhead"],
                            ["cycles / HW cycles", "miss rate (misses / transfers)",
                             "padding + inserted-jump slots / slots loaded"]):
        for pol in ("fifo", "flush"):
            for s in sizes:
                d = sw[(sw.policy == pol) & (sw.sram_bytes == s)]
                a = agg(d, ["block_size"], col)
                a = a[a.family == "all"].sort_values("block_size")
                ls, mk = styles[s]
                ax.plot(a.block_size, a["gmean"], ls=ls, marker=mk, color=C[pol],
                        label=f"{POLICY_LABEL[pol]} {s // 1024} KB")
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32], ["8", "16", "32"])
        ax.set_xlabel("block size B (instructions)")
        ax.set_ylabel(lab)
        if col == "slowdown":
            ax.set_yscale("log")
            logfmt(ax)
    axes[0].legend(fontsize=7, ncol=2)
    src = "Embench" if (main.source == "real").any() else "synthetic"
    fig.suptitle(f"Fig. 4  Block size at equal SRAM bytes (chaining on, geo-mean over {src})",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "fig4_block_size")


def fig5(cl: pd.DataFrame) -> None:
    d = cl.copy()
    d["body"] = d.workload.str.extract(r"body_instr=(\d+)").astype(int)
    d["cpi"] = d.cycles / d.instr_executed
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for pol, ch, ls in [("fifo", True, "-"), ("flush", True, "-"), ("fifo", False, "--"),
                        ("flush", False, "--"), ("hw", False, "-")]:
        dd = d[(d.policy == pol) & (d.chaining == ch)].sort_values("body")
        ax.plot(dd.body, dd.cpi, ls=ls, marker="o", color=C[pol],
                label=f"{POLICY_LABEL[pol]}{' + chain' if ch and pol != 'hw' else ''}")
    sram = int(d.sram_bytes.iloc[0])
    ax.set_yscale("log")
    logfmt(ax)
    ax.axvline(sram // 4, color=TEXT2, lw=1)
    ax.annotate(f"SRAM capacity = {sram // 4} instr", (sram // 4, 1), xytext=(4, 0),
                textcoords="offset points", xycoords=("data", "axes fraction"), va="top",
                color=TEXT2, fontsize=8)
    ax.set_xlabel("loop body size (instructions)")
    ax.set_ylabel("cycles per useful instruction")
    ax.legend(fontsize=7, ncol=3, loc="center right", bbox_to_anchor=(1.0, 0.62))
    ax.set_title(f"Fig. 5  Loop thrashing cliff ({sram // 1024} KB SRAM, B = 16)")
    save(fig, "fig5_cliff")


SENS_TITLES = {"slowdown": "(a) SW/HW slowdown", "fifo_flush_chain": "(b) FIFO/Flush, chaining",
               "fifo_flush_nochain": "(b) FIFO/Flush, no chaining",
               "chain_speedup_fifo": "(c) chaining speedup, FIFO",
               "chain_speedup_flush": "(c) chaining speedup, Flush"}


def fig6(sens: pd.DataFrame) -> None:
    base = sens[sens.param == "baseline"].iloc[0]
    params = [p for p in sens.param.unique() if p != "baseline"]
    # one fixed parameter order for every panel (they share the y axis): by total relative swing
    swing = {p: sum((sens[sens.param == p][c].max() - sens[sens.param == p][c].min()) / abs(base[c])
                    for c in NUMERIC) for p in params}
    params.sort(key=lambda p: swing[p])
    fig, axes = plt.subplots(1, len(NUMERIC), figsize=(13, 3.2), sharey=True)
    for ax, c in zip(axes, NUMERIC):
        for i, p in enumerate(params):
            v = sens[sens.param == p][c]
            lo, hi = v.min(), v.max()
            ax.barh(i, max(hi - lo, 1e-9), left=lo, height=0.6, color=C["fifo"], alpha=0.85)
        ax.set_yticks(range(len(params)), params)
        ax.axvline(base[c], color=TEXT, lw=1)
        if c.startswith("fifo_flush") or c.startswith("chain_speedup"):
            ax.axvline(1.0, color="#ec4647", lw=1, ls=":")
        ax.set_title(SENS_TITLES[c], fontsize=9)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Fig. 6  Sensitivity of each conclusion to the cost constants "
                 "(bars: range over x0.5-x4 or the alternative values; black: baseline; red: flip line)",
                 fontweight="bold", y=1.04, fontsize=9)
    fig.tight_layout()
    save(fig, "fig6_sensitivity")


# ---------------------------------------------------------------------------------------
def summary(main, fc, cl, sens_out) -> str:
    sw = with_slowdown(main)
    sw1 = sw[sw.area_scale == 1.0]
    lines = ["# Results summary", "",
             "Generated by `experiments/plots.py` from `results/*.csv`. "
             + ("Real traces: Embench-IoT on RISC-V (rv64g), captured under qemu-riscv64, 10M instructions "
                "from `main`. Synthetic workloads (5 seeds) follow each table."
                if (main.source == "real").any() else
                "Synthetic workloads only (no real traces captured)."), ""]
    # H1
    b = sw1[(sw1.block_size == 16) & (sw1.chaining == True)]  # noqa: E712
    t = []
    for fam in families_in(main):
        row = [fam]
        for s in (1024, 4096, 16384, 32768):
            d = b[(b.family == fam) & (b.sram_bytes == s)]
            best = d.groupby(["workload", "seed"]).slowdown.min()
            row.append(f"{gmean(best):.2f}")
        t.append(row)
    real = b[b.source == "real"]
    if len(real):
        row = ["**Embench geo-mean**"]
        for s in (1024, 4096, 16384, 32768):
            row.append(f"**{gmean(real[real.sram_bytes == s].groupby('workload').slowdown.min()):.2f}**")
        t.insert(len(set(real.family)), row)
    lines += ["## H1: slowdown vs a same-size 2-way HW cache (best SW policy, chaining, B=16)", "",
              "| family | 1 KB | 4 KB | 16 KB | 32 KB |", "|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in t]
    # H2
    d = main[(main.block_size == 16) & (main.area_scale == 1.0) & main.policy.isin(["fifo", "flush"])]
    piv = d.pivot_table(index=["family", "workload", "seed", "policy", "sram_bytes"], columns="chaining",
                        values="invocations").reset_index()
    piv["reduction"] = piv[False] / piv[True]
    lines += ["", "## H2: manager-invocation reduction from chaining (no-chain / chain), B=16", "",
              "| family | policy | 1 KB | 4 KB | 32 KB |", "|---|---|---|---|---|"]
    for fam in families_in(main):
        for pol in ("fifo", "flush"):
            r = [fam, POLICY_LABEL[pol]]
            for s in (1024, 4096, 32768):
                v = piv[(piv.family == fam) & (piv.policy == pol) & (piv.sram_bytes == s)].reduction
                r.append(f"{gmean(v):.1f}x")
            lines.append("| " + " | ".join(r) + " |")
    # H3
    lines += ["", "## H3: FIFO vs Flush (B=16, 4 KB)", "",
              "| family | misses FIFO/Flush | cycles FIFO/Flush (no chain) | cycles FIFO/Flush (chain) |",
              "|---|---|---|---|"]
    d4 = d[d.sram_bytes == 4096]
    for fam in families_in(main):
        g = d4[d4.family == fam]
        def ratio(col, ch):
            a = g[(g.policy == "fifo") & (g.chaining == ch)].set_index(["workload", "seed"])[col]
            bb = g[(g.policy == "flush") & (g.chaining == ch)].set_index(["workload", "seed"])[col]
            return gmean((a / bb).values)
        lines.append(f"| {fam} | {ratio('misses', False):.3f} | {ratio('cycles', False):.3f} | "
                     f"{ratio('cycles', True):.3f} |")
    # H4
    if fc is not None:
        lines += ["", "## H4: FIFO single back-pointer slot (B=16, chaining)", "",
                  "| family | KB | rejected / chain attempts | cycles paper / unlimited | coverage paper | coverage unlimited | replace / abort cycles |",
                  "|---|---|---|---|---|---|---|"]
        f = fc[fc.policy == "fifo"]
        for fam in families_in(fc):
            for s in sorted(f.sram_bytes.unique()):
                g = f[(f.family == fam) & (f.sram_bytes == s)]
                pa = g[(g.fifo_chain_mode == "paper") & (g.fifo_slot_full == "abort")].set_index(["workload", "seed"])
                pr = g[(g.fifo_chain_mode == "paper") & (g.fifo_slot_full == "replace")].set_index(["workload", "seed"])
                un = g[g.fifo_chain_mode == "unlimited"].set_index(["workload", "seed"])
                rej = (pa.chains_rejected_slot_full / pa.chain_attempts.clip(lower=1)).mean()
                lines.append(f"| {fam} | {s // 1024} | {rej:.3f} | {gmean((pa.cycles / un.cycles).values):.3f} | "
                             f"{pa.chain_coverage.mean():.3f} | {un.chain_coverage.mean():.3f} | "
                             f"{gmean((pr.cycles / pa.cycles).values):.3f} |")
    # H5
    lines += ["", "## H5: best block size (fewest cycles, best SW policy with chaining)", "",
              "| family | 1 KB | 4 KB | 16 KB | 32 KB |", "|---|---|---|---|---|"]
    c = sw1[(sw1.chaining == True) & sw1.policy.isin(["fifo", "flush"])]  # noqa: E712
    for fam in families_in(main):
        r = [fam]
        for s in (1024, 4096, 16384, 32768):
            g = c[(c.family == fam) & (c.sram_bytes == s)]
            best = g.groupby(["block_size", "workload", "seed"]).cycles.min().groupby("block_size").apply(gmean)
            r.append(str(int(best.idxmin())))
        lines.append("| " + " | ".join(r) + " |")
    # sensitivity
    if sens_out is not None:
        base = sens_out["baseline"]
        lines += ["", "## Sensitivity (4 KB, B=16; plan 8.3)", "",
                  "Baseline conclusions: " + ", ".join(
                      f"{k} = {v:.3f}" if isinstance(v, float) else f"{k} = {v}" for k, v in base.items()), ""]
        fl = sens_out["flips"]
        flipped = []
        for _, r in fl.iterrows():
            for k in [c for c in fl.columns if c.startswith("flip_")]:
                if r[k]:
                    flipped.append(f"`{r['param']}` {r['setting']} flips **{k[5:]}**")
        lines += ["Settings in the swept range that flip a conclusion:", ""]
        lines += [f"- {x}" for x in flipped] or ["- none"]
        fp = sens_out["flip_points"].dropna(subset=["flips_above_factor", "flips_below_factor"], how="all")
        lines += ["", "Flip points found by scanning each ASSUMED constant over x1/16 - x64:", ""]
        if len(fp):
            lines += ["| parameter | conclusion | flips when factor > | flips when factor < |", "|---|---|---|---|"]
            for _, r in fp.iterrows():
                lines.append(f"| {r.param} | {r.conclusion} | {r.flips_above_factor or ''} | "
                             f"{r.flips_below_factor or ''} |")
        else:
            lines.append("- none")
    tt = RESULTS / "traces.csv"
    if tt.exists():
        t = pd.read_csv(tt)
        lines += ["", "## Appendix: real traces (plan 5.1)", "",
                  "Static text includes the statically linked libc. Footprint = bytes of distinct "
                  "basic blocks executed in the window. Startup (before `main`) is excluded from every result.", "",
                  "| benchmark | static text KB | footprint KB | distinct blocks | instr from main | "
                  "startup instr | avg block | ret+indirect share |", "|---|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            lines.append(f"| {short(r.benchmark)} | {r.static_text_KB} | {r.footprint_KB} | {r.distinct_blocks} | "
                         f"{r.instr_from_main:,}{'' if r.capped else ' (full run)'} | {r.startup_instr:,} | "
                         f"{r.avg_bb_instr} | {r.ret_or_indirect_frac} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    main_df = load("main")
    fc = load("fifo_chain")
    cl = load("cliff")
    sens_out = None
    if main_df is not None:
        from experiments import sensitivity
        sens_out = sensitivity.run()
        fig1(main_df)
        fig2(main_df)
        fig4(main_df)
        fig6(sens_out["table"])
    if fc is not None:
        fig3(fc)
    if cl is not None:
        fig5(cl)
    if main_df is not None:
        (RESULTS / "summary.md").write_text(summary(main_df, fc, cl, sens_out))
    print(f"figures in {FIG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
