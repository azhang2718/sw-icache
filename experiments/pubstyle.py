"""Shared publication style for the IEEE two-column paper (figure spec, section 1).

Figure size = printed size: single column 3.5 in, double column 7.16 in.
Fonts: Times (serif) to match the body text; axis labels 8 pt, ticks/legend/annotations 7 pt,
nothing below 6.5 pt.  Okabe-Ito colors.  One policy x chaining encoding everywhere.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures_pub"

SINGLE = 3.5
DOUBLE = 7.16

LABEL_PT = 8
TICK_PT = 7
SMALL_PT = 7
MIN_PT = 6.5

COLORS = {
    "fifo": "#0072B2",    # blue
    "flush": "#D55E00",   # vermillion
    "hw": "#009E73",      # green
    "ref": "#555555",     # OPT / bounds / reference
    "grid": "#E5E5E5",
    "text2": "#555555",
}
MARKERS = {"fifo": "o", "flush": "s", "hw": "^", "ref": "D"}
NAMES = {"fifo": "FIFO", "flush": "Flush", "hw": "HW 2-way"}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": TICK_PT,
        "axes.labelsize": LABEL_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": SMALL_PT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.columnspacing": 1.2,
        "savefig.dpi": 300,
        "figure.dpi": 100,
    })


def policy_style(policy: str, chaining: bool = False) -> dict:
    """Color, line style, marker and marker fill for a policy x chaining series."""
    c = COLORS[policy]
    on = chaining or policy == "hw"
    return {
        "color": c,
        "linestyle": "-" if on else (0, (4, 2)),
        "linewidth": 1.4 if on else 1.2,
        "marker": MARKERS[policy],
        "markersize": 3.8,
        "markerfacecolor": c if on else "white",
        "markeredgecolor": c,
        "markeredgewidth": 0.9,
    }


def series_label(policy: str, chaining: bool) -> str:
    if policy == "hw":
        return NAMES["hw"]
    return f"{NAMES[policy]} + chain" if chaining else f"{NAMES[policy]}, no chain"


def panel_label(ax, s: str) -> None:
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, ha="right", va="bottom",
            fontweight="bold", fontsize=LABEL_PT)


def direct_label(ax, x, y, text: str, color: str, dx: float = 3, dy: float = 0, **kw) -> None:
    """Text next to the end of a line, in the line's color (offset in points)."""
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=color,
                fontsize=SMALL_PT, annotation_clip=False, **kw)


def ref_line(ax, y=None, x=None, text: str = "", where: str = "left", ls="-", lw=0.6,
             color=None, text_offset=(2, 1.5), **kw) -> None:
    """A reference line labeled in place with small gray text."""
    color = color or COLORS["ref"]
    if y is not None:
        ax.axhline(y, color=color, lw=lw, ls=ls, zorder=1)
        if text:
            xs = 0.0 if where == "left" else 1.0
            ax.annotate(text, (xs, y), xycoords=("axes fraction", "data"), xytext=text_offset,
                        textcoords="offset points", ha="left" if where == "left" else "right",
                        va="bottom", fontsize=SMALL_PT, color=color, **kw)
    if x is not None:
        ax.axvline(x, color=color, lw=lw, ls=ls, zorder=1)
        if text:
            ax.annotate(text, (x, 1.0), xycoords=("data", "axes fraction"), xytext=text_offset,
                        textcoords="offset points", ha="left", va="top", fontsize=SMALL_PT,
                        color=color, **kw)


def log_axis(ax, axis: str = "y", ticks=(1, 2, 5, 10, 20, 50, 100)) -> None:
    """Log scale with plain-number ticks (1, 2, 5, 10 ...)."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_locator(FixedLocator(list(ticks)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def kb_axis(ax) -> None:
    """Capacity axis: log2, ticks 1 2 4 8 16 32 KB."""
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())


def _texts(fig):
    from matplotlib.text import Text
    out = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_figure() is not None:
            out.append(t)
    return out


def audit(fig) -> dict:
    """Automated parts of the acceptance checklist: min font size, text-text overlaps."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = _texts(fig)
    min_pt = min((t.get_fontsize() for t in texts), default=99)
    from matplotlib.text import Text
    boxes = [(t, Text.get_window_extent(t, r)) for t in texts]   # text only, not annotation arrows
    overlaps = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.width and b.width and a.overlaps(b):
                ix = min(a.x1, b.x1) - max(a.x0, b.x0)
                iy = min(a.y1, b.y1) - max(a.y0, b.y0)
                if ix > 1 and iy > 1:   # > 1 px at 100 dpi
                    overlaps.append((boxes[i][0].get_text()[:30], boxes[j][0].get_text()[:30]))
    titles = [t.get_text() for ax in fig.axes for t in (ax.title, ax._left_title, ax._right_title)
              if t.get_text()]
    return {"min_font_pt": min_pt, "text_overlaps": overlaps,
            "titles": titles + ([fig._suptitle.get_text()] if fig._suptitle else [])}


def save(fig, name: str) -> dict:
    """Save PDF + 300-dpi PNG at exactly the figure's width; height trimmed to the content.

    The spec asks for bbox_inches="tight", pad_inches=0.02, but tight cropping would also
    change the width, so we crop vertically only and refuse content that spills sideways.
    """
    from matplotlib.transforms import Bbox
    OUT.mkdir(parents=True, exist_ok=True)
    rep = audit(fig)
    W = fig.get_figwidth()
    r = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(r)
    if tb.x0 < -0.005 or tb.x1 > W + 0.005:
        raise ValueError(f"{name}: content spills outside the {W} in width "
                         f"({tb.x0:.3f}..{tb.x1:.3f} in)")
    pad = 0.02
    box = Bbox([[0, tb.y0 - pad], [W, tb.y1 + pad]])
    paths = []
    for ext in ("pdf", "png"):
        p = OUT / f"{name}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches=box)
        paths.append(p)
    plt.close(fig)
    rep["width_in"] = W
    rep["height_in"] = round(box.height, 3)
    rep["pdf_width_pt"] = pdf_width_pt(paths[0])
    rep["paths"] = [str(p) for p in paths]
    return rep


def pdf_width_pt(path) -> float | None:
    import re
    m = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", Path(path).read_bytes())
    return round(float(m.group(3)) - float(m.group(1)), 2) if m else None
