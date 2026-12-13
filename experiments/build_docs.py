#!/usr/bin/env python3
"""Build the GitHub Pages site (docs/) from results/figures and results/summary.md."""
from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"

FIGS = [
    ("fig1_slowdown_vs_capacity", "Chaining is what makes the software cache viable",
     "Slowdown relative to a same-size 2-way hardware I-cache (B = 16), FIFO (blue circles) and "
     "Flush (vermillion squares), chaining on (solid, filled) and off (dashed, open). (a) Embench "
     "geo-mean over 19 benchmarks, with the median of Flush + chain dotted: the rise at 32 KB is "
     "nsichneu alone. (b)-(d) A loop kernel reaches hardware speed; a return-heavy kernel stalls at "
     "2.8x because returns cannot be chained; nsichneu's 2.2-instruction blocks are mostly padding."),
    ("fig2_manager_calls", "Chaining removes 1-4 orders of magnitude of manager calls",
     "Manager calls per 1K instructions for FIFO without (open) and with (filled) chaining, 4 KB, "
     "B = 16, sorted by reduction. Vermillion ticks: Flush + chain. Small reductions are explained "
     "by returns or by thrashing (chain coverage < 0.2)."),
    ("fig3_fifo_chain_overhead", "Where FIFO's single back-pointer slot costs cycles",
     "Cycle breakdown relative to hardware at 4 KB, B = 16, chaining on, for the 8 benchmarks where "
     "FIFO (1 slot) costs > 1.02x FIFO (unlimited) or > 1.05x Flush. \"cov.\" is the fraction of "
     "direct transfers that ran chained. On ud FIFO pays 2.2x; on nsichneu and nettle-sha256 the "
     "extra cost is bookkeeping for chains that are never used."),
    ("fig4_block_size", "Most of every cache block is padding",
     "(a) Embench geo-mean slowdown of the better policy with chaining vs. block size at 1, 4 and "
     "16 KB (light = small). (b) What a loaded slot holds at 4 KB. B = 8 and B = 16 tie; B = 32 loses."),
    ("fig5_loop_cliff", "The software cache's cliff comes at ~40% of nominal capacity",
     "Cycles per useful instruction for one loop of growing size, 4 KB SRAM (1024 slots), B = 16. "
     "Padding leaves ~433 useful instructions of effective capacity (dashed); the hardware cache "
     "degrades only past 1024, and gradually."),
]

CSS = """
:root{--text:#191919;--text2:#666;--surface:#fff;--rule:#e6e6e6;--accent:#257de0}
@media (prefers-color-scheme: dark){:root{--text:#efefef;--text2:#9c9c9c;--surface:#191919;--rule:#333;--accent:#338ced}
 figure img{background:#fff;border-radius:6px}}
*{box-sizing:border-box}
body{margin:0;font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
 color:var(--text);background:var(--surface)}
main{max-width:980px;margin:0 auto;padding:32px 20px 80px}
header{border-bottom:1px solid var(--rule);margin-bottom:24px;padding-bottom:16px}
h1{font-size:2rem;margin:0 0 4px} h2{margin-top:2.2em;border-bottom:1px solid var(--rule);padding-bottom:4px}
h3{margin-top:1.6em}
.byline{color:var(--text2);margin:0}
a{color:var(--accent)}
nav a{margin-right:14px;font-size:.95rem}
figure{margin:28px 0} figure img{width:100%;height:auto}
figcaption{color:var(--text2);font-size:.92rem;margin-top:6px}
table{border-collapse:collapse;margin:12px 0;font-size:.9rem;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--rule);padding:4px 10px;text-align:left;white-space:nowrap}
th{font-weight:600}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.88em}
pre{background:rgba(127,127,127,.1);padding:12px;border-radius:6px;overflow-x:auto}
.note{border-left:3px solid var(--accent);padding:4px 12px;color:var(--text2)}
"""


def md_inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def md_to_html(md: str) -> str:
    """Tiny Markdown subset: headings, tables, bullet lists, code fences, paragraphs."""
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
            continue
        m = re.match(r"^(#{1,4}) (.*)", ln)
        if m:
            lvl = len(m.group(1)) + 1  # page has its own h1
            out.append(f"<h{lvl}>{md_inline(m.group(2))}</h{lvl}>")
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[2:]]
            t = "<table><thead><tr>" + "".join(f"<th>{md_inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
            t += "".join("<tr>" + "".join(f"<td>{md_inline(c)}</td>" for c in r) + "</tr>" for r in body)
            out.append(t + "</tbody></table>")
            continue
        if ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{md_inline(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        if ln.strip():
            para = [ln]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||- |```)", lines[i]):
                para.append(lines[i])
                i += 1
            out.append(f"<p>{md_inline(' '.join(para))}</p>")
            continue
        i += 1
    return "\n".join(out)


def readme_section(title: str) -> str:
    text = (ROOT / "README.md").read_text()
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return md_to_html(m.group(1)) if m else ""


def build() -> Path:
    (DOCS / "figures").mkdir(parents=True, exist_ok=True)
    figs_html = []
    for name, title, cap in FIGS:
        src = RESULTS / "figures" / f"{name}.png"
        if src.exists():
            shutil.copy(src, DOCS / "figures" / src.name)
            figs_html.append(f'<figure id="{name}"><h3>{html.escape(title)}</h3>'
                             f'<img src="figures/{src.name}" alt="{html.escape(title)}" loading="lazy">'
                             f"<figcaption>{html.escape(cap)}</figcaption></figure>")
    summary = (RESULTS / "summary.md").read_text() if (RESULTS / "summary.md").exists() else ""
    summary = re.sub(r"^# .*\n", "", summary)
    for f in ("main", "fifo_chain", "cliff", "sensitivity", "sensitivity_flips",
              "sensitivity_flip_points", "sensitivity_policy_flips_by_family"):
        p = RESULTS / f"{f}.csv"
        if p.exists():
            (DOCS / "data").mkdir(exist_ok=True)
            shutil.copy(p, DOCS / "data" / p.name)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Software-Managed Instruction Cache Simulator</title>
<style>{CSS}</style></head>
<body><main>
<header>
<h1>Software-Managed Instruction Cache Simulator</h1>
<p class="byline">ELEC 425 &middot; Samuel Kwan, Ankit Burudgunte, Anthony Zhang</p>
<nav><a href="#overview">Overview</a><a href="#figures">Figures</a><a href="#results">Results</a>
<a href="#cost">Cost model</a><a href="#limitations">Limitations</a>
<a href="https://github.com/azhang2718/sw-icache">Code</a></nav>
</header>
<section id="overview">
<p>A trace-driven simulator of a software-managed instruction cache, after Miller &amp; Agarwal
(ASPLOS 2006, [1]) and Miller's thesis (MIT 2007, [2]), compared with a conventional 2-way hardware
I-cache. It studies FIFO vs. Flush replacement, chaining (including what FIFO pays to record and undo
chains), cache capacity and block size, using a cycle model built from the papers' numbers plus a
sensitivity analysis.</p>
<p class="note">Main evidence: all 19 Embench-IoT benchmarks, compiled for RISC-V (rv64g) and
traced under QEMU, 10M instructions from <code>main</code>. Synthetic workloads (5 seeds each) are
secondary and are used for controlled explanations. We compare <em>trends</em> with [1]/[2], not
absolute numbers.</p>
{readme_section("How it works")}
</section>
<section id="traces"><h2>Real traces</h2>{readme_section("Real traces (plan 5.1)")}</section>
<section id="figures"><h2>Figures</h2>
{''.join(figs_html) or '<p>Run <code>make all</code> to generate figures.</p>'}
</section>
<section id="results"><h2>Results</h2>
{md_to_html(summary)}
<p>Raw data: <a href="data/main.csv">main.csv</a>, <a href="data/fifo_chain.csv">fifo_chain.csv</a>,
<a href="data/cliff.csv">cliff.csv</a>, <a href="data/sensitivity.csv">sensitivity.csv</a>.</p>
</section>
<section id="cost"><h2>Cost model</h2>{readme_section("Cost model (plan 3.4)")}</section>
<section id="metrics"><h2>Metrics</h2>{readme_section("Metrics (plan 6)")}</section>
<section id="limitations"><h2>Limitations</h2>{readme_section("Limitations")}</section>
<section id="reproduce"><h2>Reproduce</h2>{readme_section("Quick start")}</section>
<section id="refs"><h2>References</h2>{readme_section("References")}</section>
</main></body></html>
"""
    (DOCS / "index.html").write_text(page)
    (DOCS / ".nojekyll").write_text("")
    return DOCS / "index.html"


if __name__ == "__main__":
    print(build())
