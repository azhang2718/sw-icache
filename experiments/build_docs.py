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
    ("fig1_slowdown_vs_capacity", "Slowdown vs. hardware across capacity",
     "Cycles relative to a same-size 2-way hardware I-cache (B = 16), with chaining on (solid) "
     "and off (dashed). The dotted FIFO line gives the software cache 25% more SRAM, which is "
     "[1]'s equal-area comparison. The OPT line is Belady's bound without chaining. Shaded bands "
     "span the 5 seeds. The thin dotted line marks the \"within 10%\" target."),
    ("fig2_invocations", "Chaining removes most manager invocations",
     "Manager invocations per 1K instructions at 4 KB, B = 16, on a log scale (H2)."),
    ("fig3_fifo_chain_breakdown", "Where FIFO's chaining overhead goes",
     "The left panel shows the cycle breakdown relative to hardware for FIFO "
     "(paper mode with abort or replace, and the idealized unlimited back-pointer map) and for Flush, "
     "all with chaining. The right panel shows chain coverage (H3, H4)."),
    ("fig4_block_size", "Block size at equal SRAM bytes",
     "Slowdown, miss rate and padding overhead for B = 8 / 16 / 32 (H5)."),
    ("fig5_cliff", "Loop thrashing cliff",
     "A single loop whose body is swept across the cache's capacity. Padding means the software "
     "cache falls off its cliff well before the hardware cache does."),
    ("fig6_sensitivity", "Sensitivity of the conclusions",
     "Each bar is the range of a tracked conclusion as one cost constant varies (×0.5 to ×4, or "
     "between the alternative values). Red dotted lines mark where a conclusion would flip."),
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
