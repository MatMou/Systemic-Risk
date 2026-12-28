#!/usr/bin/env python3
"""Build the GitHub Pages site for the course.

Reads the materials compiled by build_course.py in course_source/out and writes a static site to
<repo>/docs. The layout follows the site of the Investment Strategies course.

Usage:
    python build_site.py --repo /path/to/repo [--no-answers]
"""
import argparse
import html
import json
import math
import re
import shutil
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from config import AUTHOR, BLURBS, COURSE, PARTS, READINGS, SIGNS, TAGLINE, WEEKS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
BIB = ROOT / "plan" / "references.bib"
ASSETS = Path(__file__).resolve().parent / "site_assets"
LAST = max(WEEKS)
NUMBER_WORDS = {8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
LENGTH = NUMBER_WORDS.get(LAST, str(LAST))

KATEX_MACROS = r"""{"\\E":"\\mathbb{E}","\\Var":"\\operatorname{Var}","\\Cov":"\\operatorname{Cov}","\\med":"\\operatorname{med}","\\argmin":"\\operatorname*{arg\\,min}","\\1":"\\mathbf{1}","\\bm":"\\boldsymbol{#1}"}"""


# --------------------------------------------------------------------------- LaTeX helpers

def number_macros(folder):
    """Macros with computed values, written by the notebook and the theory script."""
    text = ""
    for name in ("numbers.tex", "theory_numbers.tex"):
        path = folder / name
        if path.exists():
            text += path.read_text(encoding="utf-8") + "\n"
    return text + r"\newcommand{\sheet}[1]{\texttt{#1}}" + "\n"


def replace_references(text, labels):
    def eqref(m):
        return f"({labels[m.group(1)]['number']}) of the lecture notes"

    def cref(m):
        out = []
        for key in m.group(1).split(","):
            entry = labels[key.strip()]
            out.append(f"{entry.get('kind', 'section').capitalize()} {entry['number']}")
        return " and ".join(out) + " of the lecture notes"

    text = re.sub(r"\\eqref\{([^}]+)\}", eqref, text)
    text = re.sub(r"\\[cC]ref\{([^}]+)\}", cref, text)
    return re.sub(r"~?\\ref\{([^}]+)\}", lambda m: f" {labels[m.group(1)]['number']} of the lecture notes", text)


def pandoc(text, *options, bib=BIB):
    result = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--katex", "--wrap=none", "--citeproc", f"--bibliography={bib}", *options],
                            input=text, capture_output=True, text=True, check=True)
    if "not found" in result.stderr:
        raise RuntimeError(result.stderr)
    return result.stdout


def latex_to_html(fragment, labels, macros="", bib=BIB):
    text = replace_references(fragment, labels)
    text = re.sub(r"\\begin\{enumerate\}\[[^\]]*\]", r"\\begin{enumerate}", text)
    return pandoc(macros + "\n" + text, "-M", "suppress-bibliography=true", bib=bib).strip()


def reference_list(keys):
    """Core readings as list items, formatted from the bibliography file."""
    items = []
    for key in keys:   # one by one, so that the order is kept and no author is replaced by a dash
        entry = re.search(r'<div id="ref-[^"]*" class="csl-entry"[^>]*>(.*?)</div>', pandoc(r"\nocite{" + key + "}"), re.S)
        if not entry:
            raise RuntimeError(f"reference {key} is missing in {BIB}")
        items.append(f"<li>{entry.group(1).strip()}</li>")
    return "".join(items)


def subsection_text(tex, title):
    rest = tex.split(r"\subsection{" + title + "}", 1)[1]
    end = re.search(r"\\(sub)?section\*?\{|\\bibliography\{", rest)
    return rest[: end.start()].strip()


def strip_p(fragment):
    return re.sub(r"^<p>|</p>\s*$", "", fragment.strip())


def parse_notes(w):
    folder = OUT / f"week{w:02d}"
    tex = (folder / f"week{w:02d}_lecture_notes.tex").read_text(encoding="utf-8")
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    macros = number_macros(folder)

    def convert(fragment):
        return latex_to_html(fragment, labels, macros, folder / "references.bib")

    block = re.search(r"\\begin\{objectives\}(.*?)\\end\{objectives\}", tex, re.S).group(1)
    items = re.findall(r"\\item\s+(.*?)\s*\(Bloom:.*?\)[;.]", block, re.S)
    sections = re.findall(r"\\section\{((?:[^{}]|\{[^{}]*\})+)\}", tex)
    key_ideas = []
    for title, content in re.findall(r"\\begin\{keyresult\}\[(?:Key result \d+: )?(.*?)\]\s*\n(.*?)\\end\{keyresult\}", tex, re.S):
        heading = strip_p(convert(title[0].upper() + title[1:]))
        key_ideas.append(f'<div class="idea"><h3>{heading}</h3>{convert(content)}</div>')
    return {
        "objectives": [strip_p(convert(s)) for s in items],
        "sections": [strip_p(convert(s)) for s in sections],
        "ideas": "".join(key_ideas),
        "case_title": strip_p(convert(sections[-1].split(":", 1)[1].strip())),
        "case": convert(subsection_text(tex, "The question")),
        "questions": convert(subsection_text(tex, "Questions for discussion")),
    }


# --------------------------------------------------------------------------- file helpers

def pdf_pages(path):
    out = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", out)
    return int(m.group(1)) if m else 0


def human_size(path):
    size = path.stat().st_size
    return f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.0f} kB"


# --------------------------------------------------------------------------- widgets

SIGN_TEXT = {
    "shock": ("common shock", "Mechanism of the week: a common shock, which hits several balance sheets at the same time."),
    "run": ("run", "Mechanism of the week: a run, in which withdrawals jump once enough creditors expect others to leave."),
    "spiral": ("spiral", "Mechanism of the week: a spiral, in which sales lower prices and lower prices force new sales."),
    "network": ("contagion", "Mechanism of the week: contagion, in which the default of one bank reaches its creditors."),
    "tail": ("tail measure", "Tool of the week: a tail measure, estimated on the worst outcomes of a distribution."),
    "buffer": ("buffer", "Tool of the week: a capital buffer, which absorbs losses before creditors do."),
}


def glyph(sign, cls="glyph", scale=1.0):
    """Small chart of a mechanism or tool, drawn on a 44 by 28 grid."""
    if sign == "shock":
        body = "".join(f'<path class="g-main" d="M2 {y} H18 L22 {y + 11} H42"/>' for y in (4, 9, 14))
    elif sign == "run":
        body = '<path class="g-axis" d="M2 26 H42"/><path class="g-main" d="M2 23 C16 23 17 21 21 13 S27 4 42 4"/>'
    elif sign == "spiral":
        points = []
        for i in range(61):
            angle, radius = i / 60 * 5 * math.pi, 12.5 * (1 - i / 66)
            points.append(f"{22 + 1.35 * radius * math.cos(angle):.1f} {14 + radius * math.sin(angle):.1f}")
        body = f'<path class="g-main" d="M{" L".join(points)}"/>'
    elif sign == "network":
        nodes = [(6, 7), (22, 4), (38, 9), (13, 23), (31, 23)]
        links = [(0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (3, 4)]
        body = "".join(f'<path class="g-axis" d="M{nodes[a][0]} {nodes[a][1]} L{nodes[b][0]} {nodes[b][1]}"/>' for a, b in links)
        body += "".join(f'<circle class="{"g-loss" if i == 1 else "g-node"}" cx="{x}" cy="{y}" r="3.4"/>' for i, (x, y) in enumerate(nodes))
    elif sign == "tail":
        curve = [(x, 25 - 21 * math.exp(-(((x - 24) / 8) ** 2) / 2)) for x in range(2, 43)]
        path = " L".join(f"{x} {y:.1f}" for x, y in curve)
        tail = " L".join(f"{x} {y:.1f}" for x, y in curve if x <= 16)
        body = f'<path class="g-loss" d="M2 25 L{tail} L16 25 Z"/><path class="g-axis" d="M2 25.5 H42"/><path class="g-main" d="M{path}"/>'
    else:
        body = '<path class="g-axis" d="M2 26.5 H42"/>'
        for x, height, buffer in ((4, 11, 3), (17, 13, 6), (30, 12, 11)):
            body += f'<rect class="g-node" x="{x}" y="{26 - height}" width="9" height="{height}"/><rect class="g-buffer" x="{x}" y="{25 - height - buffer}" width="9" height="{buffer}"/>'
    label = SIGN_TEXT[sign][0].capitalize()
    return (f'<svg class="{cls}" viewBox="0 0 44 28" width="{44 * scale:g}" height="{28 * scale:g}" role="img" '
            f'aria-label="{label}"><title>{label}</title>{body}</svg>')


# --------------------------------------------------------------------------- page chrome

def page(title, body, depth=0, description="", active=""):
    up = "../" * depth
    nav = [("Schedule", f"{up}index.html#schedule", "schedule"),
           ("Syllabus", f"{up}syllabus.html", "syllabus"),
           ("Materials", f"{up}index.html#materials", "materials")]
    nav_html = "".join(f'<a href="{href}"' + (' aria-current="page"' if key == active else "") + f">{label}</a>" for label, href, key in nav)
    desc = html.escape(description or f"A {LENGTH}-week master's course on systemic risk: mechanisms, measurement and regulation.")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{desc}">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{desc}">
<link rel="icon" href="{up}assets/favicon.svg" type="image/svg+xml">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600&family=Spectral:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<link rel="stylesheet" href="{up}assets/style.css">
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="site-header">
  <div class="wrap header-inner">
    <a class="wordmark" href="{up}index.html">{html.escape(COURSE)}</a>
    <nav aria-label="Main">{nav_html}</nav>
  </div>
</header>
<main id="main">
{body}
</main>
<footer class="site-footer">
  <div class="wrap footer-inner">
    <p><strong>{html.escape(COURSE)}: {html.escape(TAGLINE)}</strong><br>{html.escape(AUTHOR)}. {LENGTH.capitalize()} weeks of lecture notes, problem sets, solution sets, workbooks and Python notebooks.</p>
    <p>Simulated data are labelled as simulated in every document. The sheet README of each workbook names the source of the real data, whose rights remain with their owners.</p>
  </div>
</footer>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script>
window.KATEX_MACROS = {KATEX_MACROS};
</script>
<script defer src="{up}assets/site.js"></script>
</body>
</html>
"""


# --------------------------------------------------------------------------- pages

def build_index(archive):
    rows = []
    for part, weeks in PARTS:
        items = "".join(f"""<li class="week-row">
  <a class="week-link" href="weeks/week{w:02d}.html">
    <span class="week-num" aria-hidden="true">{w}</span>
    <span class="week-text"><span class="week-title"><span class="visually-hidden">Week {w}: </span>{html.escape(WEEKS[w])}</span>
    <span class="week-blurb">{html.escape(BLURBS[w])}</span></span>
    {glyph(SIGNS[w])}
  </a>
</li>""" for w in weeks)
        rows.append(f'<section class="part"><h3>{html.escape(part)}</h3><ol class="weeks" start="{weeks[0]}">{items}</ol></section>')
    lenses = [
        ("Trigger", "Which event starts the losses: a withdrawal of deposits, a fall in asset prices or the failure of a debtor? The answer separates a fundamental shock from a change in expectations."),
        ("Amplifier", "Why does the final loss exceed the first one? Leverage, forced sales and interbank claims each transmit losses to banks that the shock did not reach."),
        ("Measure", "What can an outsider observe? Market prices, balance sheets and network data each capture a part of systemic risk, and their rankings of institutions can differ."),
        ("Policy", "Which instrument acts on which failure? Capital buffers, liquidity ratios, last-resort lending and surcharges address different mechanisms, at different costs."),
    ]
    lens_html = "".join(f'<div class="lens"><h3>{t}</h3><p>{d}</p></div>' for t, d in lenses)
    legend = "".join(f"<span>{glyph(s, 'glyph inline', 0.68)} {SIGN_TEXT[s][0]}</span>" for s in dict.fromkeys(SIGNS.values()))
    body = f"""
<section class="hero">
  <div class="wrap hero-grid">
    <div class="hero-text">
      <h1>{html.escape(COURSE)}</h1>
      <p class="hero-sub">A {LENGTH}-week master's course on how the failure of one bank, or a fall in one asset price, can impair a whole financial system: the mechanisms, their measurement and the regulation that addresses them.</p>
      <div class="actions">
        <a class="button primary" href="weeks/week01.html">Start with Week 1</a>
        <a class="button" href="syllabus.html">Read the syllabus</a>
      </div>
    </div>
    <figure class="hero-art">
      <picture>
        <source srcset="assets/contagion.png" media="(prefers-reduced-motion: reduce)">
        <img class="hero-figure" src="assets/contagion.gif" width="1080" height="800" alt="Animated network of banks in which the failure of one bank spreads to about half of the others">
      </picture>
    </figure>
  </div>
</section>

<section class="facts" aria-label="Course at a glance">
  <div class="wrap">
    <dl class="fact-grid">
      <div><dt>Level</dt><dd>Master's in finance or economics</dd></div>
      <div><dt>Length</dt><dd>{LENGTH.capitalize()} weeks, with one session of three hours per week</dd></div>
      <div><dt>Each week</dt><dd>Lecture notes, a problem set with Excel data, a solution set and a study-case notebook</dd></div>
      <div><dt>Prerequisites</dt><dd>Statistics, introductory econometrics, banking or corporate finance, and basic Python</dd></div>
    </dl>
  </div>
</section>

<section class="lenses-section">
  <div class="wrap">
    <h2>Four questions asked of every crisis</h2>
    <div class="lenses">{lens_html}</div>
  </div>
</section>

<section id="schedule" class="schedule">
  <div class="wrap">
    <div class="schedule-head">
      <h2>Schedule</h2>
      <p class="legend">The small chart beside each week shows its main mechanism or tool: {legend}</p>
    </div>
    {"".join(rows)}
  </div>
</section>

<section id="materials" class="materials">
  <div class="wrap materials-grid">
    <div>
      <h2>Using the materials</h2>
      <p>Read the lecture notes before each session. The first four chapters develop the theory, and the last one applies it to a study case. The problem set uses the Excel workbook of the week. The notebook reproduces every figure and number of the study case from the same workbook.</p>
      <p>Notebooks need Python 3.12 or later with numpy, pandas, scipy, statsmodels, matplotlib, networkx and openpyxl. You can view them online, download them, or open them in Google Colab from each week's page. The notebook of Week 7 downloads two series from FRED.</p>
    </div>
    <div class="download-panel">
      <h3>Download everything</h3>
      <p>All PDFs, LaTeX sources, workbooks and notebooks in one archive.</p>
      <a class="button primary" href="downloads/{archive.name}">Download the course archive ({human_size(archive)})</a>
      <p class="small"><a href="syllabus.html">Syllabus</a> &middot; <a href="materials/00_course_syllabus.pdf">Syllabus PDF</a></p>
    </div>
  </div>
</section>
"""
    return page(COURSE, body, active="schedule")


def material_item(href, label, meta, kind):
    return f'<li class="mat mat-{kind}"><a href="{href}">{label}</a><span class="meta">{meta}</span></li>'


def build_week(w, data, folder, answers):
    title, n = WEEKS[w], f"{w:02d}"
    rel = f"../materials/week{n}"
    notes, pset, sols = (folder / f"week{n}_{x}.pdf" for x in ("lecture_notes", "problem_set", "solutions"))
    book, nb = folder / f"week{n}_data.xlsx", folder / f"week{n}_case_study.ipynb"
    items = [material_item(f"{rel}/{notes.name}", "Lecture notes", f"PDF, {pdf_pages(notes)} pages", "pdf"),
             material_item(f"{rel}/{pset.name}", "Problem set", f"PDF, {pdf_pages(pset)} pages", "pdf")]
    if answers:
        items.append(material_item(f"{rel}/{sols.name}", "Solution set", f"PDF, {pdf_pages(sols)} pages", "pdf"))
    items.append(material_item(f"{rel}/{book.name}", "Data workbook", f"Excel, {human_size(book)}", "xlsx"))
    nb_items = [
        material_item(f"../notebooks/week{n}.html", "View the notebook", "Rendered with outputs", "view"),
        material_item(f"{rel}/{nb.name}", "Download notebook", f"Jupyter, {human_size(nb)}", "ipynb"),
        f'<li class="mat mat-colab" data-colab="docs/materials/week{n}/{nb.name}" hidden><a href="#">Open in Google Colab</a><span class="meta">Runs in the browser</span></li>',
    ]
    src_items = [material_item(f"{rel}/week{n}_lecture_notes.tex", "Notes source", "LaTeX", "tex"),
                 material_item(f"{rel}/week{n}_problem_set.tex", "Problem set source", "LaTeX", "tex")]
    if answers:
        src_items.append(material_item(f"{rel}/week{n}_solutions.tex", "Solution set source", "LaTeX", "tex"))
    part = next(p for p, ws in PARTS if w in ws)
    objectives = "".join(f"<li>{o}</li>" for o in data["objectives"])
    topics = "".join(f"<li>{s}</li>" for s in data["sections"])
    prev_link = f'<a class="pager prev" href="week{w - 1:02d}.html"><span>Previous</span>Week {w - 1}: {html.escape(WEEKS[w - 1])}</a>' if w > 1 else "<span></span>"
    next_link = f'<a class="pager next" href="week{w + 1:02d}.html"><span>Next</span>Week {w + 1}: {html.escape(WEEKS[w + 1])}</a>' if w < LAST else "<span></span>"
    body = f"""
<div class="wrap">
  <nav class="crumbs" aria-label="Breadcrumb"><a href="../index.html">Course</a> <span aria-hidden="true">/</span> <a href="../index.html#schedule">{html.escape(part)}</a> <span aria-hidden="true">/</span> <span>Week {w}</span></nav>
  <header class="week-header">
    <span class="big-num" aria-hidden="true">{w}</span>
    <div>
      <h1><span class="visually-hidden">Week {w}: </span>{html.escape(title)}</h1>
      <p class="week-lede">{html.escape(BLURBS[w])}</p>
    </div>
  </header>
  <div class="week-layout">
    <article class="week-main prose">
      <h2>Learning objectives</h2>
      <p>By the end of the week you should be able to:</p>
      <ol class="objectives">{objectives}</ol>
      <h2>Key ideas</h2>
      {data["ideas"]}
      <h2>Topics in the lecture notes</h2>
      <ol class="topics">{topics}</ol>
      <h2>Study case: {data["case_title"]}</h2>
      {data["case"]}
      <h2>Core readings</h2>
      <ul class="refs">{reference_list(READINGS[w])}</ul>
      <h2>Discussion questions</h2>
      {data["questions"]}
    </article>
    <aside class="week-side" aria-label="Materials for week {w}">
      <div class="side-block">
        <h2>Materials</h2>
        <ul class="mats">{"".join(items)}</ul>
      </div>
      <div class="side-block">
        <h2>Study-case notebook</h2>
        <ul class="mats">{"".join(nb_items)}</ul>
      </div>
      <div class="side-block quiet">
        <h2>Sources</h2>
        <ul class="mats">{"".join(src_items)}</ul>
      </div>
      <div class="side-block quiet shape">
        {glyph(SIGNS[w], "glyph large", 2)}
        <p>{SIGN_TEXT[SIGNS[w]][1]}</p>
      </div>
    </aside>
  </div>
  <nav class="pagers" aria-label="Week navigation">{prev_link}{next_link}</nav>
</div>
"""
    return page(f"Week {w}: {title} | {COURSE}", body, depth=1, description=f"Week {w} of {COURSE}: {BLURBS[w]}")


def build_syllabus():
    tex = (OUT / "syllabus" / "syllabus.tex").read_text(encoding="utf-8")
    tex = tex.split(r"\thispagestyle{plain}", 1)[1].split(r"\bibliography{", 1)[0]
    tex = tex.replace(r"\clearpage", "").replace("tabularx}{\\linewidth}", "tabular}").replace(r"\end{tabularx}", r"\end{tabular}")
    tex = re.sub(r"(?<=[@}lY])L\{([\d.]+)\\linewidth\}|(?<=\{\})L\{([\d.]+)\\linewidth\}", lambda m: f"p{{{m.group(1) or m.group(2)}\\linewidth}}", tex)
    tex = tex.replace("{@{}lY@{}}", "{ll}").replace("lYp", "llp").replace("@{}", "").replace(r"\begin{small}", "").replace(r"\end{small}", "")
    tex = re.sub(r"\\\\\[2pt\]", r"\\\\", tex).replace(r"\begin{objectives}", "").replace(r"\end{objectives}", "")
    body_html = pandoc(tex, "-M", "suppress-bibliography=true", "--shift-heading-level-by=1").strip()
    body_html = body_html.replace("<ol>", '<ol class="clo">', 1).replace("<table>", '<div class="table-scroll"><table>').replace("<table ", '<div class="table-scroll"><table ').replace("</table>", "</table></div>")
    pdf = OUT / "syllabus" / "syllabus.pdf"
    body = f"""
<div class="wrap">
  <nav class="crumbs" aria-label="Breadcrumb"><a href="index.html">Course</a> <span aria-hidden="true">/</span> <span>Syllabus</span></nav>
  <header class="week-header syllabus-header">
    <div>
      <h1>Syllabus</h1>
      <p class="week-lede">Course description, objectives, weekly schedule, readings and assessment. <a href="materials/00_course_syllabus.pdf">Download the PDF</a> ({pdf_pages(pdf)} pages).</p>
    </div>
  </header>
  <article class="prose syllabus">{body_html}</article>
</div>
"""
    return page(f"Syllabus | {COURSE}", body, active="syllabus")


def notebook_page(w, notebook, target):
    name = target.stem + ".tmp"
    subprocess.run(["jupyter", "nbconvert", "--to", "html", "--template", "lab", "--output", name, "--output-dir", str(target.parent), str(notebook)],
                   check=True, capture_output=True)
    tmp = target.parent / f"{name}.html"
    content = tmp.read_text(encoding="utf-8")
    tmp.unlink()
    bar = (f'<div style="position:sticky;top:0;z-index:100;background:#1F3A5F;color:#fff;'
           f'font:500 15px/1.4 \'Public Sans\',system-ui,sans-serif;padding:10px 20px;display:flex;'
           f'gap:24px;flex-wrap:wrap;align-items:center">'
           f'<a href="../weeks/week{w:02d}.html" style="color:#fff">Back to Week {w}: {html.escape(WEEKS[w])}</a>'
           f'<a href="../materials/week{w:02d}/{notebook.name}" style="color:#E6ECF4">Download .ipynb</a></div>')
    content = re.sub(r"(<body[^>]*>)", lambda m: m.group(1) + bar, content, count=1)
    content = re.sub(r"<title>.*?</title>", f"<title>Week {w} study case | {COURSE}</title>", content, count=1, flags=re.S)
    target.write_text(content, encoding="utf-8")


def copy_materials(w, docs, answers):
    source, n = OUT / f"week{w:02d}", f"{w:02d}"
    target = docs / "materials" / f"week{n}"
    target.mkdir(parents=True)
    names = [f"week{n}_{x}" for x in ("lecture_notes.pdf", "lecture_notes.tex", "problem_set.pdf", "problem_set.tex", "data.xlsx", "case_study.ipynb")]
    if answers:
        names += [f"week{n}_solutions.pdf", f"week{n}_solutions.tex"]
    for name in names:
        shutil.copy(source / name, target / name)
    return target


def write_archive(path, docs, answers):
    """Archive with the materials and every file needed to compile them."""
    support = ["references.bib", "coursestyle.sty", "numbers.tex", "theory_numbers.tex"] + (["solution_numbers.tex"] if answers else [])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(docs / "materials" / "00_course_syllabus.pdf", "syllabus.pdf")
        for w in WEEKS:
            name = f"week{w:02d}"
            files = sorted((docs / "materials" / name).iterdir())
            files += [OUT / name / f for f in support if (OUT / name / f).exists()]
            for f in files:
                z.write(f, f"{name}/{f.name}")
            for sub in ("figures", "tables"):
                for f in sorted((OUT / name / sub).iterdir()):
                    if answers or not f.name.startswith(("sol", "ps")):
                        z.write(f, f"{name}/{sub}/{f.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=str(ROOT.parent))
    parser.add_argument("--no-answers", action="store_true", help="leave the solution sets out of the website")
    args = parser.parse_args()
    answers = not args.no_answers
    docs = Path(args.repo).resolve() / "docs"
    if docs.exists():
        shutil.rmtree(docs)
    for sub in ("weeks", "notebooks", "materials", "downloads"):
        (docs / sub).mkdir(parents=True)
    shutil.copytree(ASSETS, docs / "assets")
    (docs / ".nojekyll").touch()
    shutil.copy(OUT / "syllabus" / "syllabus.pdf", docs / "materials" / "00_course_syllabus.pdf")

    folders = {w: copy_materials(w, docs, answers) for w in WEEKS}
    archive = docs / "downloads" / "systemic-risk-course.zip"
    write_archive(archive, docs, answers)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda w: notebook_page(w, folders[w] / f"week{w:02d}_case_study.ipynb", docs / "notebooks" / f"week{w:02d}.html"), WEEKS))
        parsed = dict(zip(WEEKS, pool.map(parse_notes, WEEKS)))
    for w in WEEKS:
        (docs / "weeks" / f"week{w:02d}.html").write_text(build_week(w, parsed[w], folders[w], answers), encoding="utf-8")
    (docs / "index.html").write_text(build_index(archive), encoding="utf-8")
    (docs / "syllabus.html").write_text(build_syllabus(), encoding="utf-8")
    missing = ('<div class="wrap prose notfound"><h1>Page not found</h1><p>The page you asked for does not exist. Go to the '
               '<a href="index.html">course home page</a> or the <a href="index.html#schedule">schedule</a>.</p></div>')
    (docs / "404.html").write_text(page(f"Page not found | {COURSE}", missing), encoding="utf-8")
    print(f"site written to {docs}")


if __name__ == "__main__":
    main()
