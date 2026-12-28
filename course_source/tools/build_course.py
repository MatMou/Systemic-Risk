#!/usr/bin/env python3
"""Compile the PDFs and execute the notebooks of the course.

Works on a copy of the sources in course_source/out, so the sources stay unchanged. For every week:
theory figures, executed notebook, lecture notes, answers, problem set and solution set. The equation
numbers that the website needs are written to out/weekNN/labels.json.

Usage:
    python build_course.py                 all weeks
    python build_course.py --weeks 3 7     selected weeks
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from config import ACADEMIC_YEAR, AUTHOR, BRANCH, COURSE, COURSE_CODE, POLICIES, REPOSITORY, WEEKS

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
OUT = ROOT / "out"
AFFILIATION = r"The Hague University of Applied Sciences (THUAS), The Hague, The Netherlands; Universit\'e Grenoble Alpes, Grenoble, France."
INSTRUCTIONS = {
    False: r"\noindent This problem set practises the lecture notes of week {w}. Show every step of your work. Data problems use the workbook \texttt{{week{n}\_data.xlsx}}; each problem names the sheet it uses.",
    True: r"\noindent Worked solutions to the problem set of week {w}. Equation numbers refer to the lecture notes. Numerical answers are computed from \texttt{{week{n}\_data.xlsx}}; final answers are highlighted.",
}
SETUP_CELL = '''# %% [markdown]
# *Outside the course folder (for example in Google Colab), the next cell downloads the workbook of the week.*

# %%
import os
import urllib.request

for folder in ("figures", "tables"):
    os.makedirs(folder, exist_ok=True)
if not os.path.exists("{name}"):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/{repo}/{branch}/docs/materials/week{n}/{name}", "{name}")

'''


def run(command, cwd):
    """Run a command and stop with its output if it fails."""
    result = subprocess.run([str(c) for c in command], cwd=cwd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(map(str, command))} failed in {cwd}\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    return result.stdout


def fill_placeholders(text):
    """Insert course code and academic year, or remove their placeholders."""
    text = text.replace("[COURSE CODE] " + COURSE, (COURSE_CODE + " " + COURSE).strip())
    text = text.replace("Syllabus, [ACADEMIC YEAR]", "Syllabus" + (", " + ACADEMIC_YEAR if ACADEMIC_YEAR else ""))
    return text.replace("[COURSE CODE]", COURSE_CODE).replace("[ACADEMIC YEAR]", ACADEMIC_YEAR)


def fix_style(path):
    """Print the course name alone in the header if there is no course code."""
    text = path.read_text(encoding="utf-8").replace("[COURSE CODE]", COURSE_CODE)
    if not COURSE_CODE:
        text = text.replace(r"\coursecode\ \coursename", r"\coursename")
    path.write_text(text, encoding="utf-8")


def compile_tex(folder, name):
    """Compile one document and return the numbers of its labels."""
    result = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"], cwd=folder, capture_output=True, text=True, errors="replace")
    log = (folder / f"{name}.log").read_text(encoding="latin-1") if (folder / f"{name}.log").exists() else result.stdout
    if result.returncode:
        raise RuntimeError(f"{folder / name}.tex did not compile\n" + "\n".join(re.findall(r"^!.*(?:\n.*){0,4}", log, re.M))[:3000])
    if re.search(r"(Citation|Reference) `[^']*' .*undefined", log):
        raise RuntimeError(f"{folder / name}.tex has undefined references")
    aux = (folder / f"{name}.aux").read_text(encoding="latin-1")
    labels = {}
    for key, number in re.findall(r"\\newlabel\{([^}@]+)\}\{\{([^{}]*)\}", aux):
        labels[key] = {"number": number}
    for key, kind in re.findall(r"\\newlabel\{([^}@]+)@cref\}\{\{\[([a-z]+)\]", aux):
        labels.setdefault(key, {})["kind"] = kind
    for ending in ("aux", "bbl", "blg", "fdb_latexmk", "fls", "log", "out", "toc"):
        (folder / f"{name}.{ending}").unlink(missing_ok=True)
    return labels


def build_problem_documents(folder, w):
    """Problem set and solution set from one body file."""
    n = f"{w:02d}"
    body = (folder / "_build" / "problems_body.tex").read_text(encoding="utf-8").strip()
    notes = (folder / f"week{n}_lecture_notes.tex").read_text(encoding="utf-8")
    title = re.search(r"\\title\{\\textbf\{Week \d+: (.*?)\}\\\\", notes).group(1)
    template = (TOOLS / "problem_set_template.tex").read_text(encoding="utf-8")
    for solutions, name, label in ((False, "problem_set", "Problem set"), (True, "solutions", "Solution set")):
        values = {"SOLOPTION": "solutions" if solutions else "", "COURSECODE": COURSE_CODE, "COURSENAME": COURSE, "WEEK": str(w), "DOCTYPE": label, "TITLE": title,
                  "AUTHOR": AUTHOR + r"\thanks{" + AFFILIATION + "}", "DATE": ACADEMIC_YEAR, "INSTRUCTIONS": INSTRUCTIONS[solutions].format(w=w, n=n), "BODY": body,
                  "BIBLIOGRAPHY": r"\bibliography{references}" if r"\cite" in body else ""}
        text = template
        for key, value in values.items():
            text = text.replace(f"%%{key}%%", value)
        if not solutions:   # the public source of the problem set must not contain the solutions
            text = re.sub(r"\\begin\{solution\}.*?\\end\{solution\}[ \t]*\n?", "", text, flags=re.S)
        (folder / f"week{n}_{name}.tex").write_text(text, encoding="utf-8")
        compile_tex(folder, f"week{n}_{name}")


def add_setup_cell(script, w):
    """Insert the cell that finds the workbook after the introduction of the notebook."""
    n = f"{w:02d}"
    repo = os.environ.get("GITHUB_REPOSITORY", REPOSITORY)
    cell = SETUP_CELL.format(name=f"week{n}_data.xlsx", repo=repo, branch=BRANCH, n=n)
    text = script.read_text(encoding="utf-8")
    second = text.index("# %%", text.index("# %% [markdown]") + 5)
    script.write_text(text[:second] + cell + text[second:], encoding="utf-8")


def build_week(w):
    n = f"{w:02d}"
    folder = OUT / f"week{n}"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(ROOT / "weeks" / f"week{n}", folder)
    for sub in ("figures", "tables"):
        (folder / sub).mkdir(exist_ok=True)
    notes = folder / f"week{n}_lecture_notes.tex"
    notes.write_text(fill_placeholders(notes.read_text(encoding="utf-8")), encoding="utf-8")
    fix_style(folder / "coursestyle.sty")
    add_setup_cell(folder / "_build" / "case_study.py", w)
    run([sys.executable, "_build/theory.py"], folder)
    run([sys.executable, TOOLS / "build_notebook.py", "_build/case_study.py", f"week{n}_case_study.ipynb"], folder)
    run([sys.executable, "_build/solve.py"], folder)
    labels = compile_tex(folder, f"week{n}_lecture_notes")
    (folder / "labels.json").write_text(json.dumps(labels, indent=0), encoding="utf-8")
    build_problem_documents(folder, w)
    shutil.rmtree(folder / "_build" / "__pycache__", ignore_errors=True)
    return w


def build_syllabus():
    folder = OUT / "syllabus"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(ROOT / "plan", folder)
    fix_style(folder / "coursestyle.sty")
    path = folder / "syllabus.tex"
    text = fill_placeholders(path.read_text(encoding="utf-8"))
    if all(POLICIES.values()):
        for key, value in POLICIES.items():
            text = text.replace(f"[POLICY: {key}]", value)
    else:
        text = re.sub(r"\\section\{Organisation and policies\}.*?(?=\\bibliography)", "", text, flags=re.S)
    path.write_text(text, encoding="utf-8")
    compile_tex(folder, "syllabus")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weeks", type=int, nargs="+", default=list(WEEKS))
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    build_syllabus()
    print("syllabus done", flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for w in pool.map(build_week, args.weeks):
            print(f"week {w} done", flush=True)


if __name__ == "__main__":
    main()
