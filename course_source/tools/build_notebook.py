"""Convert a percent-format script to a Jupyter notebook and execute it.

Usage:
    python build_notebook.py _build/case_study.py week03/week03_case_study.ipynb

Cell markers in the script:
    # %% [markdown]   opens a markdown cell; its lines start with "# "
    # %%              opens a code cell
The notebook runs with its working directory set to the folder of the
output file, so relative paths resolve inside the week folder. Exits with
status 1 and prints the failing cell if execution fails.
"""
import argparse
import os
import sys

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def strip_comment(line):
    """Remove the leading '# ' of a markdown line."""
    if line.startswith("# "):
        return line[2:]
    if line.strip() == "#":
        return ""
    return line


def split_cells(text):
    """Return a list of (kind, source) pairs from a percent-format script."""
    cells = []
    kind, lines = None, []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# %%"):
            if kind is not None:
                cells.append((kind, lines))
            kind = "markdown" if "[markdown]" in stripped else "code"
            lines = []
        elif kind is None:
            if stripped:
                kind, lines = "code", [line]
        else:
            lines.append(strip_comment(line) if kind == "markdown" else line)
    if kind is not None:
        cells.append((kind, lines))
    return [(k, "\n".join(src).strip("\n")) for k, src in cells if "".join(src).strip()]


def make_notebook(cells):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                 "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, source in cells:
        if kind == "markdown":
            nb.cells.append(nbformat.v4.new_markdown_cell(source))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(source))
    return nb


def execute(nb, workdir, timeout):
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": workdir}})
    client.execute()
    return nb


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script")
    parser.add_argument("notebook")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--no-execute", action="store_true")
    args = parser.parse_args()

    with open(args.script, encoding="utf-8") as f:
        cells = split_cells(f.read())
    nb = make_notebook(cells)
    workdir = os.path.dirname(os.path.abspath(args.notebook))
    os.makedirs(os.path.join(workdir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(workdir, "tables"), exist_ok=True)

    status = 0
    if not args.no_execute:
        try:
            execute(nb, workdir, args.timeout)
        except CellExecutionError as err:
            print("ERROR: a notebook cell failed.\n", str(err)[:3000])
            status = 1
    nbformat.write(nb, args.notebook)
    n_code = sum(1 for k, _ in cells if k == "code")
    print(f"{'FAILED' if status else 'OK'}: {args.notebook} "
          f"({len(cells)} cells, {n_code} code)")
    sys.exit(status)


if __name__ == "__main__":
    main()
