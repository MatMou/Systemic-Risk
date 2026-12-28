# Systemic Risk: Mechanisms, Measurement and Regulation

A ten-week master's course by Mathis Mourey, published as a static website with GitHub Pages. Each week has lecture notes, a problem set, a solution set, an Excel workbook and an executed Jupyter notebook with a study case.

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | The published website (HTML, PDFs, workbooks, notebooks). |
| `course_source/plan/` | LaTeX source of the syllabus, bibliography and style file. |
| `course_source/weeks/weekNN/` | LaTeX notes, workbook, and in `_build/` the problems, the notebook source and the scripts that compute every number. |
| `course_source/tools/config.py` | Course code, academic year, policies, repository name, week titles, summaries and readings. |
| `course_source/tools/` | `build_course.py` compiles PDFs and executes notebooks; `build_site.py` generates `docs/`. |
| `course_source/tools/site_assets/` | Style sheet (colour palette at the top), script, icon and animation of the site. `make_hero_gif.py` in `tools/` redraws the animation (it needs `cairocffi` and `ffmpeg`). |

## Publishing on GitHub Pages

1. Create a new public repository on GitHub named `Systemic-Risk`, without a README. For another name or account, first change `REPOSITORY` in `course_source/tools/config.py`.
2. On GitHub, open **Settings > Pages** and set **Source** to *GitHub Actions*.
3. From this folder, commit and push the files:
   ```
   git init
   git add -A
   git commit -m "Publish course site"
   git branch -M main
   git remote add origin https://github.com/MatMou/Systemic-Risk.git
   git push -u origin main
   ```
4. The workflow in `.github/workflows/deploy.yml` rebuilds the course and publishes it at `https://matmou.github.io/Systemic-Risk/`. Follow its progress in the **Actions** tab.

If a rebuild fails, run the workflow by hand (**Actions > Build and deploy course site > Run workflow**) with *Recompile PDFs and re-run notebooks* unchecked. It then publishes the committed `docs/` folder.

## Rebuilding after edits

Every push to `main` rebuilds the site. To build it on your own computer, you need a TeX distribution with `latexmk`, `pandoc`, `poppler-utils` and Python 3.12 or later.

```
pip install -r requirements.txt
cd course_source/tools
python build_course.py              # or: python build_course.py --weeks 3
python build_site.py --repo ../..   # regenerates docs/
```

## Solution sets

The site publishes the solution sets by default. `python build_site.py --repo ../.. --no-answers` leaves them out; so does a manual run of the workflow with *Publish solution sets* unchecked. The next push publishes them again. In both cases the solutions remain readable in `course_source/`, because the repository is public. To withhold them from students, keep `course_source/` in a private repository and publish only `docs/` built with `--no-answers`.

## Data

The sheet `README` of each workbook states whether data are real or simulated, with their source and date of retrieval. Real data come from the Kenneth R. French Data Library, FRED, the European Banking Authority, Eurostat, the Bank for International Settlements, the European Systemic Risk Board and the published accounts of two banks. Rights remain with these sources. Check their terms of use before publishing the workbooks, in particular those of the Kenneth R. French Data Library, whose files carry a copyright notice (weeks 1, 7 and 8).

The VIX and Moody's Baa spread used in week 7 are copyrighted. The workbook does not contain them, and the notebook downloads them from FRED, so week 7 needs an internet connection.

The scripts `_build/make_data.py` document how the workbooks were made. The build does not run them.
