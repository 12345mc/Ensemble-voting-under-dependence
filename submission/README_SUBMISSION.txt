DSAA2011 Task B Project 2 / Group 09
Ensemble Voting Beyond Independence

EXTRACT THE WHOLE ZIP
Report, presentation, notebook, and requirements are at the archive root.
task_b2/ contains experiment source and frozen results. submission/ contains the
reproduction runner, document builder, official LaTeX source, and template.
Keep the notebook together with these folders.

PYTHON ENVIRONMENT (tested with Python 3.12)
  python -m venv .venv
Windows PowerShell:
  .\.venv\Scripts\python.exe -m pip install -r requirements_09_taskB-project2.txt
  .\.venv\Scripts\python.exe submission/reproduce.py --mode smoke
Linux / macOS:
  .venv/bin/python -m pip install -r requirements_09_taskB-project2.txt
  .venv/bin/python submission/reproduce.py --mode smoke

FRESH VERIFICATION
Smoke mode reruns Part I-II checks, enumerates K=3/5 rules, and verifies all
rational inner-LP certificates for the triangle and star examples. It also runs
independent rational checks of the saved rule, batch and width certificates,
including four-pair batches, the spread scenario, and the dependence-path knots.

FULL REGENERATION
  python submission/reproduce.py --mode full
Use the virtual environment's Python above if it has not been activated.
This runs Parts 1-6, independent validation, the fixed-rule query extension,
and the extended budget and dependence-path experiments in pipeline.py.
Each worker runs in a fresh process.
Results are regenerated in task_b2/. Logs go to submission/reproduction_logs/.
All inputs are included synthetic moment scenarios; no remote dataset is needed.
Runtime may be several minutes. Timings and floating rounding can vary.

NOTEBOOK
If your notebook editor needs a registered kernel in this environment:
  python -m ipykernel install --user --name taskb09 --display-name "Task B Group 09"
Choose that kernel, open project_09_taskB-project2.ipynb, then Run All.
Default execution runs fresh smoke checks. Set RUN_FULL=True in the final cell
for full regeneration. Tables labeled frozen are supplied outputs.
No pandas, local machine paths, or runpy-based module reuse are required.

MATHEMATICAL SCOPE
Weighting search is exhaustive only for K=3 and K=5. Strict-majority ties receive
zero guaranteed credit. Exact certificates refer to specified rational inputs.
For the main Part 6 vector, the best guarantee under product responses is
163/200 at budgets three and four. For the spread vector, all 120 three-pair
batches give 9/10. Along the main triangle's linear path from product to upper
Frechet moments the guarantee is max(4/5, (163 - 93*lambda)/200). The three
certified knots are 0, 1/31 and 1; interpolation covers the intervening values.
Prose uses one-based labels; raw Python pair keys use zero-based indices.
Synthetic oracle experiments do not establish finite-sample coverage or real-data
predictive performance.

OPTIONAL DOCUMENT REBUILD
Experiments and notebook execution DO NOT require LaTeX. To rebuild the report,
presentation and submission ZIP, install Tectonic or a TeX distribution, then run:
  python submission/build_submission_pack.py
Automatic engine priority: tectonic, latexmk, pdflatex. Tectonic may download its
TeX bundle on the first build. Direct pdflatex/xelatex/lualatex run twice.
Select an engine explicitly, for example:
  python submission/build_submission_pack.py --latex-engine tectonic
  python submission/build_submission_pack.py --latex-engine pdflatex --latex-command "PATH/TO/pdflatex"
Environment variables TECTONIC, LATEXMK, or PDFLATEX may also name executables.
Compilers run from submission/ into temporary directories. The builder checks
6-8 main-text pages before References (later contributions excluded), and executes
the notebook before creating the ZIP in dist/.
Edit submission/report.tex for the paper and submission/presentation.tex for the slides.
Both PDFs use LaTeX math typesetting.

INTEGRITY
MANIFEST_SHA256.json records every archive member except itself. The ZIP contains
source plus outputs; copying only four top-level deliverables is insufficient
for reproduction.
