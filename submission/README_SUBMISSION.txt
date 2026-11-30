DSAA2011 Task B Project 2 / Group 09
Ensemble Voting under Dependence
Sharp Accuracy Bounds and the Cost of Pair Queries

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

REPLAY THE MAIN FIVE-CLASSIFIER EXPERIMENT (SECTION 5)
  python submission/reproduce.py --mode queries
This replays the two test protocols with NumPy and compares per-task costs
with the supplied records. Integer-law checks reproduce the early stop on the
eighth query of a familiar-family test instance (equal weights on models 1, 2,
and 5) and the separate input requiring all ten pairs. To run the early-stop
check alone, use
  python task_b2/research_extension/heldout_queries/verify_neighbor_example.py
Each column evaluates the same 64 distinct test moment vectors, with 16 per
mechanism. The first fit sees all four mechanisms during training. Each
held-out-family fit excludes one mechanism from both training and validation.
Policy checkpoints, validation choices, moment inputs, exact stopping labels
and baseline paths are under task_b2/research_extension/heldout_queries/.

To regenerate the two query figures, run:
  python task_b2/research_extension/plot_query_figures.py
The tree uses the three-model example and the exact stopping rule. The
histograms pair the neighbor and training-optimal fixed-order costs by test
task. Both vector PDFs are included under task_b2/research_extension/figures/.
The separate Graph DQN development run used seed 11 and the ten possible
hidden-triple locations. Its record is in
task_b2/research_extension/results/graph_dqn_development.json, from exRL commit
b377641245ee04621ba5e65152210df8f9db91a8.

REFIT POLICIES OR REGENERATE EXACT LABELS
For the optional CPU refit, follow the train and test commands in
task_b2/research_extension/heldout_queries/实验说明.txt. Training used
Python 3.14.6, torch==2.14.1 and numpy==2.4.6.
To regenerate the exact stopping labels, first extract the pinned exRL Python
sources at the root of the complete course archive:
  python -m zipfile -e task_b2/research_extension/heldout_queries/exrl_solver_source.zip .
The archive contains the 38 rl_query files from exRL commit
efc85be09f77c41b2de95e25c2a660c536f7306b. Then follow the experiment's
instructions (实验说明.txt), using the unpacked project root as EXRL. The
exact-label run also uses pycddlib==3.0.2 (GMP) on Python 3.12.

CHECK THE SHARP BOUNDS AND THREE-CLASSIFIER POLICIES (SECTIONS 1-4)
  python submission/reproduce.py --mode smoke
This checks the independent baseline, marginal bounds, three-classifier pair
moments and exact stopping gaps. It runs tabular Q-learning on the three
inputs in Section 4 and compares its costs with the optimal decision tree.
It also verifies rational certificates from the archived weighting experiments.

REGENERATE THE EARLIER PART 1-6 EXPERIMENTS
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
Default execution reads the supplied accuracy tables, runs smoke checks,
computes the hidden-triple query costs and replays both Section 5 protocols.
Set RUN_FULL=True in the final cell to regenerate the earlier experiments.
Model labels in the paper start at one. Python pair indices start at zero.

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
The English paper uses submission/report.tex, submission/report_body.tex and
the appendix files in submission/. The slide source is submission/presentation.tex.
Both PDFs use LaTeX math typesetting.

INTEGRITY
MANIFEST_SHA256.json records every archive member except itself. The ZIP contains
source plus outputs; copying only four top-level deliverables is insufficient
for reproduction.
