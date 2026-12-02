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

RECOMPUTE THE FROZEN GRAPH POLICY RESULTS (SECTIONS 4.5 AND 4.6)
  python submission/reproduce.py --mode frozen-five
  python submission/reproduce.py --mode transfer-seven
Both commands run offline on CPU and use the records in
task_b2/research_extension/graph_results/. The default notebook runs both.

Section 4.5: n5-costs.csv contains task IDs, marginal profiles, task weights and
query counts for each matched training seed and policy. The primary test compares
384 previously unseen tasks across five seeds. Resampling whole marginal profiles
2,000 times gives the 95% interval. Expected mean queries: 9.138 versus 8.847,
a saving of 0.291 [0.195, 0.402]. The output also covers the other three test
banks and the family comparisons in the main text and Appendix E.

Section 4.6: training.json contains the query sequence for each hidden location
at each evaluated checkpoint. The command averages over all 35 seven-classifier
locations per seed, then over five seeds, and uses actual training counters to
price the first observed checkpoint reaching 8.8. Scratch uses 125,009 target
queries. Fine-tuning uses 50,046 target queries plus 75,011 source queries.

The two files are copies of task_RL/artifacts/verification/RG09/n5-costs.csv
and task_RL/artifacts/verification/RG07/training.json at exRL commit
801b3ee52cedd79b2efe8e63db1cc975f242710c. For training new networks or running
inference with the original checkpoints, see the R05 and R07 instructions and
the environment lock in that revision:
https://github.com/12345mc/Ensemble-voting-under-dependence/tree/801b3ee52cedd79b2efe8e63db1cc975f242710c/task_RL

REPLAY THE FIVE-CLASSIFIER PILOT AND FIXED-MARGINAL POLICIES (SECTION 4.5)
  python submission/reproduce.py --mode queries
The first output summarizes the 256 variable-marginal pilot tasks, including
the number of zero-gain runs that used all ten queries. The input CSV
task_b2/research_extension/results/five_model_pilot.csv preserves task ID,
family, query policy, full-information gain, gain over the best odd-sized
equal-weight subset, and actual queries from each pilot record.
Its source is task_extention/artifacts/verification/G07/pilot-conservative-g07.jsonl
at exRL commit fbd7ae78de62f997fe0706ff8c42e3ae40686f47. At the same
commit, task_extention/docs/project_report.md (Tables 3 and 4) records the
384-task Graph DQN validation and the 161-task planning comparison in Appendix E.

The remaining output replays the two fixed-marginal test protocols with NumPy and compares per-task costs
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
computes the hidden-triple query costs, replays both fixed-marginal protocols
and recomputes the five- and seven-classifier graph-policy results in Sections 4.5-4.6.
Set RUN_FULL=True in the final cell to regenerate the earlier experiments.
Model labels in the paper start at one. Python pair indices start at zero.

OPTIONAL DOCUMENT REBUILD
Experiments and notebook execution DO NOT require LaTeX. To rebuild the report
and repackage it with the submitted slide PDF, install Tectonic or a TeX distribution, then run:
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
the appendix files in submission/. The live presentation is the 43-page PowerPoint
export at the archive root: pages 1-24 are the talk and pages 25-43 are the Q&A appendix.
The builder reuses that PDF (in submission/dist/ in the project checkout).
After editing Group_09_Ensemble_Voting_under_Dependence_Combined.pptx, export all
slides to PDF and pass --slides-pdf PATH to the builder to package the new export.
The Beamer sources in submission/ belong to an earlier presentation.

INTEGRITY
MANIFEST_SHA256.json records every archive member except itself. The ZIP contains
source plus outputs; copying only four top-level deliverables is insufficient
for reproduction.
