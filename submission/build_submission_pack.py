"""Build Group 09's self-contained submission from the official LaTeX report.

Run: python submission/build_submission_pack.py
Experiments use submission/reproduce.py and do not require LaTeX.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
DIST = SUBMISSION / "dist"
STEM = "09_taskB-project2"
MODULES = ("part1", "part2", "part3", "part4", "part5", "part5_validation",
           "research_extension", "part6_joint_design")
QUERY_FIGURES = {
    "task_b2/research_extension/figures/three_model_query_tree.pdf",
    "task_b2/research_extension/figures/paired_query_savings.pdf",
}


def main_text_page_count(reader):
    """Recognize References with optional NeurIPS review-mode line numbers."""
    heading = re.compile(r"^\s*(?:\d+\s*)?References(?:\s*\d+)?\s*$")
    for index, page in enumerate(reader.pages):
        lines = [line.strip() for line in page.extract_text().splitlines() if line.strip()]
        position = next((i for i, line in enumerate(lines) if heading.fullmatch(line)), None)
        if position is not None:
            preceding = [line for line in lines[:position] if not line.isdigit()]
            return index + bool(preceding)
    raise RuntimeError("Cannot locate the References heading to check the main-text page limit")


def compile_document(source, engine, command):
    """Compile from submission/ into a fresh temporary directory.

    Tectonic/latexmk manage reruns. Direct LaTeX engines run twice. A compiler
    failure never copies a stale report over the previous deliverable.
    """
    if not source.is_file():
        raise FileNotFoundError(f"LaTeX source is missing: {source}")
    if command:
        executable = shutil.which(command) or str(Path(command).resolve())
        if not Path(executable).is_file():
            raise FileNotFoundError(f"LaTeX executable not found: {command}")
        if engine == "auto":
            engine = Path(executable).stem.lower()
    else:
        candidates = ("tectonic", "latexmk", "pdflatex") if engine == "auto" else (engine,)
        found = [(name, os.environ.get(name.upper()) or shutil.which(name)) for name in candidates]
        selected = next(((name, path) for name, path in found if path), None)
        if selected is None:
            raise RuntimeError("Install Tectonic or TeX for document builds, or specify "
                               "--latex-engine and --latex-command. Experiment reruns do not need LaTeX.")
        engine, executable = selected
    if engine not in {"tectonic", "latexmk", "pdflatex", "xelatex", "lualatex"}:
        raise ValueError(f"Unsupported engine {engine!r}; specify --latex-engine explicitly")
    DIST.mkdir(parents=True, exist_ok=True)
    log_path = DIST / f"{source.stem}_build.log"
    with tempfile.TemporaryDirectory(prefix=f"taskb_{source.stem}_") as temporary:
        output = Path(temporary).resolve()
        if engine == "tectonic":
            args = [executable, "--keep-logs", "--outdir", str(output), str(source)]
            passes = 1
        elif engine == "latexmk":
            args = [executable, "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                    "-file-line-error", f"-outdir={output}", str(source)]
            passes = 1
        else:
            args = [executable, "-interaction=nonstopmode", "-halt-on-error",
                    "-file-line-error", f"-output-directory={output}", str(source)]
            passes = 2
        log = []
        for pass_number in range(1, passes + 1):
            result = subprocess.run(args, cwd=SUBMISSION, text=True, encoding="utf-8",
                                    errors="replace", stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, check=False)
            log.append(f"Pass {pass_number}: {engine}\n{result.stdout}")
            log_path.write_text("\n".join(log), encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"{engine} failed; see {log_path}\n"
                                   + result.stdout[-6000:])
        built = output / source.with_suffix(".pdf").name
        if not built.is_file():
            raise RuntimeError(f"Compiler did not produce {built.name}")
        from pypdf import PdfReader
        reader = PdfReader(built)
        pages = len(reader.pages)
        if source.stem == "report":
            main_pages = main_text_page_count(reader)
            if not 6 <= main_pages <= 8:
                raise RuntimeError(f"Main text uses {main_pages} pages; submission requires 6–8, "
                                   "excluding references and later contribution statements")
        destination = DIST / f"{source.stem}_{STEM}.pdf"
        shutil.copy2(built, destination)
    print(f"{source.name}: {pages} pages, compiled with {engine}")
    return destination, pages


def build_report(engine="auto", command=None):
    return compile_document(SUBMISSION / "report.tex", engine, command)


def build_presentation(engine="auto", command=None):
    destination, _ = compile_document(SUBMISSION / "presentation.tex", engine, command)
    return destination


def build_notebook(execute=True):
    import nbformat as nbf
    m, c = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        m("# Ensemble Voting under Dependence\n\n"
          "Sharp Accuracy Bounds and the Cost of Pair Queries. DSAA2011, Group 09.\n\n"
          "Extract the complete course ZIP and install the supplied requirements. "
          "The first cells follow Sections 1–5 of the report. Model numbers in the text start at one."),
        c("from pathlib import Path\nimport csv, os, subprocess, sys\n\n"
          "ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) "
          "if (p/'task_b2/part1').is_dir() and (p/'submission/reproduce.py').is_file()), None)\n"
          "if ROOT is None:\n    raise RuntimeError('Extract the complete ZIP and run from its root.')\n\n"
          "def rerun(mode):\n"
          "    result = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(ROOT/'submission/reproduce.py'), "
          "'--mode', mode], cwd=ROOT, text=True, encoding='utf-8', errors='replace', "
          "stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n"
          "    print(result.stdout)\n    result.check_returncode()\n\n"
          "print('Python', sys.version.split()[0])"),
        m("## Sections 1–3. Accuracy bounds for equal-weight majority\n\n"
          "The supplied tables compare independent votes with the sharp marginal bound and "
          "show how much uncertainty remains after fixing pair moments. "
          "The next section's smoke run verifies the underlying formulas."),
        c("def table(relative):\n"
          "    with (ROOT/relative).open(encoding='utf-8', newline='') as stream:\n"
          "        return list(csv.DictReader(stream))\n\n"
          "for row in table('task_b2/part2/results/equal_accuracy_comparison.csv'):\n"
          "    if float(row['p']) == 0.7 and int(row['K']) in (1, 3, 5, 9):\n"
          "        print({key: row[key] for key in ('K','independent_accuracy','sharp_worst_accuracy')})\n"
          "print('Three classifiers with specified pair moments')\n"
          "for row in table('task_b2/part3/results/example_bounds.csv'):\n"
          "    print({key: row[key] for key in ('case','p','rho','A_min','A_max')})"),
        m("## Section 4. When can three classifiers stop querying?\n\n"
          "The smoke run checks the sharp guarantees and stopping gaps against enumerated "
          "joint laws. On the paper's three equally likely inputs it compares the optimal "
          "fixed order, adaptive dynamic program, and tabular Q-learning under three cost schedules. "
          "The output also includes checks of the archived weighting and batch experiments."),
        c("rerun('smoke')"),
        m("## Section 5. Hidden triple with five classifiers\n\n"
          "All ten locations are equally likely and each classifier has accuracy 3/4. "
          "For tolerance below 1/8, all three internal pairs must be measured. "
          "Compute the optimal mean and worst-case query counts from the decision trees."),
        c("sys.path.insert(0, str(ROOT/'task_b2/research_extension'))\n"
          "from hidden_triangle_queries import query_costs, verify_population\n\n"
          "verify_population(5)\n"
          "adaptive_mean, _, adaptive_worst, fixed_mean, fixed_worst = query_costs(5)\n"
          "print('Adaptive mean and worst case:', adaptive_mean, adaptive_worst)\n"
          "print('Fixed-order mean and worst case:', fixed_mean, fixed_worst)"),
        m("## Section 5. Query policies on new tasks\n\n"
          "Each policy uses the same stopping rule with tolerance 0.01. Replay the stored policies "
          "on 64 distinct test moment vectors, balanced across four dependence mechanisms. "
          "The second column pools four fits, each tested on the family excluded from its "
          "training and validation data. The replay also identifies the weights certified after "
          "eight queries on one test input and checks a second input that requires all ten pairs."),
        c("rerun('queries')"),
        m("## Optional. Regenerate earlier experiments\n\n"
          "Set RUN_FULL=True in the cell below to regenerate the archived Part 1–6 modules, "
          "including fixed-rule queries, batch selection, and dependence paths. The logs are "
          "written to submission/reproduction_logs/. To regenerate certification labels or "
          "retrain the Section 5 policies, follow task_b2/research_extension/heldout_queries/实验说明.txt."),
        c("RUN_FULL = os.environ.get('TASK_B_FULL_REPRO') == '1'\n"
          "if RUN_FULL:\n    rerun('full')"),
    ])
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata.language_info = {"name": "python", "version": sys.version.split()[0]}
    if execute:
        from jupyter_client import KernelManager
        from nbclient import NotebookClient
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        NotebookClient(notebook, timeout=1800, km=manager,
                       resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.validate(notebook)
    destination = DIST / f"project_{STEM}.ipynb"
    DIST.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, destination)
    print(f"Notebook: {'executed' if execute else 'not executed'}")
    return destination


def build_requirements():
    requirements = (ROOT / "task_b2/part5/requirements.txt").read_text(encoding="utf-8")
    requirements += ("\n# Document-build extras; experiment reruns do not need LaTeX.\n"
                     "reportlab==4.4.9\npypdf==6.21.4\ncharset-normalizer==3.5.3\n")
    requirements += ("\n# Frozen policy replay uses the NumPy version above.\n"
                     "# Optional exact-label regeneration on Python 3.12: pycddlib==3.0.2 (GMP).\n"
                     "# Optional CPU training environment: Python 3.14.6, torch==2.14.1, numpy==2.4.6.\n")
    destination = DIST / f"requirements_{STEM}.txt"
    destination.write_text(requirements, encoding="utf-8")
    return destination


def archive_sources():
    """Include source/results, never environments or caches."""
    allowed = {".py", ".json", ".csv", ".png", ".svg", ".txt", ".bib", ".ipynb", ".md"}
    excluded = {"__pycache__", ".jupyter_runtime", ".ipynb_checkpoints", "reproduction_logs",
                "tmp", ".matplotlib", ".mplconfig"}
    for module in MODULES:
        module_root = ROOT / "task_b2" / module
        for path in sorted(module_root.rglob("*")):
            relative_parts = {part.lower() for part in path.relative_to(module_root).parts}
            archive_name = path.relative_to(ROOT).as_posix()
            query_evidence = ("heldout_queries" in relative_parts and
                              path.name in {"checkpoints.npz", "exrl_solver_source.zip"})
            if path.is_file() and not excluded.intersection(relative_parts):
                if path.suffix in allowed or query_evidence or archive_name in QUERY_FIGURES:
                    yield path, archive_name
    for path in sorted(SUBMISSION.iterdir()):
        if path.is_file() and path.suffix in {".py", ".tex", ".sty", ".bib", ".txt", ".md"}:
            yield path, path.relative_to(ROOT).as_posix()


def build_zip(paths):
    destination = DIST / f"{STEM}.zip"
    sources = [(path, path.name) for path in paths] + list(archive_sources())
    names = [name for _, name in sources]
    if len(names) != len(set(names)):
        raise RuntimeError("Duplicate archive entries")
    manifest = {name: hashlib.sha256(path.read_bytes()).hexdigest() for path, name in sources}
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in sources:
            archive.write(path, arcname=name)
        archive.writestr("MANIFEST_SHA256.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(destination) as archive:
        if bad := archive.testzip():
            raise RuntimeError(f"Corrupt archive member: {bad}")
        required = {"submission/reproduce.py", "submission/report.tex", "submission/presentation.tex", "task_b2/part5/search_example.json",
                    "task_b2/part4/ensemble_lp.py", "task_b2/research_extension/pair_query.py"}
        required.update(QUERY_FIGURES)
        required.add("task_b2/research_extension/results/graph_dqn_development.json")
        query_dir = "task_b2/research_extension/heldout_queries/"
        required.update(query_dir + name for name in (
            "tasks.json", "exrl_solver_source.zip", "checkpoints.npz",
            "verify_ten_query_witness.py", "verify_neighbor_example.py",
            *(f"leave_family_out/F{i}/checkpoints.npz" for i in range(1, 5))))
        if missing := sorted(required - set(archive.namelist())):
            raise RuntimeError(f"Archive incomplete: {missing}")
    print(f"ZIP: {len(sources)} files plus SHA-256 manifest")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latex-engine", default="auto",
                        choices=("auto", "tectonic", "latexmk", "pdflatex", "xelatex", "lualatex"))
    parser.add_argument("--latex-command", help="Full path to the chosen engine executable")
    parser.add_argument("--skip-notebook-execution", action="store_true",
                        help="Build an unexecuted notebook (development only)")
    args = parser.parse_args()
    DIST.mkdir(parents=True, exist_ok=True)
    report, _ = build_report(args.latex_engine, args.latex_command)
    slides = build_presentation(args.latex_engine, args.latex_command)
    notebook = build_notebook(execute=not args.skip_notebook_execution)
    requirements = build_requirements()
    readme = DIST / "README_SUBMISSION.txt"
    shutil.copy2(SUBMISSION / "README_SUBMISSION.txt", readme)
    build_zip([report, slides, notebook, requirements, readme])


if __name__ == "__main__":
    main()
