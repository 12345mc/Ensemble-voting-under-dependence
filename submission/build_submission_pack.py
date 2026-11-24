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
        m("# Ensemble Voting Beyond Independence\n\nDSAA2011 Task B Project 2, Group 09.\n\n"
          "Extract the **whole ZIP** and install the pinned requirements. Fresh checks run in "
          "a separate process. Later cells explicitly label frozen tables. Experiments need no LaTeX.\n\n"
          "Prose uses one-based model labels; raw module keys use zero-based indices."),
        c("from pathlib import Path\nfrom fractions import Fraction\nimport csv, json, os, subprocess, sys\n"
          "ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) "
          "if (p/'task_b2/part1').is_dir() and (p/'submission/reproduce.py').is_file()), None)\n"
          "if ROOT is None:\n    raise RuntimeError('Extract the complete ZIP and run from its root.')\n"
          "print('Python:', sys.version.split()[0])\nprint('Found the packaged experiment source in task_b2/.')"),
        m("## Fresh verification\n\nRecompute Part I–II checks, complete K=3/5 rule counts, "
          "and the rational certificates for the triangle, star, and query experiments. "
          "This smoke run does not regenerate every experiment."),
        c("def rerun(mode):\n"
          "    result = subprocess.run([sys.executable, '-B', str(ROOT/'submission/reproduce.py'), "
          "'--mode', mode], cwd=ROOT, text=True, encoding='utf-8', errors='replace', "
          "stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n"
          "    print(result.stdout)\n    result.check_returncode()\nrerun('smoke')"),
        m("## Frozen course results\n\nFull mode below regenerates these supplied tables."),
        c("def table(relative):\n"
          "    with (ROOT/relative).open(encoding='utf-8', newline='') as stream:\n"
          "        return list(csv.DictReader(stream))\n"
          "for row in table('task_b2/part2/results/equal_accuracy_comparison.csv'):\n"
          "    if float(row['p']) == 0.6:\n"
          "        print({key:row[key] for key in ('K','independent_accuracy','sharp_worst_accuracy')})\n"
          "print('K=3 examples:')\n"
          "for row in table('task_b2/part3/results/example_bounds.csv'):\n"
          "    print({key:row[key] for key in ('case','p','rho','A_min','A_max')})"),
        m("## Frozen weighted and query results\n\nThe triangle value 163/200 conditions on "
          "specified product responses. It does not improve the ex-ante worst-case query value. "
          "Exact certificates establish all 175 conditional batch values and all 120 three-pair widths."),
        c("for row in table('task_b2/part5/results/design_comparison.csv'):\n"
          "    if row['scenario'] in ('equal70_K5_marginals','constructed_star_example'):\n"
          "        print({key:row[key] for key in ('scenario','best_single','best_odd_subset_lower','optimal_lower_exact')})\n"
          "p6=ROOT/'task_b2/part6_joint_design/results'\n"
          "bundle=json.loads((p6/'batch_certificates.json').read_text(encoding='utf-8'))\n"
          "audit=json.loads((p6/'verification.json').read_text(encoding='utf-8'))['batch_certificate_audit']\n"
          "print('Batch size | count | best conditional guarantee')\n"
          "for size in (1,2,3):\n"
          "    rows=[r for r in bundle['batches'] if len(r['batch'].split(';'))==size]\n"
          "    print(size, '|', len(rows), '|', str(max(Fraction(r['maximin_product']) for r in rows)))\n"
          "print('Exactly verified widths:', audit['width_certificates'])\n"
          "print('Width minimizer (1-based): {(1,2),(1,3),(1,4)}; width =', audit['minimum_width'])\n"
          "print('Gain batch (1-based): {(3,4),(3,5),(4,5)}; width =', audit['triangle_width'])\n"
          "tri=json.loads((p6/'top_triangle_certificate.json').read_text(encoding='utf-8'))\n"
          "print('Triangle:', tri['exact_guarantee'], '; weights:', ','.join(tri['weights']), "
          "'; rule certificates:', tri['independent_certificate_audit']['rule_certificates'])"),
        m("## Frozen budget and marginal-profile comparison\n\n"
          "With the original marginals and product responses, exactly 7 of 210 four-pair batches "
          "improve. They contain the top triangle **{(3,4),(3,5),(4,5)}** plus any one of the "
          "seven remaining pairs. Their optimal guarantee stays **163/200**; all other "
          "four-pair batches give **4/5**.\n\n"
          "For the spread marginals **(11/20,13/20,7/10,4/5,9/10)**, every one of the 120 "
          "three-pair product-response batches gives **9/10**. All batches tie for reweighting. "
          "Every width minimizer is also reweighting-optimal, so there is no strict objective "
          "conflict. The exact archive includes a common adverse law for each "
          "batch and primal/dual width certificates."),
        c("pipeline=json.loads((p6/'pipeline_exact_witnesses.json').read_text(encoding='utf-8'))\n"
          "def one_based_batch(key):\n"
          "    return '{' + ','.join('(' + ','.join(str(int(i)+1) for i in edge.split('-')) + ')' "
          "for edge in key.split(';')) + '}'\n"
          "for group in ('het_linear_b4','het_spread_b3'):\n"
          "    info=pipeline['audit']['groups'][group]\n"
          "    print(group, ': batches =', len(pipeline['groups'][group]['batches']))\n"
          "    print('Exact conditional values and counts:', info['maximin_values'])\n"
          "    print('Best conditional guarantee:', info['maximum_product_value'])\n"
          "    print('Strict-gain batches:', [one_based_batch(key) for key in info['strict_gain_batches']])\n"
          "    print('Minimum worst-response width:', info['minimum_width'])\n"
          "    print('Width minimizers:', [one_based_batch(key) for key in info['width_minimizers']])\n"
          "    print('Width and reweighting optimal sets intersect:', info['optimal_sets_intersect'])"),
        m("## Exact dependence sensitivity\n\n"
          "Return to **p=(3/5,13/20,7/10,3/4,4/5)** and query only the top triangle. "
          "For **0 <= lambda <= 1**, set **q_ij(lambda)=(1-lambda)p_i p_j + lambda min(p_i,p_j)** "
          "on those three pairs; all other pairs remain unobserved. Then\n\n"
          "**V(lambda)=max{4/5,(163-93 lambda)/200}**.\n\n"
          "Strict improvement holds exactly for **0 <= lambda < 1/31**. The polynomial "
          "**-2+2(Z3+Z4+Z5)-(Z3 Z4+Z3 Z5+Z4 Z5)** lies below the three-model majority payoff "
          "and has expectation **(163-93 lambda)/200**. Singleton 5 supplies the other lower bound. "
          "Three compatible rational laws at **lambda=0,1/31,1** simultaneously bound all 81 rules "
          "by **163/200,4/5,4/5**. Interpolating neighboring laws linearly preserves the prescribed "
          "moments and gives the matching upper bound on each entire interval. Thus this is a "
          "continuum result, not an inference from a sampled curve. It remains conditional on "
          "the specified response path."),
        c("path_audit=pipeline['audit']['lambda_path']\n"
          "print('Exact response-path formula:', path_audit['formula'])\n"
          "print('Certified knots:', path_audit['knots'])\n"
          "print('Values at knots:', path_audit['node_values'])\n"
          "print('Strict-gain interval:', path_audit['strict_gain_interval'])"),
        m("## Full regeneration\n\nSet `RUN_FULL=True`, or launch with `TASK_B_FULL_REPRO=1`. "
          "Every module and the independent validation scripts run in separate processes. "
          "Results are updated; process logs go under `submission/reproduction_logs/`. "
          "Runtime may be several minutes."),
        c("RUN_FULL = os.environ.get('TASK_B_FULL_REPRO') == '1'\n"
          "if RUN_FULL:\n    rerun('full')\n"
          "else:\n    print('Full regeneration not requested. Fresh smoke verification ran above.')"),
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
            if path.is_file() and path.suffix in allowed and not excluded.intersection(relative_parts):
                yield path, path.relative_to(ROOT).as_posix()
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
