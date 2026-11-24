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


def build_report(engine="auto", command=None):
    """Compile from submission/ into a fresh temporary directory.

    Tectonic/latexmk manage reruns. Direct LaTeX engines run twice. A compiler
    failure never copies a stale report over the previous deliverable.
    """
    source = SUBMISSION / "report.tex"
    if not source.is_file():
        raise FileNotFoundError(f"Official report source is missing: {source}")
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
    with tempfile.TemporaryDirectory(prefix="taskb_report_") as temporary:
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
            (DIST / "report_build.log").write_text("\n".join(log), encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"{engine} failed; see {DIST / 'report_build.log'}\n"
                                   + result.stdout[-6000:])
        built = output / "report.pdf"
        if not built.is_file():
            raise RuntimeError("Compiler did not produce a fresh report.pdf")
        from pypdf import PdfReader
        reader = PdfReader(built)
        pages = len(reader.pages)
        main_pages = main_text_page_count(reader)
        if not 6 <= main_pages <= 8:
            raise RuntimeError(f"Main text uses {main_pages} pages; submission requires 6–8, "
                               "excluding references and later contribution statements")
        destination = DIST / f"report_{STEM}.pdf"
        shutil.copy2(built, destination)
    print(f"Report: {main_pages} main-text pages, {pages} total, compiled with {engine}")
    return destination, pages


def build_presentation():
    """PDF slides with portable built-in fonts and one-based model labels."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image
    from reportlab.lib.utils import ImageReader
    ink = colors.HexColor("#19344b")
    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=28,
                           leading=34, textColor=ink, spaceAfter=20)
    heading = ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=24,
                             leading=29, textColor=ink, spaceAfter=22)
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=17, leading=24,
                          spaceAfter=15, textColor=colors.HexColor("#26333b"))
    formula = ParagraphStyle("formula", parent=body, fontName="Helvetica-Bold",
                             textColor=colors.HexColor("#1e6b68"), spaceAfter=18)
    small = ParagraphStyle("small", parent=body, fontSize=12, leading=17,
                           textColor=colors.HexColor("#576672"))
    slides = [
        ("Ensemble Voting Beyond Independence", [
            ("DSAA2011 / Task B Project 2 / Group 09", body),
            ("Sharp majority bounds, robust weights, and the value of pair information", body),
            ("Binary correctness indicators. Model labels start at 1.", small)]),
        ("What supports a voting guarantee?", [
            ("Z<sub>i</sub> = 1 when model i is correct, with P(Z<sub>i</sub> = 1) = p<sub>i</sub>.", body),
            ("For odd K, majority succeeds when S = sum Z<sub>i</sub> &gt; K/2.", formula),
            ("Independence specifies a joint law. Marginals and pair moments usually leave many compatible joint laws.", body),
            ("We first bound a fixed rule, then optimize nonnegative weights, and finally examine queries.", body)]),
        ("Part I: two couplings, different guarantees", [
            ("Independence, K = 2m - 1: A<sub>K+2</sub> - A<sub>K</sub> = C(2m-1,m-1)[p(1-p)]<super>m</super>(2p-1).", formula),
            ("Proof idea: condition on the old vote being one vote from the threshold. With p &gt; 1/2, gains exceed losses.", body),
            ("Margins only, common p: L = max(0, [Kp - (m-1)]/[K-m+1]).", formula),
            ("S &lt;= (m-1) + (K-m+1)1{S &gt;= m} gives the lower bound. Mixing uniform subsets of size m-1 with the all-correct state attains its positive branch.", small)]),
        ("Part II: one free triple moment", [
            ("For K=3 with common p and pair moment q, set t = P(111). Symmetrization preserves constraints and the objective.", body),
            ("P(111)=t, each P(110)=q-t, each P(100)=p-2q+t, P(000)=1-3p+3q-t.", formula),
            ("Nonnegative masses give max(0,2q-p) &lt;= t &lt;= min(q,1-3p+3q). Majority accuracy is 3q-2t. Both sharp endpoints are attained.", body),
            ("p=0.7, q=0.49 give [0.73,0.91]. Zero pairwise correlation does not imply mutual independence.", small)]),
        ("LPs extend the calculation beyond symmetry", [
            ("One variable for each of the 2<super>K</super> binary states. Constraints enforce normalization, marginals, and observed pair moments.", body),
            ("Minimize or maximize the fixed voting payoff over compatible joint laws.", formula),
            ("A primal distribution attains a bound. A feasible dual solution with the same value certifies optimality.", body),
            ("Exchangeable reduction requires symmetric constraints and payoff. Numerical residual checks and exact rational certificates are reported separately.", small)]),
        ("Robust weights need dependence information", [
            ("w<sub>i</sub> &gt;= 0, sum w<sub>i</sub> = 1. A state wins exactly when w<super>T</super>z &gt; 1/2. Ties receive zero guaranteed credit.", body),
            ("Maximize the minimum compatible-law accuracy. Complete rule enumeration covers K=3 and K=5.", body),
            ("Margins alone: optimal guarantee = p* = max p<sub>i</sub>.", formula),
            ("Proof: Z<sub>i</sub>=1{U&lt;p<sub>i</sub>} is one common adverse law. Every allowed rule fails when U &gt;= p*. The best singleton attains p*.", small),
            ("With specified pair information, star weights (1,1,3,1,1)/7 attain 37/38, versus 18/19 for the best odd equal-weight subset.", small)]),
        ("Queries: a sharp adversarial boundary", [
            ("Any single feasible pair response still gives weighted maximin p*, for every K.", formula),
            ("Proof idea: put the queried intersection inside an event C of mass p*. Put all other correct events inside C. Outside C, at most one queried model is correct. A non-dictatorial strict majority fails there.", body),
            ("Even arbitrarily many adaptive queries cannot improve the ex-ante worst-case value from marginals alone: the common-U law remains an adversarial oracle.", body),
            ("Improvement for a particular response is a conditional result, not an ex-ante worst-case improvement.", small)]),
        ("A conditional batch comparison", [
            ("p=(3/5,13/20,7/10,3/4,4/5). The synthetic oracle returns q<sub>ij</sub>=p<sub>i</sub>p<sub>j</sub> only for queried pairs.", body),
            ("Of 120 three-pair batches, only {(3,4),(3,5),(4,5)} improves the conditional weighted guarantee: 163/200 &gt; 4/5, with (0,0,1/3,1/3,1/3).", formula),
            ("The batch minimizing worst-case majority width is {(1,2),(1,3),(1,4)}: residual width 7/15, versus 1/2 for the triangle.", body),
            ("Exact certificates cover all 175 batches of sizes 1–3 and all 120 three-pair widths. Three is the smallest improving budget for these responses. This retrospective benchmark is not an adaptive query policy.", small)]),
        ("Budget and dependence sensitivity", [
            ("Four pairs: 7 of 210 batches improve. Each adds one pair to the top triangle. The best guarantee remains 163/200.", body),
            ("For p=(11/20,13/20,7/10,4/5,9/10), all 120 three-pair product-response batches give 9/10. They tie for reweighting, so no strict conflict with width minimization occurs.", small),
            ("Original p, top triangle only: q<sub>ij</sub>(lambda)=(1-lambda)p<sub>i</sub>p<sub>j</sub>+lambda min(p<sub>i</sub>,p<sub>j</sub>).<br/>V(lambda)=max{4/5,(163-93 lambda)/200}, for 0 &lt;= lambda &lt;= 1.", formula),
            ("Strict gain ends at lambda=1/31. A majority polynomial gives the lower bound. Common laws at 0, 1/31, and 1 cap all 81 rules. Linear interpolation proves the upper bound throughout both intervals.", small)]),
        ("What the evidence supports", [
            ("Independence and arbitrary dependence give different guarantees. More accurate models need not improve fixed majority's worst case.", body),
            ("Pair information can narrow an interval without identifying majority accuracy.", body),
            ("Weights can help for informative compatible moments. Worst-case query guarantees and conditional improvements are different quantities.", body),
            ("Inputs are synthetic moment scenarios. Small-K enumeration does not establish scalability or finite-sample coverage.", small)]),
        ("Reproduce the claims", [
            ("python submission/reproduce.py --mode smoke", formula),
            ("Smoke mode recomputes course checks and the exact triangle and star optimizations. Full mode regenerates every module in separate processes.", body),
            ("The ZIP contains the notebook, pinned requirements, source, frozen results, and reproduction instructions. Experiments need Python 3.12, not LaTeX.", body),
            ("Selected sources: Hailperin (1965); Ramachandra and Natarajan (2021); Germain et al. (2015); Masegosa et al. (2020). Full references appear in the report.", small)]),
    ]
    slides.insert(3, ("Part I: the effect of dependence", [
        ("task_b2/part2/results/worst_case_comparison.png", None),
        ("For p &gt; 1/2, independent majority improves with odd K. Its sharp marginal-only guarantee can decrease.", small)]))
    slides.insert(5, ("Part II: accuracy remains partially identified", [
        ("task_b2/part3/results/correlation_accuracy_bounds.png", None),
        ("Compatible pair moments narrow the interval. Pairwise independence still leaves a range of majority accuracies.", small)]))
    story = []
    for index, (name, contents) in enumerate(slides):
        if index:
            story.append(PageBreak())
        story.append(Paragraph(name, title if index == 0 else heading))
        if index == 0:
            story.append(Spacer(1, 1.2 * cm))
        for text, style in contents:
            if style is None:
                image_path = ROOT / text
                image_width, image_height = ImageReader(str(image_path)).getSize()
                scale = min(24 * cm / image_width, 11.5 * cm / image_height)
                story.append(Image(str(image_path), width=image_width * scale, height=image_height * scale))
                story.append(Spacer(1, 0.25 * cm))
            else:
                story.append(Paragraph(text, style))
    destination = DIST / f"presentation_{STEM}.pdf"
    DIST.mkdir(parents=True, exist_ok=True)
    width, height = landscape(A4)

    def footer(canvas, document):
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor("#576672"))
        canvas.drawString(2 * cm, 0.8 * cm, "Group 09 / Task B Project 2")
        canvas.drawRightString(width - 2 * cm, 0.8 * cm, str(document.page))

    SimpleDocTemplate(str(destination), pagesize=(width, height), leftMargin=2 * cm,
                      rightMargin=2 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                      title="Ensemble Voting Beyond Independence", author="Group 09").build(
                          story, onFirstPage=footer, onLaterPages=footer)
    from pypdf import PdfReader
    count = len(PdfReader(destination).pages)
    if count != len(slides):
        raise RuntimeError(f"Slide overflow: expected {len(slides)} pages, generated {count}")
    print(f"Slides: {count} pages")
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
        required = {"submission/reproduce.py", "submission/report.tex", "task_b2/part5/search_example.json",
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
    slides = build_presentation()
    notebook = build_notebook(execute=not args.skip_notebook_execution)
    requirements = build_requirements()
    readme = DIST / "README_SUBMISSION.txt"
    shutil.copy2(SUBMISSION / "README_SUBMISSION.txt", readme)
    build_zip([report, slides, notebook, requirements, readme])


if __name__ == "__main__":
    main()
