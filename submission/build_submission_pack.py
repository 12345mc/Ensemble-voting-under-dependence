"""Build Canvas submission pack for GroupID=09, Task B Project 2.

Produces under submission/dist/:
  report_09_taskB-project2.pdf
  presentation_09_taskB-project2.pdf
  project_09_taskB-project2.ipynb
  requirements_09_taskB-project2.txt
  09_taskB-project2.zip
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Table,
    TableStyle,
    ListFlowable,
    ListItem,
    KeepTogether,
    Image,
)

ROOT = Path(__file__).resolve().parents[1]
DIST = Path(__file__).resolve().parent / "dist"
DIST.mkdir(parents=True, exist_ok=True)

pdfmetrics.registerFont(TTFont("Times", "C:/Windows/Fonts/times.ttf"))
pdfmetrics.registerFont(TTFont("TimesB", "C:/Windows/Fonts/timesbd.ttf"))
pdfmetrics.registerFont(TTFont("TimesI", "C:/Windows/Fonts/timesi.ttf"))
pdfmetrics.registerFont(TTFont("Hei", "C:/Windows/Fonts/simhei.ttf"))
pdfmetrics.registerFont(TTFont("Song", "C:/Windows/Fonts/simsun.ttc", subfontIndex=0))

INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#444444")
RULE = colors.HexColor("#222222")


def styles_report():
    return {
        "title": ParagraphStyle(
            "title", fontName="TimesB", fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=6, textColor=INK
        ),
        "authors": ParagraphStyle(
            "authors", fontName="Times", fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=10, textColor=MUTED
        ),
        "h1": ParagraphStyle(
            "h1", fontName="TimesB", fontSize=11, leading=14, spaceBefore=10, spaceAfter=4, textColor=INK
        ),
        "h2": ParagraphStyle(
            "h2", fontName="TimesB", fontSize=10, leading=13, spaceBefore=7, spaceAfter=3, textColor=INK
        ),
        "body": ParagraphStyle(
            "body", fontName="Times", fontSize=10, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=6, textColor=INK
        ),
        "abstract": ParagraphStyle(
            "abstract", fontName="Times", fontSize=9.5, leading=12.2, alignment=TA_JUSTIFY, spaceAfter=7, textColor=INK
        ),
        "small": ParagraphStyle(
            "small", fontName="Times", fontSize=8.8, leading=11.2, alignment=TA_JUSTIFY, spaceAfter=4, textColor=INK
        ),
        "caption": ParagraphStyle(
            "caption", fontName="TimesI", fontSize=8.5, leading=10.5, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="Times", fontSize=9.5, leading=12, textColor=INK
        ),
        "cn": ParagraphStyle(
            "cn", fontName="Song", fontSize=9, leading=12, alignment=TA_JUSTIFY, spaceAfter=4, textColor=INK
        ),
    }


def load_csv(path: Path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, hAlign="CENTER")
    t.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "TimesB"),
                ("FONTNAME", (0, 1), (-1, -1), "Times"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEADING", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#888888")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return t


def fig(rel: str, width=16.5 * cm):
    path = ROOT / rel
    if not path.exists():
        return Paragraph(f"[missing figure: {rel}]", styles_report()["small"])
    try:
        from PIL import Image as PILImage

        w_px, h_px = PILImage.open(path).size
        height = width * (h_px / float(w_px))
    except Exception:
        height = width * 0.42
    return Image(str(path), width=width, height=height)


def build_report():
    s = styles_report()
    story = []
    story.append(Paragraph("Ensemble Voting Beyond Independence", s["title"]))
    story.append(
        Paragraph(
            "DSAA2011 Fall 2026 · Task B Project 2 · Group 09<br/>"
            "Robust majority / weighted voting under dependence uncertainty",
            s["authors"],
        )
    )
    story.append(Paragraph("<b>Abstract</b>", s["h1"]))
    story.append(
        Paragraph(
            "We study voting ensembles when each classifier has a known accuracy but the joint "
            "dependence among their correctness indicators is uncertain. Under independence, "
            "majority accuracy increases with the number of equally strong models. Without "
            "independence, and with only marginal accuracies known, the sharp worst-case "
            "majority accuracy is governed by a moment problem on binary joints: in the "
            "equal-accuracy case the bound is attained by low-support couplings and typically "
            "worsens as more models are added; for unequal margins the same value is computed "
            "by a linear program. Pairwise correlations further constrain but do not determine "
            "majority accuracy for K=3. As an extension, we optimize non-negative voting "
            "weights against an adversary over joints with fixed moments. With margins alone, "
            "the maximin value equals the best singleton accuracy. With additional pair "
            "moments, certified constructions can strictly beat both the singleton and the "
            "best odd equal-weight subset—for example a K=5 star-weight rule achieving 37/38 "
            "versus 18/19. A new Part 6 studies the interaction of pair-moment queries with "
            "post-query weight redesign: single pairs do not lift maximin above the singleton, "
            "yet among three-pair batches the query that best shrinks majority width is not the "
            "unique batch that raises redesignable maximin (certified top-triangle gain 163/200 "
            "versus singleton 4/5).",
            s["abstract"],
        )
    )

    story.append(Paragraph("1. Problem setup", s["h1"]))
    story.append(
        Paragraph(
            "Let K be odd. For a random binary classification example (X,Y) and fixed "
            "classifiers f1,...,fK, define Zi=1{fi(X)=Y} with marginal accuracy "
            "P(Zi=1)=pi ∈ (0,1). The unweighted majority vote is correct when at least "
            "(K+1)/2 of the Zi equal one:",
            s["body"],
        )
    )
    story.append(Paragraph("A = P(Z1 + ··· + ZK ≥ (K+1)/2).", s["body"]))
    story.append(
        Paragraph(
            "The course asks how A changes (i) under independence, (ii) under arbitrary "
            "dependence consistent with the margins, and (iii) when pairwise correlations are "
            "also known. We additionally study weighted rules w·Z ≥ 1/2 when the dependence "
            "is chosen adversarially. Write A-(p)=inf A over joints on {0,1}^K with the "
            "prescribed margins. Pairwise correlations ρij=Corr(Zi,Zj) induce pair moments "
            "qij=P(Zi=Zj=1).",
            s["body"],
        )
    )

    story.append(Paragraph("2. Independent ensembles", s["h1"]))
    story.append(
        Paragraph(
            "If the Zi are independent Bern(pi), A is a Poisson-binomial tail. When pi=p for "
            "all i, A is a binomial CDF complement and is strictly increasing in odd K for "
            "every p∈(1/2,1). Our Part 1 module verifies exact recurrences and binary "
            "enumeration against closed forms on thousands of instances (verification status: "
            "passed; max absolute error &lt; 2×10^-16). Under independence, ensembles of "
            "individually weak but better-than-chance models improve with size (Figure 1).",
            s["body"],
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part1/results/independent_baseline.png"),
                Paragraph("Figure 1. Independent majority accuracy versus ensemble size.", s["caption"]),
            ]
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("3. Worst-case dependence with known margins", s["h1"]))
    story.append(Paragraph("3.1 Equal accuracies", s["h2"]))
    story.append(
        Paragraph(
            "Remove independence completely and retain only pi=p. The sharp lower bound "
            "A-(p,...,p) admits a constructive characterization: an adversary concentrates as "
            "much mass as Frechet margins allow on configurations with fewer than (K+1)/2 "
            "successes. The bound is attained. Comparing with independence for p=0.6 "
            "(Table 1, Figure 2) shows a qualitative reversal: independent A increases with K "
            "while the sharp worst-case A- decreases toward a positive limit near 0.2. "
            "Therefore adding more individually good models does not necessarily improve the "
            "worst-case ensemble.",
            s["body"],
        )
    )
    eq = load_csv(ROOT / "task_b2/part2/results/equal_accuracy_comparison.csv")
    rows = [["K", "Independent A", "Sharp worst A-"]]
    for r in eq:
        if r["p"] == "0.6" and int(r["K"]) in (1, 3, 5, 9, 15, 31, 51):
            rows.append(
                [
                    r["K"],
                    f"{float(r['independent_accuracy']):.4f}",
                    f"{float(r['sharp_worst_accuracy']):.4f}",
                ]
            )
    story.append(
        KeepTogether(
            [
                make_table(rows, [2.5 * cm, 5 * cm, 5 * cm]),
                Paragraph("Table 1. Equal-accuracy comparison at p=0.6.", s["caption"]),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part2/results/worst_case_comparison.png"),
                Paragraph(
                    "Figure 2. Independent accuracy versus sharp worst-case bound (equal margins).",
                    s["caption"],
                ),
            ]
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("3.2 Unequal accuracies", s["h2"]))
    story.append(
        Paragraph(
            "When the pi differ, A-(p) is the optimum of a linear program over the 2^K atoms "
            "with fixed marginals. The program is bounded and feasible; exporting primal "
            "supports yields attaining joints. Intuitively, the adversary still tries to place "
            "mass just below the majority threshold while respecting each model’s success "
            "rate. For many heterogeneous vectors the optimum coincides with max_i pi under "
            "structural restrictions that reappear in the weighted-voting extension (Figure 3).",
            s["body"],
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part2/results/unequal_accuracy_comparison.png", 14.8 * cm),
                Paragraph(
                    "Figure 3. Unequal-accuracy worst-case comparisons and attaining constructions.",
                    s["caption"],
                ),
            ]
        )
    )
    story.append(PageBreak())

    story.append(Paragraph("4. Pairwise correlations and residual ambiguity", s["h1"]))
    story.append(
        Paragraph(
            "A natural diversity measure is ρij=Corr(Zi,Zj). For the symmetric case K=3, "
            "pi=p, ρij=ρ, the pair success probability q is an affine function of ρ inside a "
            "Frechet interval. Optimizing A over joints consistent with (p,ρ) yields a "
            "nontrivial interval [Amin,Amax] except at knife-edge dependence (e.g. ρ=1). "
            "Table 2 and Figures 4–5 illustrate: correlations shrink uncertainty relative to "
            "the margin-only problem but do not identify majority accuracy. Specifying all "
            "one- and two-body moments still leaves freedom in higher-order interactions that "
            "majority (a degree-K event) can feel.",
            s["body"],
        )
    )
    ex = load_csv(ROOT / "task_b2/part3/results/example_bounds.csv")
    rows = [["Case", "p", "ρ", "Amin", "Amax"]]
    for r in ex:
        if r["feasible"] != "True":
            continue
        rows.append(
            [
                r["case"],
                r["p"],
                f"{float(r['rho']):.3f}",
                f"{float(r['A_min']):.3f}",
                f"{float(r['A_max']):.3f}",
            ]
        )
    story.append(
        KeepTogether(
            [
                make_table(rows, [4.5 * cm, 1.6 * cm, 1.8 * cm, 2 * cm, 2 * cm]),
                Paragraph("Table 2. Feasible majority intervals for K=3 given (p,ρ).", s["caption"]),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part3/results/correlation_accuracy_bounds.png", 13.6 * cm),
                Paragraph("Figure 4. Accuracy bounds as functions of correlation.", s["caption"]),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part3/results/correlation_feasibility.png", 12.8 * cm),
                Paragraph("Figure 5. Feasible (p,ρ) region for exchangeable triples.", s["caption"]),
            ]
        )
    )

    story.append(Paragraph("5. General moment LPs and information nesting", s["h1"]))
    story.append(
        Paragraph(
            "For general odd K we bound A by linear programs on the probability simplex of "
            "{0,1}^K with prescribed moments. When all margins (and pairs) are equal, "
            "exchangeability reduces variables to the law of the success count, enabling "
            "larger-K computation. Nested experiments that gradually reveal pair moments "
            "produce monotone shrinking intervals; a sparse backbone of pairs often captures "
            "most of the reduction (Figures 6–7). Full-state and symmetry-reduced LPs agree "
            "on shared instances.",
            s["body"],
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part4/results/larger_K_information_bounds.png", 13.6 * cm),
                Paragraph(
                    "Figure 6. Information bounds for larger K under symmetry reductions.",
                    s["caption"],
                ),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part4/results/unequal_information_bounds.png", 13.6 * cm),
                Paragraph(
                    "Figure 7. Unequal-margin information nesting with selected pair moments.",
                    s["caption"],
                ),
            ]
        )
    )
    story.append(PageBreak())

    story.append(Paragraph("6. Robust weighted voting under uncertainty", s["h1"]))
    story.append(
        Paragraph(
            "Replace majority by a non-negative weight vector w (normalized to sum one) and "
            "declare success when w·Z ≥ 1/2, counting ties as failures. For K∈{3,5} the set of "
            "distinct threshold rules is finite after eliminating dominated tie-patterns "
            "(K=3: 4 rules; K=5: 81 rules / 7 permutation classes). For each rule we solve the "
            "inner adversarial LP and store rational primal/dual certificates.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Margins only.</b> The maximin guaranteed accuracy equals max_i pi. A common-U "
            "construction shows every weighted rule is no safer than trusting the best single "
            "model; the bound is attained. Consequently, without dependence information beyond "
            "margins, sophisticated weighting cannot create a free lunch.",
            s["body"],
        )
    )
    star = json.loads((ROOT / "task_b2/part5/results/star_saddle_certificate.json").read_text(encoding="utf-8"))
    story.append(
        Paragraph(
            f"<b>With pair moments.</b> Optimal weights can beat both the singleton and the "
            f"best odd equal-weight subset. A certified K=5 star example with weights "
            f"({', '.join(star['weights'])}) attains {star['value']}, while the best singleton "
            f"and best odd equal-weight subset only guarantee 18/19. The exported joint and "
            f"dual polynomial form a verified saddle (primal=dual).",
            s["body"],
        )
    )
    dc = load_csv(ROOT / "task_b2/part5/results/design_comparison.csv")
    rows = [["Scenario", "Best single", "Uniform", "Best odd subset", "Optimal", "Rule"]]
    for name in (
        "equal70_K3_marginals",
        "equal70_K3_pairs_lambda0",
        "equal70_K5_marginals",
        "equal70_K5_pairs_lambda0",
        "constructed_star_example",
    ):
        r = next(x for x in dc if x["scenario"] == name)
        rows.append(
            [
                name.replace("_", " "),
                f"{float(r['best_single']):.3f}",
                f"{float(r['uniform_lower']):.3f}",
                f"{float(r['best_odd_subset_lower']):.3f}",
                r["optimal_lower_exact"],
                r["rule_type"],
            ]
        )
    story.append(
        KeepTogether(
            [
                make_table(rows, [4.2 * cm, 1.8 * cm, 1.7 * cm, 2.3 * cm, 1.7 * cm, 2 * cm]),
                Paragraph("Table 3. Robust design comparison (selected scenarios).", s["caption"]),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part5/results/robust_design_comparison.png", 13.6 * cm),
                Paragraph(
                    "Figure 8. Robust weighted voting versus baselines across design scenarios.",
                    s["caption"],
                ),
            ]
        )
    )

    story.append(Paragraph("7. New extension: queries vs redesignable weights", s["h1"]))
    story.append(
        Paragraph(
            "Part 5 fixes the information set then optimizes weights; the companion VWQ module "
            "fixes majority and chooses pair queries. Part 6 studies their interaction on "
            "p=(3/5,13/20,7/10,3/4,4/5). After any single pair—whether the oracle answers "
            "adversarially on the Frechet interval or returns the product moment—the weighted "
            "maximin remains the singleton value 4/5. On the related K=3 vector (3/5,7/10,4/5), "
            "VWQ residual widths still separate the three pairs (0.2, 0.3, 0.4). Thus shrinking "
            "majority interval width is not the same objective as lifting redesignable maximin.",
            s["body"],
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part6_joint_design/results/single_pair_objectives.png", 15.5 * cm),
                Paragraph(
                    "Figure 9. Single-pair queries: VWQ widths vs product-response weighted maximin.",
                    s["caption"],
                ),
            ]
        )
    )
    story.append(
        Paragraph(
            "Among all 120 three-pair batches under product moments, exactly one batch strictly "
            "beats the singleton: the top triangle {(2,3),(2,4),(3,4)} with certified guarantee "
            "163/200 and weights (0,0,1/3,1/3,1/3). The VWQ-best batch is instead a star on the "
            "weakest model, {(0,1),(0,2),(0,3)}, which does not raise weighted maximin. This is "
            "a concrete ranking reversal between width minimization and redesignable maximin "
            "(Figure 10). Re-solving the Part 5 star saddle still recovers 37/38.",
            s["body"],
        )
    )
    story.append(
        KeepTogether(
            [
                fig("task_b2/part6_joint_design/results/batch3_objective_scatter.png", 14.5 * cm),
                Paragraph(
                    "Figure 10. Three-pair batches: VWQ width versus product-moment weighted maximin.",
                    s["caption"],
                ),
            ]
        )
    )

    story.append(Paragraph("8. Methodological remarks", s["h1"]))
    story.append(
        Paragraph(
            "Sharp bounds are accompanied by couplings or primal LP supports; dual multipliers "
            "certify optimality in the stated information model. Key Part 5/6 examples use "
            "rational reconstruction. Limitations: exact LPs scale as 2^K; exhaustive weight "
            "search covers K∈{3,5}; Part 6 product-moment batches are a structured oracle model, "
            "not finite-sample estimates.",
            s["body"],
        )
    )

    story.append(Paragraph("9. Main insight", s["h1"]))
    story.append(
        Paragraph(
            "Independence is optimistic; margin-only adversaries return you to the best model; "
            "pairwise moments shrink majority intervals without eliminating ambiguity; redesignable "
            "weights help only with enough dependence information. Part 6 sharpens this: the "
            "pair batch that most reduces majority width need not be the batch that unlocks a "
            "weighted free lunch—query design must state which objective it serves.",
            s["body"],
        )
    )

    story.append(Paragraph("10. Reproducibility", s["h1"]))
    story.append(
        Paragraph(
            "Modules task_b2/part1–part5 and part6_joint_design contain code and frozen results/. "
            "Part 5 validation re-solves LPs to machine precision; Part 6 writes verification.json "
            "with the 163/200 triangle certificate and star regression. Reproduce via the "
            "companion requirements file and project notebook.",
            s["body"],
        )
    )

    story.append(Paragraph("11. Contribution and AI-use statements", s["h1"]))
    story.append(
        Paragraph(
            "<b>Contributions (Group 09).</b> Team members jointly developed the Part I–II "
            "analysis, implemented the moment-LP pipeline (Parts 3–4), designed robust weighting "
            "with certificates (Part 5), added the Part 6 query–reweight interaction experiments, "
            "validated results, and prepared the submission pack. All members reviewed the final "
            "documents.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>AI use.</b> Cursor / large language model assistants were used for coding "
            "support, refactoring, PDF packaging, and drafting exposition. Mathematical claims "
            "and tables were checked against executed experiment outputs. The team is "
            "responsible for the submitted content.",
            s["body"],
        )
    )

    story.append(Paragraph("References (selected)", s["h1"]))
    refs = [
        "Ramachandra, V. and Natarajan, K. (2021). Tight Probability Bounds with Pairwise Independence. arXiv:2006.00516.",
        "Hailperin, T. (1965). Best Possible Inequalities for the Probability of a Logical Function of Events. Amer. Math. Monthly.",
        "Germain, P. et al. (2015). Risk Bounds for the Majority Vote. JMLR.",
        "Masegosa, A. et al. (2020). Second Order PAC-Bayesian Bounds for the Weighted Majority Vote. NeurIPS.",
        "Delage, E. and Ye, Y. (2010). Distributionally Robust Optimization Under Moment Uncertainty. Operations Research.",
        "Freixas, J., Freixas, X., and Kurz, S. (2017). Characterization of threshold functions. arXiv:1603.00329.",
        "Di Cecco, D. (2011). A geometric approach to optimization problems concerning exchangeable binary variables. SPL.",
    ]
    for r in refs:
        story.append(Paragraph(r, s["small"]))

    out = DIST / "report_09_taskB-project2.pdf"
    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="report_09_taskB-project2",
        author="Group 09",
    )
    doc.build(story)
    from pypdf import PdfReader

    n = len(PdfReader(str(out)).pages)
    print(f"Report pages: {n} -> {out}")
    if not (6 <= n <= 8):
        print("WARNING: report not in 6-8 pages; adjust spacing if needed.")
    return out, n


def build_presentation():
    s_title = ParagraphStyle("st", fontName="TimesB", fontSize=22, leading=26, alignment=TA_CENTER, textColor=INK)
    s_sub = ParagraphStyle("ss", fontName="Times", fontSize=12, leading=16, alignment=TA_CENTER, textColor=MUTED, spaceBefore=8)
    s_h = ParagraphStyle("sh", fontName="TimesB", fontSize=16, leading=20, textColor=INK, spaceAfter=8)
    s_b = ParagraphStyle("sb", fontName="Times", fontSize=12, leading=16, textColor=INK, spaceAfter=4)
    pagesize = landscape(A4)
    out = DIST / "presentation_09_taskB-project2.pdf"

    def slide(story_items):
        return story_items + [PageBreak()]

    story = []
    # 1 title
    story += slide(
        [
            Spacer(1, 4 * cm),
            Paragraph("Ensemble Voting Beyond Independence", s_title),
            Paragraph("DSAA2011 · Task B Project 2 · Group 09", s_sub),
            Paragraph("Majority and robust weighted voting under dependence uncertainty", s_sub),
        ]
    )
    # 2 question
    story += slide(
        [
            Paragraph("Research question", s_h),
            Paragraph("If we combine many accurate classifiers, how much can dependence between their errors help or hurt majority vote?", s_b),
            Spacer(1, 0.4 * cm),
            Paragraph("Setup: Zi = 1{fi correct}, P(Zi=1)=pi, A = P(sum Zi ≥ (K+1)/2).", s_b),
            Paragraph("Information ladder: independence → margins only → pairwise correlations → weighted rules.", s_b),
        ]
    )
    # 3 part I
    story += slide(
        [
            Paragraph("Part I — Independence vs worst-case margins", s_h),
            Paragraph("• Independence: for equal p>1/2, majority accuracy rises with odd K.", s_b),
            Paragraph("• Margins only: sharp A- can fall as K grows (e.g. p=0.6).", s_b),
            Paragraph("• Insight: more good models need not improve adversarial ensemble guarantees.", s_b),
            Paragraph("• Unequal pi handled by moment LP over 2^K joints with attaining supports.", s_b),
        ]
    )
    # 4 part II
    story += slide(
        [
            Paragraph("Part II — Are correlations enough?", s_h),
            Paragraph("K=3, common (p,ρ): feasible pair moments yield an interval [Amin, Amax].", s_b),
            Paragraph("Example: p=0.7, ρ=0 → A ∈ [0.73, 0.91]; ρ=1 collapses to A=0.7.", s_b),
            Paragraph("Pairwise diversity helps but does not pin down majority accuracy in general.", s_b),
        ]
    )
    # 5 LP
    story += slide(
        [
            Paragraph("Computation — Moment LPs & symmetry", s_h),
            Paragraph("Optimize majority probability subject to one-/two-body moments.", s_b),
            Paragraph("Exchangeable reductions enable larger-K experiments.", s_b),
            Paragraph("Adding pairs shrinks intervals monotonically; sparse backbones often suffice.", s_b),
        ]
    )
    # 6 extension
    story += slide(
        [
            Paragraph("Extension — Robust weighted voting", s_h),
            Paragraph("Maximin over non-negative weights / threshold rules for K=3 and K=5.", s_b),
            Paragraph("Margins only ⇒ optimal guarantee = best singleton accuracy.", s_b),
            Paragraph("With pair info, weights can beat singleton & odd equal-weight subsets.", s_b),
            Paragraph("Certified star example: weights (1,1,3,1,1)/7 achieve 37/38 vs 18/19.", s_b),
        ]
    )
    # 7 part6
    story += slide(
        [
            Paragraph("Part 6 — Queries vs redesignable weights", s_h),
            Paragraph("Single pair query: weighted maximin stays at best singleton (adv. & product).", s_b),
            Paragraph("But VWQ widths still separate pairs (K=3: 0.2 / 0.3 / 0.4).", s_b),
            Paragraph("Among 120 three-pair batches: only top triangle lifts maximin (163/200 > 4/5).", s_b),
            Paragraph("VWQ-best batch ≠ reweight-best batch → ranking reversal.", s_b),
        ]
    )
    # 8 takeaway
    story += slide(
        [
            Paragraph("Takeaways", s_h),
            Paragraph("1. Independence is optimistic; adversarial dependence returns you to the best model.", s_b),
            Paragraph("2. Correlations shrink intervals but leave residual ambiguity.", s_b),
            Paragraph("3. Robust weighting needs information beyond margins.", s_b),
            Paragraph("4. Query design must state its objective: width ≠ maximin lift.", s_b),
        ]
    )
    # 8 end
    story += [
        Spacer(1, 4 * cm),
        Paragraph("Thank you", s_title),
        Paragraph("Code & certificates: task_b2/ · Group 09", s_sub),
    ]

    doc = SimpleDocTemplate(
        str(out),
        pagesize=pagesize,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.5 * cm,
        title="presentation_09_taskB-project2",
    )
    doc.build(story)
    print(f"Presentation -> {out}")
    return out


def build_notebook():
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# DSAA2011 Task B Project 2 · Group 09\n",
                    "\n",
                    "Ensemble voting under dependence uncertainty.\n",
                    "\n",
                    "This notebook is the course submission entrypoint. It summarizes Parts 1–5 and\n",
                    "re-runs the key verification hooks from the repository modules under `task_b2/`.\n",
                    "\n",
                    "**Run from the repository root** (folder containing `task_b2/`).\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import json, sys\n",
                    "ROOT = Path.cwd()\n",
                    "if not (ROOT / 'task_b2').exists():\n",
                    "    # allow opening notebook from submission/dist\n",
                    "    cand = ROOT.parent.parent if (ROOT.parent.parent / 'task_b2').exists() else ROOT\n",
                    "    ROOT = cand\n",
                    "print('ROOT =', ROOT)\n",
                    "sys.path[:0] = [str(ROOT / 'task_b2' / p) for p in ('part1','part2','part3','part4','part5')]\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 1. Load saved verification summaries\n"],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "parts = ['part1','part2','part3','part4','part5']\n",
                    "for p in parts:\n",
                    "    vp = ROOT / 'task_b2' / p / 'results' / 'verification.json'\n",
                    "    data = json.loads(vp.read_text(encoding='utf-8'))\n",
                    "    print(p, '->', data.get('status', data) if isinstance(data, dict) else data)\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Part I highlight — equal-accuracy independent vs sharp worst case\n"
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "eq = pd.read_csv(ROOT/'task_b2'/'part2'/'results'/'equal_accuracy_comparison.csv')\n",
                    "print(eq[eq.p==0.6][['K','independent_accuracy','sharp_worst_accuracy']].head(10))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 3. Part II highlight — K=3 correlation intervals\n"],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "ex = pd.read_csv(ROOT/'task_b2'/'part3'/'results'/'example_bounds.csv')\n",
                    "print(ex[ex.feasible==True][['case','p','rho','A_min','A_max']])\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Part 5 — robust weighted voting design table & star certificate\n"
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "dc = pd.read_csv(ROOT/'task_b2'/'part5'/'results'/'design_comparison.csv')\n",
                    "cols = ['scenario','best_single','uniform_lower','best_odd_subset_lower','optimal_lower_exact','rule_type']\n",
                    "print(dc[cols].to_string(index=False))\n",
                    "star = json.loads((ROOT/'task_b2'/'part5'/'results'/'star_saddle_certificate.json').read_text(encoding='utf-8'))\n",
                    "print('Star certificate value', star['value'], 'weights', star['weights'])\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Part 6 — joint query / reweight interaction\n",
                    "\n",
                    "Single-pair insufficiency, 3-pair ranking reversal, and certified top-triangle gain `163/200`.\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "import json\n",
                    "p6 = ROOT/'task_b2'/'part6_joint_design'/'results'\n",
                    "print(json.loads((p6/'verification.json').read_text(encoding='utf-8'))['status'])\n",
                    "print('batch3', json.loads((p6/'batch3_summary.json').read_text(encoding='utf-8')))\n",
                    "print('triangle', json.loads((p6/'top_triangle_certificate.json').read_text(encoding='utf-8')))\n",
                    "print('star', json.loads((p6/'star_rerun.json').read_text(encoding='utf-8')))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Optional full re-run (slower)\n",
                    "\n",
                    "Uncomment to regenerate Part 5 / Part 6 experiments from scratch.\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "# import runpy\n",
                    "# runpy.run_path(str(ROOT/'task_b2'/'part5'/'run_experiments.py'), run_name='__main__')\n",
                    "# runpy.run_path(str(ROOT/'task_b2'/'part6_joint_design'/'run_experiments.py'), run_name='__main__')\n",
                    "print('Skipped by default. Saved results already verified.')\n",
                ],
            },
        ],
    }
    out = DIST / "project_09_taskB-project2.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Notebook -> {out}")
    return out


def build_requirements():
    req = """# DSAA2011 Group 09 · Task B Project 2
python>=3.10
numpy>=1.24
pandas>=2.0
scipy>=1.10
matplotlib>=3.7
pulp>=2.7
reportlab>=4.0
pypdf>=4.0
jupyter>=1.0
ipykernel>=6.0
"""
    # Prefer merging part5 requirements if present
    p5 = ROOT / "task_b2" / "part5" / "requirements.txt"
    if p5.exists():
        req = p5.read_text(encoding="utf-8") + "\nreportlab>=4.0\npypdf>=4.0\n"
    out = DIST / "requirements_09_taskB-project2.txt"
    out.write_text(req, encoding="utf-8")
    print(f"Requirements -> {out}")
    return out


def build_zip(paths):
    zpath = DIST / "09_taskB-project2.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            zf.write(p, arcname=p.name)
    print(f"ZIP -> {zpath}")
    return zpath


def main():
    report, n = build_report()
    # If report outside 6-8, try slight density tweak by rebuilding with smaller fonts is complex;
    # for now assert and warn.
    slides = build_presentation()
    nb = build_notebook()
    req = build_requirements()
    # Also copy a short README into dist for humans
    (DIST / "README_SUBMISSION.txt").write_text(
        "Group 09 · DSAA2011 Task B Project 2 submission pack\n"
        f"Report pages: {n}\n"
        "Files named per course announcement.\n",
        encoding="utf-8",
    )
    build_zip([report, slides, nb, req])


if __name__ == "__main__":
    main()
