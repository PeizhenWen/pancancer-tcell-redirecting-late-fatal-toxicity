#!/usr/bin/env python3
"""
Article 18 (v3.0 high-standard CII Upgrade) — Publication-Grade Vector Figures (Figure 1-4 + S1-S3).

Strict monotonic panel alignment with Results §3.1-§3.5:
  - Figure 1 (a-c): Pan-cancer fatal-infection landscape, reaction-level audit, 7-domain matrix (§3.1)
  - Figure 2 (a-c): Active-comparator forest incl. unpooled BCMA CAR-T (a), corrected Bayesian
                    empirical-null (b), solid-tumor CRS vs fatal infection (c) (§3.2)
  - Figure 3 (a-c): Myeloma reporting channels by product (a), HCP-stratum fatal infection (b),
                    full-width audited reaction-coded sensitivity multiverse (c) (§3.3)
  - Figure 4 (a-d): MM report-level ECDF (a), MM reaction-coded ECDF (b), exploratory Weibull
                    shape beta (c), onset convergence & missing-date tipping bounds (d) (§3.4)
  - Figure S1 (a-b): Geographic (US vs non-US) and calendar-era MH OR stratification (§3.3)
  - Figure S2 (a-d): Onset-window fatal composition under infection-first vs acute-first priority (§3.4)
  - Figure S3 (a-c): External benchmarks — verified FDA USPI CRS (a), USPI infection (b),
                     and audited ClinicalTrials.gov single experimental arms (c) (§3.5)

Typography & visual standards:
  - 100% embedded TrueType Times New Roman (pdf.fonttype=42, Type 3 = 0)
  - axes.unicode_minus = True (true minus −, multiplication ×)
  - Zero background gridlines (axes.grid = False), 100% US English, 170 mm full width
  - Single-step Decimal ROUND_HALF_UP values from v3_recompute_results.json
"""
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARTICLE = Path(__file__).resolve().parents[2]
RES = ARTICLE / "_WORK" / "03_results"
FIG_DIR = ARTICLE / "_WORK" / "04_figures" / "v3_cii"
PREV_DIR = FIG_DIR / "previews_300dpi"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": True,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 7.2,
    "axes.labelsize": 7.4,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

W_IN = 170.0 / 25.4
NAVY = "#005F99"
BLUE = "#2B7BBA"
VERM = "#C84B1C"
TEAL = "#008B6B"
GOLD = "#C98A00"
PURPLE = "#7A3E9D"
SLATE = "#5C6670"
LIGHT_SLATE = "#A7B0B7"
CORAL = "#E88D67"
DARK_GOLD = "#8A5E00"


def dr(v, n=2):
    q = Decimal("1") if n == 0 else Decimal("1." + "0" * n)
    return str(Decimal(repr(float(v))).quantize(q, rounding=ROUND_HALF_UP))


def fmt_p(p):
    if p is None:
        return "NA"
    if p < 0.001:
        return "P < 0.001"
    if p < 0.05:
        return f"P = {dr(p, 3)}"
    return f"P = {dr(p, 2)}"


def despine(ax, left=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)
    ax.tick_params(length=2.8, width=0.6, color="black", pad=2.2)


def panel_letter(ax, letter, x=-0.08, y=1.05):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=9.8, fontweight="bold",
        ha="left", va="bottom", clip_on=False, color="black",
    )


def save_both(fig, stem):
    pdf = FIG_DIR / f"{stem}.pdf"
    png = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf.name} ({pdf.stat().st_size:,} B) & {png.name} ({png.stat().st_size:,} B)")


SHORT_NAMES = {
    "teclistamab": "Teclistamab",
    "elranatamab": "Elranatamab",
    "linvoseltamab": "Linvoseltamab",
    "talquetamab": "Talquetamab",
    "epcoritamab": "Epcoritamab",
    "glofitamab": "Glofitamab",
    "mosunetuzumab": "Mosunetuzumab",
    "blinatumomab": "Blinatumomab",
    "tarlatamab": "Tarlatamab",
    "tebentafusp": "Tebentafusp",
    "axicabtagene ciloleucel": "Axi-cel",
    "tisagenlecleucel": "Tisa-cel",
    "lisocabtagene maraleucel": "Liso-cel",
    "brexucabtagene autoleucel": "Brexu-cel",
    "idecabtagene vicleucel": "Ide-cel",
    "ciltacabtagene autoleucel": "Cilta-cel",
    "amivantamab": "Amivantamab",
}


# ---------------------------------------------------------------------------
# FIGURE 1: Pan-Cancer Fatal-Infection Landscape & Reaction-Level Audit (§3.1)
# ---------------------------------------------------------------------------
def make_figure_1(v3):
    t1 = v3["table1_rows"][:11]
    short_y = [
        "MM: BCMA×CD3 TCE",
        "MM: GPRC5D×CD3 TCE",
        "MM: BCMA CAR-T (cilta-cel)",
        "MM: BCMA CAR-T (ide-cel)",
        "B-NHL: CD20×CD3 TCE",
        "B-NHL: CD19 CAR-T (axi/liso)",
        "B-NHL/ALL: CAR-T (tisa/brexu)",
        "B-ALL: CD19×CD3 TCE",
        "SCLC: DLL3×CD3 TCE",
        "Melanoma: gp100×CD3 TCE",
        "NSCLC: Amivantamab mono",
    ]
    fa = v3["forensic_audit"]

    fig = plt.figure(figsize=(W_IN, 186.0 / 25.4))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.18, 1.02],
        width_ratios=[1.22, 1.02],
        left=0.255, right=0.975, top=0.945, bottom=0.065,
        hspace=0.35, wspace=0.21,
    )

    axA = fig.add_subplot(gs[0, 0])
    y = np.arange(len(t1))
    rep = [r["report_fi_pct"] for r in t1]
    rx = [r["rx_fi_pct"] for r in t1]
    ns = [r["n"] for r in t1]

    axA.barh(y - 0.18, rep, height=0.34, color=NAVY, label="Report-level fatal infection")
    axA.barh(y + 0.18, rx, height=0.34, color=TEAL, label="Infection PT coded fatal (code 5)")
    for i, (a, b) in enumerate(zip(rep, rx)):
        axA.text(a + 0.16, i - 0.18, f"{dr(a,2)}%", va="center", ha="left", fontsize=6.0, color=NAVY)
        axA.text(b + 0.16, i + 0.18, f"{dr(b,2)}%", va="center", ha="left", fontsize=6.0, color=TEAL)

    axA.axhline(7.5, color="#777777", lw=0.65, ls=":")
    axA.text(12.6, 7.28, "Hematologic", fontsize=6.2, style="italic", color=SLATE, ha="right", va="bottom")
    axA.text(12.6, 7.72, "Solid tumors", fontsize=6.2, style="italic", color=SLATE, ha="right", va="top")

    axA.set_yticks(y)
    axA.set_yticklabels([f"{lab} (n={n:,})" for lab, n in zip(short_y, ns)], fontsize=6.1)
    axA.set_xlabel("Share of suspect-drug reports (%)", fontsize=7.0)
    axA.set_xlim(0, 12.9)
    axA.set_ylim(-0.6, len(t1) - 0.4)
    axA.invert_yaxis()
    axA.set_title("Fatal infection by target class", loc="left", fontsize=7.8, fontweight="bold")
    axA.legend(frameon=False, loc="lower right", fontsize=6.1, bbox_to_anchor=(1.02, 0.0))
    despine(axA)
    panel_letter(axA, "a", x=-0.52, y=1.04)

    axB = fig.add_subplot(gs[0, 1])
    tot = fa["n_report_level_fatal_inf"]
    n_rx = fa["n_rx_fatal_inf"]
    bh = 0.36

    p1 = [100 * n_rx / tot, 100 * fa["n_unknown_inf_outcome"] / tot, 100 * fa["n_explicit_nonfatal_inf"] / tot]
    c1 = [NAVY, SLATE, GOLD]
    left = 0.0
    for idx, (pct, col) in enumerate(zip(p1, c1)):
        axB.barh(2.25, pct, left=left, height=bh, color=col, edgecolor="white", lw=0.7)
        if idx < 2:
            axB.text(left + pct / 2, 2.25, f"{dr(pct,1)}%", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
        else:
            axB.text(left + pct / 2, 2.46, f"{dr(pct,1)}%", ha="center", va="bottom", fontsize=6.0, color=DARK_GOLD, fontweight="bold")
        left += pct
    axB.text(0, 2.66, "1. Infection PT outcome (N = 3,325 report-level)", fontsize=6.4, fontweight="bold", ha="left", va="bottom")
    axB.text(0, 1.99, f"Coded fatal: {n_rx:,} | Unknown: {fa['n_unknown_inf_outcome']:,} | Non-fatal: {fa['n_explicit_nonfatal_inf']:,}",
             fontsize=6.0, color="black", ha="left", va="top")

    p2 = [100 * fa["n_rx_exclusive_fatal_inf"] / n_rx, 100 * fa["n_rx_multi_fatal_inf"] / n_rx]
    c2 = [TEAL, BLUE]
    left = 0.0
    for pct, col in zip(p2, c2):
        axB.barh(1.15, pct, left=left, height=bh, color=col, edgecolor="white", lw=0.7)
        axB.text(left + pct / 2, 1.15, f"{dr(pct,1)}%", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
        left += pct
    axB.text(0, 1.40, "2. Fatal-code exclusivity (N = 2,143 coded fatal)", fontsize=6.4, fontweight="bold", ha="left", va="bottom")
    axB.text(0, 0.89, f"Exclusive inf. code 5: {fa['n_rx_exclusive_fatal_inf']:,} | +Other fatal PT: {fa['n_rx_multi_fatal_inf']:,}",
             fontsize=6.0, color="black", ha="left", va="top")

    n_crs = fa["co_coded_broad_crs"]
    n_ic_only = fa["co_coded_broad_either"] - n_crs
    n_none = fa["co_coded_broad_neither"]
    p3 = [100 * n_crs / tot, 100 * n_ic_only / tot, 100 * n_none / tot]
    c3 = [VERM, CORAL, PURPLE]
    left = 0.0
    for idx, (pct, col) in enumerate(zip(p3, c3)):
        axB.barh(-0.02, pct, left=left, height=bh, color=col, edgecolor="white", lw=0.7)
        if idx != 1:
            axB.text(left + pct / 2, -0.02, f"{dr(pct,1)}%", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
        else:
            axB.text(left + pct / 2, 0.19, f"{dr(pct,1)}%", ha="center", va="bottom", fontsize=6.0, color="#A84C28", fontweight="bold")
        left += pct
    axB.text(0, 0.42, "3. Co-coded CRS or acute neurotoxicity (N = 3,325)", fontsize=6.4, fontweight="bold", ha="left", va="bottom")
    axB.text(0, -0.28, f"CRS: {n_crs:,} | Acute neuro. only: {n_ic_only:,} | Neither: {n_none:,}",
             fontsize=5.8, color="black", ha="left", va="top")

    leg_items = [(0, NAVY, "Coded"), (21, SLATE, "Unk."), (37, GOLD, "Non-fat."), (60, TEAL, "Excl."), (78, BLUE, "Multi")]
    for sx, scol, slab in leg_items:
        axB.add_patch(plt.Rectangle((sx, 2.98), 3.6, 0.11, color=scol, clip_on=False))
        axB.text(sx + 4.8, 3.035, slab, fontsize=5.8, va="center", ha="left")
    leg_items2 = [(0, VERM, "Co-coded CRS"), (32, CORAL, "Acute neuro. only"), (74, PURPLE, "Neither")]
    for sx, scol, slab in leg_items2:
        axB.add_patch(plt.Rectangle((sx, -0.60), 3.6, 0.11, color=scol, clip_on=False))
        axB.text(sx + 4.8, -0.545, slab, fontsize=5.6, va="center", ha="left")

    axB.set_xlim(0, 100)
    axB.set_ylim(-0.78, 3.22)
    axB.set_yticks([])
    axB.set_xticks([0, 25, 50, 75, 100])
    axB.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=6.4)
    axB.set_xlabel("Proportion of audited reports", fontsize=7.0)
    axB.set_title("Reaction-level attribution audit", loc="left", fontsize=7.8, fontweight="bold")
    despine(axB, left=False)
    panel_letter(axB, "b", x=-0.06, y=1.04)

    axC = fig.add_subplot(gs[1, :])
    cols = [
        ("crs_pct", "CRS\ncomposite"),
        ("icans_pct", "Acute\nneurotox."),
        ("inf_pct", "Any inf.\nPT"),
        ("report_fi_pct", "Fatal inf.\n(report)"),
        ("rx_fi_pct", "Fatal inf.\n(coded)"),
        ("dneuro_pct", "Delayed\nneuro."),
        ("spm_hem_pct", "Hem.\nSPM"),
    ]
    mat = np.array([[r[ck] for ck, _ in cols] for r in t1], dtype=float)
    norm_mat = mat / np.maximum(mat.max(axis=0, keepdims=True), 1.0)
    axC.imshow(norm_mat, aspect="auto", cmap=plt.cm.Blues, vmin=0.0, vmax=1.08)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            tcol = "white" if norm_mat[i, j] > 0.72 else "black"
            axC.text(j, i, f"{dr(mat[i, j],2)}%", ha="center", va="center", fontsize=6.1, color=tcol)
    for xl in np.arange(-0.5, len(cols), 1):
        axC.axvline(xl, color="white", lw=0.8)
    for yl in np.arange(-0.5, len(t1), 1):
        axC.axhline(yl, color="white", lw=0.8)
    axC.axhline(7.5, color="black", lw=0.95, ls="--")

    axC.set_xticks(np.arange(len(cols)))
    axC.set_xticklabels([lab for _, lab in cols], fontsize=6.5)
    axC.set_yticks(np.arange(len(t1)))
    axC.set_yticklabels(short_y, fontsize=6.2)
    axC.tick_params(length=0)
    for sp in axC.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    axC.set_title("Pan-cancer safety reporting matrix (column-scaled shading; % of suspect-drug reports)",
                  loc="left", fontsize=7.5, fontweight="bold")
    panel_letter(axC, "c", x=-0.30, y=1.05)

    save_both(fig, "Figure_1")


# ---------------------------------------------------------------------------
# FIGURE 2: Active-Comparator Forest (a), Corrected Bayesian Null (b), Solid-Tumor (c) (§3.2)
# ---------------------------------------------------------------------------
def make_figure_2(v3):
    ct = v3["contrasts"]
    cs29 = v3["common_support_29strata"]
    bc = v3["bayesian_calibration_corrected"]

    fig = plt.figure(figsize=(W_IN, 200.0 / 25.4))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.48, 0.92],
        width_ratios=[1.08, 1.02],
        left=0.315, right=0.975, top=0.95, bottom=0.065,
        hspace=0.34, wspace=0.46,
    )

    # Panel a: 9-row active-comparator forest plot
    axA = fig.add_subplot(gs[0, :])
    rows = [
        ("MM: BCMA vs GPRC5D TCE (coded)", "MM_BCMA_vs_GPRC5D__RX_FATAL_INF", None),
        ("MM: BCMA vs GPRC5D (no mucocut.)", "MM_BCMA_vs_GPRC5D__RX_FATAL_INF_NO_MUCO", None),
        ("MM: BCMA TCE vs pooled CAR-T (coded)", "MM_BCMA_vs_CART_POOLED__RX_FATAL_INF", None),
        ("MM: BCMA TCE vs cilta-cel (coded)", "MM_BCMA_vs_CILTA__RX_FATAL_INF", cs29["BCMA_vs_CILTA_rx_fatal"]),
        ("MM: BCMA TCE vs ide-cel (coded)", "MM_BCMA_vs_IDE__RX_FATAL_INF", cs29["BCMA_vs_IDE_rx_fatal"]),
        ("MM: Cilta-cel vs ide-cel (coded inf.)", "MM_CILTA_vs_IDE__RX_FATAL_INF", None),
        ("B-NHL: CD20 TCE vs CD19 CAR-T (coded)", "BNHL_CD20_vs_CD19_CART__RX_FATAL_INF", None),
        ("Pan-cancer: CAR-T vs TCE (Hem. SPM)", "PAN_CART_vs_TCE__SPM_HEM", None),
        ("MM: Cilta-cel vs ide-cel (delayed neuro.)", "MM_CILTA_vs_IDE__DELAYED_NEURO", None),
    ]

    axA.axvline(1.0, color="#666666", lw=0.85, ls="--", zorder=1)
    y_pos = np.arange(len(rows))
    for i in range(len(rows)):
        if i % 2 == 0:
            axA.axhspan(i - 0.45, i + 0.45, color="#F5F7FA", zorder=0)

    offsets = [(-0.24, "crude", SLATE, "o", "Crude ROR"),
               (-0.08, "baseline_logit", BLUE, "^", "Baseline logistic aOR"),
               (0.08, "mh", NAVY, "s", "Country–year–HCP MH OR"),
               (0.24, "mh_ind_confirmed", TEAL, "D", "Indication-confirmed MH OR")]

    for i, (lab, key, cs_extra) in enumerate(rows):
        blk = ct[key]
        for off, ek, col, mk, leglab in offsets:
            est = blk[ek]
            if not est:
                continue
            val = est["ror"] if ek == "crude" else (est["aOR"] if ek == "baseline_logit" else est["mh_or"])
            lo, hi = est["ci_lo"], est["ci_hi"]
            lbl = leglab if i == 0 else None
            axA.errorbar(val, i + off, xerr=[[val - lo], [hi - val]],
                         fmt=mk, color=col, ecolor=col, elinewidth=0.9, capsize=1.6,
                         markersize=3.8, label=lbl, zorder=4)
        mh = blk["mh"]
        txt = f"{dr(mh['mh_or'],2)} ({dr(mh['ci_lo'],2)}–{dr(mh['ci_hi'],2)}; {mh['n_shared_strata']} st.)"
        if cs_extra:
            txt += f" [CS {dr(cs_extra['mh_or'],2)}]"
        axA.text(14.8, i, txt, va="center", ha="left", fontsize=6.0, color="black", clip_on=False)

    axA.text(14.8, -0.72, "Primary MH OR (95% CI; strata)", fontsize=6.2, fontweight="bold", ha="left", va="bottom", clip_on=False)
    axA.set_xscale("log")
    axA.set_xlim(0.30, 13.5)
    axA.set_xticks([0.5, 1, 2, 4, 8])
    axA.set_xticklabels(["0.5", "1", "2", "4", "8"], fontsize=6.5)
    axA.set_yticks(y_pos)
    axA.set_yticklabels([r[0] for r in rows], fontsize=6.3)
    axA.set_ylim(-0.6, len(rows) - 0.4)
    axA.invert_yaxis()
    axA.set_xlabel("Odds ratio (log scale; MH ORs pool shared country × calendar year × HCP strata)", fontsize=7.0)
    axA.set_title("Active-comparator contrasts (unpooled BCMA CAR-T)", loc="left", fontsize=7.8, fontweight="bold", pad=10)
    axA.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.145), ncol=4, fontsize=6.1)
    despine(axA)
    posA = axA.get_position()
    axA.set_position([posA.x0, posA.y0, posA.width * 0.68, posA.height])
    panel_letter(axA, "a", x=-0.64, y=1.04)

    # Panel b (bottom-left): CORRECTED Bayesian empirical-null calibration
    axB = fig.add_subplot(gs[1, 0])
    b_rows = [
        ("BCMA vs GPRC5D\n(coded)", "MM_BCMA_vs_GPRC5D__RX_FATAL_INF"),
        ("BCMA vs GPRC5D\n(report)", "MM_BCMA_vs_GPRC5D__FATAL_INF"),
        ("BCMA vs ide-cel\n(coded)", "MM_BCMA_vs_IDE__RX_FATAL_INF"),
        ("BCMA vs CAR-T\n(pooled coded)", "MM_BCMA_vs_CART_POOLED__RX_FATAL_INF"),
        ("BCMA vs cilta-cel\n(coded)", "MM_BCMA_vs_CILTA__RX_FATAL_INF"),
    ]
    y_c = np.arange(len(b_rows))
    p_thresh = -math.log10(0.05)

    plug_vals, post_vals, post_ps = [], [], []
    for _, key in b_rows:
        bb = bc[key]
        plug_vals.append(min(-math.log10(max(bb["plug_in_p_sigma0"], 1e-6)), 6.0))
        post_vals.append(-math.log10(max(bb["posterior_predictive_p"], 1e-6)))
        post_ps.append(bb["posterior_predictive_p"])

    axB.barh(y_c - 0.17, plug_vals, height=0.31, color=LIGHT_SLATE, label="Plug-in (σ = 0)")
    axB.barh(y_c + 0.17, post_vals, height=0.31, color=NAVY, label="Posterior predictive (μ, σ)")
    axB.axvline(p_thresh, color=VERM, lw=0.95, ls="--", zorder=5)
    axB.text(p_thresh + 0.08, -0.58, "P = 0.05", fontsize=6.0, color=VERM, ha="left", va="bottom", fontweight="bold")

    for i, (pv, pp) in enumerate(zip(post_vals, post_ps)):
        plab = f"P = {dr(pp,3)}" if pp < 0.1 else f"P = {dr(pp,2)}"
        if pv > p_thresh:
            axB.text(pv + 0.12, i + 0.17, plab, va="center", ha="left", fontsize=6.1, color=NAVY, fontweight="bold")
        else:
            axB.annotate(
                plab, xy=(pv, i + 0.17), xytext=(1.52, i + 0.17),
                va="center", ha="left", fontsize=6.1, color=NAVY, fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
                arrowprops={"arrowstyle": "-", "color": NAVY, "lw": 0.55, "shrinkA": 1.5, "shrinkB": 1.0},
                zorder=6,
            )

    axB.set_yticks(y_c)
    axB.set_yticklabels([r[0] for r in b_rows], fontsize=6.0)
    axB.set_xlim(0, 6.8); axB.set_xticks([0, 1, 2, 3, 4, 5, 6])
    axB.set_ylim(-0.72, len(b_rows) - 0.35); axB.invert_yaxis()
    axB.set_xlabel("−log10(two-sided calibrated P; capped at 6)", fontsize=6.8)
    axB.set_title("Bayesian empirical-null (crude ROR)", loc="left", fontsize=7.4, fontweight="bold")
    axB.legend(frameon=False, loc="lower right", fontsize=5.9)
    despine(axB)
    posB = axB.get_position()
    axB.set_position([0.20, posB.y0, 0.315, posB.height * 0.90])
    panel_letter(axB, "b", x=-0.50, y=1.06)

    # Panel c (bottom-right): Solid-tumor CD3 engagers vs amivantamab monotherapy
    axC = fig.add_subplot(gs[1, 1])
    s_rows = [
        ("CRS composite\n(43.7% vs 0.4%)", "SOLID_CD3_vs_AMIV__CRS", VERM),
        ("Exact CRS PT\n(43.6% vs 0.2%)", "SOLID_CD3_vs_AMIV__EXACT_CRS_PT", "#8E2800"),
        ("Fatal inf. (report)\n(1.19% vs 1.23%)", "SOLID_CD3_vs_AMIV__FATAL_INF", NAVY),
        ("Fatal inf. (coded)\n(0.61% vs 0.77%)", "SOLID_CD3_vs_AMIV__RX_FATAL_INF", TEAL),
    ]
    axC.axvline(1.0, color="#666666", lw=0.8, ls="--")
    for i, (lab, key, col) in enumerate(s_rows):
        mh = ct[key]["mh"]
        cr = ct[key]["crude"]
        axC.errorbar(cr["ror"], i - 0.14, xerr=[[cr["ror"] - cr["ci_lo"]], [cr["ci_hi"] - cr["ror"]]],
                     fmt="o", color=LIGHT_SLATE, ecolor=LIGHT_SLATE, elinewidth=0.9, capsize=1.5, markersize=3.6,
                     label="Crude ROR" if i == 0 else None)
        axC.errorbar(mh["mh_or"], i + 0.14, xerr=[[mh["mh_or"] - mh["ci_lo"]], [mh["ci_hi"] - mh["mh_or"]]],
                     fmt="s", color=col, ecolor=col, elinewidth=1.1, capsize=1.8, markersize=4.2,
                     label="MH OR (71 strata)" if i == 0 else None)
        lbl_x = mh["ci_hi"] * 1.18 if i >= 2 else mh["ci_lo"] * 0.78
        ha_align = "left" if i >= 2 else "right"
        axC.text(lbl_x, i + 0.14, f"MH {dr(mh['mh_or'],1 if mh['mh_or']>=10 else 2)}",
                 va="center", ha=ha_align, fontsize=6.1, color=col, fontweight="bold")
    axC.set_xscale("log"); axC.set_xlim(0.3, 1400)
    axC.set_xticks([1, 10, 100, 1000]); axC.set_xticklabels(["1", "10", "100", "1,000"], fontsize=6.4)
    axC.set_yticks(np.arange(len(s_rows))); axC.set_yticklabels([r[0] for r in s_rows], fontsize=6.0)
    axC.set_ylim(-0.55, len(s_rows) - 0.45); axC.invert_yaxis()
    axC.set_xlabel("Odds ratio (log scale)", fontsize=7.0)
    axC.set_title("Solid-tumor CD3 TCE vs amivantamab", loc="left", fontsize=7.5, fontweight="bold")
    axC.legend(frameon=False, loc="lower right", fontsize=5.9)
    despine(axC)
    axC.set_position([0.675, posB.y0, 0.30, posB.height * 0.90])
    panel_letter(axC, "c", x=-0.46, y=1.06)

    save_both(fig, "Figure_2")


# ---------------------------------------------------------------------------
# FIGURE 3: Reporting Channels (a), HCP Strata (b), Full-Width Sensitivity Multiverse (c) (§3.3)
# ---------------------------------------------------------------------------
def make_figure_3(v3):
    reg = v3["reporting_regimes"]
    mv = v3["multiverse_v3"]

    fig = plt.figure(figsize=(W_IN, 178.0 / 25.4))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[0.98, 1.15],
        width_ratios=[1.05, 1.0],
        left=0.10, right=0.975, top=0.945, bottom=0.095,
        hspace=0.38, wspace=0.30,
    )

    # Panel a: Reporting-channel composition across 4 MM product groups
    axA = fig.add_subplot(gs[0, 0])
    m_keys = [
        ("MM_BCMA_CD3", "BCMA TCE\n(n=5,619)"),
        ("MM_GPRC5D_CD3", "Talquetamab\n(n=2,000)"),
        ("MM_BCMA_CART_CILTA", "Cilta-cel\n(n=6,312)"),
        ("MM_BCMA_CART_IDE", "Ide-cel\n(n=1,016)"),
    ]
    chans = [
        ("US_HCP", "US HCP", NAVY),
        ("US_NonHCP", "US non-HCP", CORAL),
        ("NonUS_HCP", "Non-US HCP", TEAL),
        ("NonUS_NonHCP", "Non-US non-HCP", LIGHT_SLATE),
    ]
    x = np.arange(len(m_keys))
    bot = np.zeros(len(m_keys))
    for ck, clab, ccol in chans:
        vals = np.array([reg[mk]["regimes"][ck]["share_pct"] for mk, _ in m_keys])
        axA.bar(x, vals, bottom=bot, width=0.58, color=ccol, edgecolor="white", lw=0.6, label=clab)
        for xi, v, b in zip(x, vals, bot):
            if v >= 10.5:
                tcol = "white" if ccol in (NAVY, TEAL) else "black"
                axA.text(xi, b + v / 2.0, f"{dr(v,1)}%", ha="center", va="center", fontsize=6.0, color=tcol, fontweight="bold")
        bot += vals
    axA.set_xticks(x); axA.set_xticklabels([lab for _, lab in m_keys], fontsize=6.0)
    axA.set_ylim(0, 115); axA.set_yticks([0, 25, 50, 75, 100])
    axA.set_ylabel("Share of reports (%)", fontsize=7.0)
    axA.set_title("Myeloma reporting channels by product", loc="left", fontsize=7.6, fontweight="bold")
    axA.legend(frameon=False, loc="upper center", ncol=2, fontsize=5.8, bbox_to_anchor=(0.5, 1.02))
    despine(axA)
    panel_letter(axA, "a", x=-0.18, y=1.05)

    # Panel b: Reaction-coded fatal infection inside US HCP vs Non-US HCP
    axB = fig.add_subplot(gs[0, 1])
    x2 = np.arange(2); w = 0.19
    b_series = [
        ("MM_BCMA_CD3", "BCMA TCE", NAVY),
        ("MM_GPRC5D_CD3", "Talquetamab", TEAL),
        ("MM_BCMA_CART_CILTA", "Cilta-cel", VERM),
        ("MM_BCMA_CART_IDE", "Ide-cel", GOLD),
    ]
    for j, (mk, lab, col) in enumerate(b_series):
        v_us = reg[mk]["regimes"]["US_HCP"]["rx_fi_pct"]
        v_nu = reg[mk]["regimes"]["NonUS_HCP"]["rx_fi_pct"]
        pos = x2 + (j - 1.5) * w
        axB.bar(pos, [v_us, v_nu], width=w * 0.90, color=col, label=lab)
        for px, pv in zip(pos, [v_us, v_nu]):
            axB.text(px, pv + 0.22, f"{dr(pv,1)}%", ha="center", va="bottom", fontsize=5.8, color=col, fontweight="bold")
    axB.set_xticks(x2); axB.set_xticklabels(["US HCP reports", "Non-US/unk. HCP reports"], fontsize=6.5)
    axB.set_ylim(0, 12.6)
    axB.set_ylabel("Reaction-coded fatal infection (%)", fontsize=6.9)
    axB.set_title("Fatal infection inside HCP strata", loc="left", fontsize=7.6, fontweight="bold")
    axB.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.8)
    despine(axB)
    panel_letter(axB, "b", x=-0.18, y=1.05)

    # Panel c (full bottom width): Audited reaction-coded sensitivity multiverse
    axC = fig.add_subplot(gs[1, :])
    mv_rows = [
        ("MM: BCMA vs GPRC5D engagers (coded fatal inf.)", "MM_BCMA_vs_GPRC5D__RX"),
        ("MM: BCMA engagers vs ide-cel (coded fatal inf.)", "MM_BCMA_vs_IDE__RX"),
        ("MM: BCMA engagers vs cilta-cel (coded fatal inf.)", "MM_BCMA_vs_CILTA__RX"),
        ("MM: BCMA engagers vs pooled CAR-T (coded)", "MM_BCMA_vs_CART_POOLED__RX"),
        ("B-NHL: CD20 engagers vs CD19 CAR-T (coded)", "BNHL_CD20_vs_CD19__RX"),
        ("Pan-cancer: CAR-T vs CD3 TCE (Hem. SPM)", "PAN_CART_vs_TCE__SPM_HEM"),
    ]
    axC.axvline(1.0, color="#666666", lw=0.85, ls="--")
    for i, (lab, key) in enumerate(mv_rows):
        blk = mv[key]
        evals = [s for s in blk["specs"] if s.get("evaluable")]
        crude_ors = [s["or"] for s in evals if s["mode"] == "crude"]
        logit_ors = [s["or"] for s in evals if s["mode"] in ("logit_base", "logit_comed")]
        mh_or = [s["or"] for s in evals if s["mode"] == "mh"][0]
        s01_or = blk["primary_s01_or"]
        if i % 2 == 0:
            axC.axhspan(i - 0.44, i + 0.44, color="#F5F7FA", zorder=0)
        rng = np.random.default_rng(100 + i)
        jit = rng.uniform(-0.15, 0.15, size=len(crude_ors))
        axC.scatter(crude_ors, i + jit, s=16, color=BLUE, alpha=0.68, edgecolor="none", zorder=2,
                    label="Crude perturbation" if i == 0 else None)
        if logit_ors:
            ljit = np.linspace(-0.08, 0.08, len(logit_ors))
            axC.scatter(logit_ors, i + ljit, s=28, color=PURPLE, marker="^", edgecolor="black", lw=0.35, zorder=3,
                        label="Logistic aOR (S20a/b)" if i == 0 else None)
        axC.scatter(s01_or, i, s=38, color=VERM, marker="D", edgecolor="black", lw=0.45, zorder=4,
                    label="Primary ROR (S01)" if i == 0 else None)
        axC.scatter(mh_or, i, s=56, color=TEAL, marker="*", edgecolor="black", lw=0.4, zorder=5,
                    label="Stratified MH OR" if i == 0 else None)
        axC.text(26.0, i, f"{blk['n_gt1']}/{blk['n_evaluable']} > 1  |  med {dr(blk['median_or'],2)}  |  MH {dr(mh_or,2)}",
                 va="center", ha="left", fontsize=6.0, color="black", clip_on=False)

    axC.text(26.0, -0.72, "Concordance (>1) | Median | MH OR", fontsize=6.1, fontweight="bold", ha="left", va="bottom", clip_on=False)
    axC.set_xscale("log"); axC.set_xlim(0.32, 23.0)
    axC.set_xticks([0.5, 1, 2, 5, 10, 20]); axC.set_xticklabels(["0.5", "1", "2", "5", "10", "20"], fontsize=6.5)
    axC.set_yticks(np.arange(len(mv_rows))); axC.set_yticklabels([r[0] for r in mv_rows], fontsize=6.2)
    axC.set_ylim(-0.6, len(mv_rows) - 0.4); axC.invert_yaxis()
    axC.set_xlabel("Odds ratio across evaluable sensitivity specifications (log scale)", fontsize=7.0)
    axC.set_title("Audited reaction-coded multiverse (26 specs)", loc="left", fontsize=7.4, fontweight="bold", pad=10)
    axC.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=4, fontsize=5.7, columnspacing=1.0, handletextpad=0.35)
    despine(axC)
    pC = axC.get_position()
    axC.set_position([0.325, pC.y0, 0.405, pC.height])
    panel_letter(axC, "c", x=-0.74, y=1.05)

    save_both(fig, "Figure_3")


# ---------------------------------------------------------------------------
# FIGURE 4: Temporal Onset Confounding, Weibull Shape Shift & Tipping Bounds (§3.4)
# ---------------------------------------------------------------------------
def make_figure_4(v3, cohort):
    t = v3["timing"]
    wp = v3["weibull_profiles"]

    bcma_tce = cohort["target_axis"] == "MM_BCMA_CD3"
    bcma_cart = cohort["target_axis"] == "MM_BCMA_CART"
    no_h = (cohort["CRS_HYPERINFLAM"] == 0) & (cohort["ICANS_ACUTE_NEURO"] == 0)

    def get_tto(mask, ycol):
        return np.sort(cohort.loc[mask & (cohort[ycol] == 1) & (cohort["has_tto"] == 1), "tto_days"].to_numpy(dtype=float))

    def plot_ecdf(ax, arr, col, ls, lw, lab):
        y = np.arange(1, len(arr) + 1) / len(arr)
        x_clip = np.minimum(arr, 365.0)
        ax.step(np.r_[0.0, x_clip, 365.0], np.r_[0.0, y, 1.0], where="post", color=col, ls=ls, lw=lw, label=lab)

    fig, axes = plt.subplots(2, 2, figsize=(W_IN, 162.0 / 25.4))

    ax = axes[0, 0]
    a1, a2 = get_tto(bcma_tce, "FATAL_SEVERE_INFECTION"), get_tto(bcma_cart, "FATAL_SEVERE_INFECTION")
    b1, b2 = get_tto(bcma_tce & no_h, "FATAL_SEVERE_INFECTION"), get_tto(bcma_cart & no_h, "FATAL_SEVERE_INFECTION")
    plot_ecdf(ax, a1, NAVY, "--", 1.0, f"BCMA TCE all (n={len(a1)}, med {dr(np.median(a1),0)} d)")
    plot_ecdf(ax, a2, VERM, "--", 1.0, f"BCMA CAR-T all (n={len(a2)}, med {dr(np.median(a2),0)} d)")
    plot_ecdf(ax, b1, NAVY, "-", 1.5, f"BCMA TCE no CRS/neuro. (n={len(b1)}, med {dr(np.median(b1),0)} d)")
    plot_ecdf(ax, b2, VERM, "-", 1.5, f"BCMA CAR-T no CRS/neuro. (n={len(b2)}, med {dr(np.median(b2),0)} d)")
    ax.axhline(0.5, color="#AAAAAA", lw=0.65, ls=":")
    ax.text(358, 0.08, f"All dated: P = {dr(t['MM_BCMA_vs_CART__FATAL_INF']['mwu_p'],3)}\n"
                       f"Excl. CRS/neuro.: P = {dr(t['MM_BCMA_vs_CART__FATAL_INF_NO_HYPER']['mwu_p'],2)}",
            ha="right", va="bottom", fontsize=6.1,
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "lw": 0.5, "pad": 2.2})
    ax.set_xlim(0, 365); ax.set_ylim(0, 1.03)
    ax.set_xlabel("Days from product start to case date", fontsize=7.0)
    ax.set_ylabel("Cumulative proportion of dated reports", fontsize=7.0)
    ax.set_title("MM report-level fatal infection", loc="left", fontsize=7.6, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.25), fontsize=5.5)
    despine(ax); panel_letter(ax, "a", x=-0.16, y=1.05)

    ax = axes[0, 1]
    c1, c2 = get_tto(bcma_tce, "rx_fatal_inf"), get_tto(bcma_cart, "rx_fatal_inf")
    d1, d2 = get_tto(bcma_tce & no_h, "rx_fatal_inf"), get_tto(bcma_cart & no_h, "rx_fatal_inf")
    plot_ecdf(ax, c1, TEAL, "--", 1.0, f"BCMA TCE all (n={len(c1)}, med {dr(np.median(c1),0)} d)")
    plot_ecdf(ax, c2, PURPLE, "--", 1.0, f"BCMA CAR-T all (n={len(c2)}, med {dr(np.median(c2),0)} d)")
    plot_ecdf(ax, d1, TEAL, "-", 1.5, f"BCMA TCE no CRS/neuro. (n={len(d1)}, med {dr(np.median(d1),0)} d)")
    plot_ecdf(ax, d2, PURPLE, "-", 1.5, f"BCMA CAR-T no CRS/neuro. (n={len(d2)}, med {dr(np.median(d2),0)} d)")
    ax.axhline(0.5, color="#AAAAAA", lw=0.65, ls=":")
    ax.text(358, 0.08, f"All dated: P = {dr(t['MM_BCMA_vs_CART__RX_FATAL_INF']['mwu_p'],3)}\n"
                       f"Excl. CRS/neuro.: P = {dr(t['MM_BCMA_vs_CART__RX_FATAL_INF_NO_HYPER']['mwu_p'],2)}",
            ha="right", va="bottom", fontsize=6.1,
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "lw": 0.5, "pad": 2.2})
    ax.set_xlim(0, 365); ax.set_ylim(0, 1.03)
    ax.set_xlabel("Days from product start to case date", fontsize=7.0)
    ax.set_ylabel("Cumulative proportion of dated reports", fontsize=7.0)
    ax.set_title("MM reaction-coded fatal infection (code 5)", loc="left", fontsize=7.6, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.25), fontsize=5.5)
    despine(ax); panel_letter(ax, "b", x=-0.16, y=1.05)

    ax = axes[1, 0]
    w_rows = [
        ("Solid CD3 TCE: CRS", "SOLID_CD3_TCE__CRS", VERM),
        ("MM BCMA TCE: CRS", "MM_BCMA_TCE__CRS", VERM),
        ("MM BCMA CAR-T: CRS", "MM_BCMA_CART__CRS", CORAL),
        ("B-NHL CD20 TCE: CRS", "BNHL_CD20_TCE__CRS", VERM),
        ("B-NHL CD19 CAR-T: CRS", "BNHL_CD19_CART__CRS", CORAL),
        ("MM BCMA TCE: coded inf. (no CRS/neuro.)", "MM_BCMA_TCE__RX_FATAL_INF_NO_HYPER", NAVY),
        ("MM BCMA CAR-T: coded inf. (no CRS/neuro.)", "MM_BCMA_CART__RX_FATAL_INF_NO_HYPER", TEAL),
        ("B-NHL CD20 TCE: coded inf. (no CRS/neuro.)", "BNHL_CD20_TCE__RX_FATAL_INF_NO_HYPER", NAVY),
        ("B-NHL CD19 CAR-T: coded inf. (no CRS/neuro.)", "BNHL_CD19_CART__RX_FATAL_INF_NO_HYPER", TEAL),
    ]
    ax.axvline(1.0, color="#666666", lw=0.85, ls="--")
    ax.axhline(4.5, color="#888888", lw=0.65, ls=":")
    for i, (lab, key, col) in enumerate(w_rows):
        w = wp[key]
        b, lo, hi = w["beta"], w["beta_lo"], w["beta_hi"]
        ax.errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt="s" if i >= 5 else "o",
                    color=col, ecolor=col, elinewidth=1.0, capsize=1.8, markersize=4.0)
        ax.text(1.32, i, f"β={dr(b,2)} | >30d: {dr(w['pct_gt30'],0)}%", va="center", ha="left", fontsize=5.7, color="black")
    ax.set_yticks(np.arange(len(w_rows))); ax.set_yticklabels([r[0] for r in w_rows], fontsize=5.4)
    ax.set_xlim(0.35, 2.02); ax.set_xticks([0.5, 0.75, 1.0, 1.25])
    ax.set_ylim(-0.6, len(w_rows) - 0.4); ax.invert_yaxis()
    ax.set_xlabel("Weibull shape β (95% CI; recorded case-date intervals)", fontsize=6.4)
    ax.set_title("Early CRS vs late infection Weibull shape", loc="left", fontsize=7.4, fontweight="bold")
    despine(ax); panel_letter(ax, "c", x=-0.56, y=1.05)

    ax = axes[1, 1]
    t_rows = [
        ("MM report-level\nAll dated", 47.0, 23.0),
        ("MM report-level\nNo CRS/neuro.", 69.0, 71.0),
        ("MM reaction-coded\nAll dated", 59.0, 27.0),
        ("MM reaction-coded\nNo CRS/neuro.", 84.0, 87.0),
        ("Scenario A\n(undated: 7 vs 180 d)", 7.0, 180.0),
        ("Scenario B\n(undated: 180 vs 7 d)", 180.0, 7.0),
    ]
    for i, (lab, v1, v2) in enumerate(t_rows):
        ax.plot([v1, v2], [i, i], color="#999999", lw=1.1, zorder=1)
        dy = 0.14 if abs(v1 - v2) < 8 else 0.0
        ax.scatter(v1, i - dy, s=30, color=NAVY, marker="o", zorder=3, label="BCMA TCE" if i == 0 else None)
        ax.scatter(v2, i + dy, s=30, color=VERM, marker="s", zorder=3, label="BCMA CAR-T" if i == 0 else None)
        if abs(v1 - v2) < 8:
            ax.text(v1 - 6, i - dy - 0.04, f"{dr(v1,0)} d", ha="right", va="center", fontsize=5.9, color=NAVY, fontweight="bold")
            ax.text(v2 + 6, i + dy + 0.04, f"{dr(v2,0)} d", ha="left", va="center", fontsize=5.9, color=VERM, fontweight="bold")
        else:
            ax.text(v1, i - 0.24, f"{dr(v1,0)} d", ha="center", va="bottom", fontsize=5.9, color=NAVY, fontweight="bold")
            ax.text(v2, i + 0.24, f"{dr(v2,0)} d", ha="center", va="top", fontsize=5.9, color=VERM, fontweight="bold")
    ax.axhline(3.42, color="#888888", lw=0.65, ls=":")
    ax.set_yticks(np.arange(len(t_rows))); ax.set_yticklabels([r[0] for r in t_rows], fontsize=5.8)
    ax.set_xlim(-12, 206); ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_ylim(-0.7, len(t_rows) - 0.3); ax.invert_yaxis()
    ax.set_xlabel("Median case-date interval (days; illustrative scenarios)", fontsize=6.4)
    ax.set_title("Onset convergence & missing-date scenarios", loc="left", fontsize=7.3, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0)
    despine(ax); panel_letter(ax, "d", x=-0.34, y=1.05)

    fig.subplots_adjust(left=0.145, right=0.98, top=0.94, bottom=0.075, hspace=0.36, wspace=0.42)
    p00 = axes[0, 0].get_position(); p01 = axes[0, 1].get_position()
    p10 = axes[1, 0].get_position(); p11 = axes[1, 1].get_position()
    axes[0, 0].set_position([0.09, p00.y0, 0.39, p00.height])
    axes[0, 1].set_position([0.58, p01.y0, 0.39, p01.height])
    axes[1, 0].set_position([0.265, p10.y0, 0.265, p10.height])
    axes[1, 1].set_position([0.685, p11.y0, 0.29, p11.height])

    save_both(fig, "Figure_4")


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURE S1: Geographic & Calendar-Era Stratification (§3.3)
# ---------------------------------------------------------------------------
def make_figure_s1(v3):
    sg = v3["subgroups_region_era"]
    rows = [
        ("MM: BCMA vs GPRC5D", "MM_BCMA_vs_GPRC5D__RX"),
        ("MM: BCMA vs pooled CAR-T", "MM_BCMA_vs_CART_POOLED__RX"),
        ("MM: BCMA vs cilta-cel", "MM_BCMA_vs_CILTA__RX"),
        ("MM: BCMA vs ide-cel", "MM_BCMA_vs_IDE__RX"),
        ("B-NHL: CD20 vs CD19 CAR-T", "BNHL_CD20_vs_CD19_CART__RX"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 118.0 / 25.4), sharey=True)

    def fmt_pint(p):
        if p is None:
            return "$P_{\\mathrm{int}}$ = NA"
        if p < 0.001:
            return "$P_{\\mathrm{int}}$ < 0.001"
        return f"$P_{{\\mathrm{{int}}}}$ = {dr(p, 3)}"

    ax = axes[0]
    ax.axvline(1.0, color="#666666", lw=0.8, ls="--")
    for i, (lab, key) in enumerate(rows):
        b = sg[key]
        if i % 2 == 0:
            ax.axhspan(i - 0.42, i + 0.42, color="#F5F7FA", zorder=0)
        for off, sk, col, mk, leg in [(-0.15, "US", NAVY, "s", "United States"), (0.15, "NonUS", TEAL, "o", "Non-US / unknown")]:
            st = b[sk]
            ax.errorbar(st["mh_or"], i + off, xerr=[[st["mh_or"] - st["ci_lo"]], [st["ci_hi"] - st["mh_or"]]],
                        fmt=mk, color=col, ecolor=col, elinewidth=1.0, capsize=1.8, markersize=4.0,
                        label=leg if i == 0 else None)
        ax.text(10.5, i, fmt_pint(b["region_interaction_p"]), va="center", ha="left", fontsize=5.9, color="black")
    ax.set_xscale("log"); ax.set_xlim(0.32, 34.0)
    ax.set_xticks([0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_yticks(np.arange(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.invert_yaxis()
    ax.set_xlabel("Reaction-coded fatal infection MH OR (95% CI)", fontsize=6.8)
    ax.set_title("Geographic stratification (US vs non-US)", loc="left", fontsize=7.4, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=6.0)
    despine(ax); panel_letter(ax, "a", x=-0.42, y=1.05)

    ax = axes[1]
    ax.axvline(1.0, color="#666666", lw=0.8, ls="--")
    for i, (lab, key) in enumerate(rows):
        b = sg[key]
        if i % 2 == 0:
            ax.axhspan(i - 0.42, i + 0.42, color="#F5F7FA", zorder=0)
        for off, sk, col, mk, leg in [(-0.15, "Era_2017_2023", GOLD, "^", "2017–2023"), (0.15, "Era_2024_2026", PURPLE, "D", "2024–Q3 2026")]:
            st = b[sk]
            if not st.get("evaluable"):
                continue
            ax.errorbar(st["mh_or"], i + off, xerr=[[st["mh_or"] - st["ci_lo"]], [st["ci_hi"] - st["mh_or"]]],
                        fmt=mk, color=col, ecolor=col, elinewidth=1.0, capsize=1.8, markersize=4.0,
                        label=leg if i == 0 else None)
        ax.text(10.5, i, fmt_pint(b["era_interaction_p"]), va="center", ha="left", fontsize=5.9, color="black")
    ax.set_xscale("log"); ax.set_xlim(0.32, 34.0)
    ax.set_xticks([0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_xlabel("Reaction-coded fatal infection MH OR (95% CI)", fontsize=6.8)
    ax.set_title("Calendar-era stratification (≤2023 vs 2024–2026)", loc="left", fontsize=7.4, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=6.0)
    despine(ax); panel_letter(ax, "b", x=-0.10, y=1.05)

    fig.subplots_adjust(left=0.25, right=0.98, top=0.88, bottom=0.24, wspace=0.14)
    save_both(fig, "Figure_S1")


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURE S2: Onset-Window Composition & Hierarchy Priority (§3.4)
# ---------------------------------------------------------------------------
def make_figure_s2(v3):
    wc = v3["window_composition"]
    fig, axes = plt.subplots(2, 2, figsize=(W_IN, 148.0 / 25.4), sharey=True)
    win_keys = [("le30d", "≤ 30 d"), ("d31_180", "31–180 d"), ("gt180d", "> 180 d")]

    specs = [
        (axes[0, 0], "MM_BCMA_TCE", "inf_first", "a", "MM BCMA TCE — infection-first priority"),
        (axes[0, 1], "MM_BCMA_CART", "inf_first", "b", "MM BCMA CAR-T — infection-first priority"),
        (axes[1, 0], "MM_BCMA_TCE", "acute_first", "c", "MM BCMA TCE — acute CRS/ICANS-first priority"),
        (axes[1, 1], "MM_BCMA_CART", "acute_first", "d", "MM BCMA CAR-T — acute CRS/ICANS-first priority"),
    ]
    for ax, grp, mode, letter, title in specs:
        wd = wc[grp]["windows"]
        x = np.arange(3)
        inf_v = np.array([wd[k][f"{mode}_inf_pct"] for k, _ in win_keys])
        ac_v = np.array([wd[k][f"{mode}_acute_pct"] for k, _ in win_keys])
        oth_v = np.maximum(0.0, 100.0 - inf_v - ac_v)
        rx_v = np.array([wd[k]["rx_fatal_inf_pct"] for k, _ in win_keys])

        ax.bar(x, inf_v, width=0.54, color=NAVY, edgecolor="white", lw=0.6, label="Report-level infection")
        ax.bar(x, ac_v, bottom=inf_v, width=0.54, color=VERM, edgecolor="white", lw=0.6, label="Acute CRS / ICANS")
        ax.bar(x, oth_v, bottom=inf_v + ac_v, width=0.54, color=LIGHT_SLATE, edgecolor="white", lw=0.6, label="Other / SPM / cytopenia")
        ax.plot(x, rx_v, color=GOLD, marker="D", ms=4.5, lw=1.2, ls="-", label="Reaction-coded fatal inf. (overlay)", zorder=5)

        for xi, iv, av, ov, rv in zip(x, inf_v, ac_v, oth_v, rx_v):
            if iv >= 11:
                y_inf_txt = iv / 2.0
                if abs(y_inf_txt - rv) < 7.5:
                    y_inf_txt = iv * 0.74 if (iv - rv) > 10.0 else max(5.5, rv - 9.0)
                ax.text(xi, y_inf_txt, f"{dr(iv,1)}%", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
            if av >= 11:
                y_ac_txt = iv + av / 2.0
                if abs(y_ac_txt - rv) < 7.5:
                    y_ac_txt = iv + av * 0.74
                ax.text(xi, y_ac_txt, f"{dr(av,1)}%", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
            if ov >= 11:
                ax.text(xi, iv + av + ov / 2, f"{dr(ov,1)}%", ha="center", va="center", fontsize=6.0, color="black", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{wl}\n(n={wd[k]['n']})" for k, wl in win_keys], fontsize=6.3)
        ax.set_ylim(0, 105)
        ax.set_title(title, loc="left", fontsize=7.2, fontweight="bold")
        despine(ax); panel_letter(ax, letter, x=-0.14, y=1.05)

    axes[0, 0].set_ylabel("Share of dated fatal reports (%)", fontsize=7.0)
    axes[1, 0].set_ylabel("Share of dated fatal reports (%)", fontsize=7.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.53, 0.005), fontsize=6.0)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.12, hspace=0.38, wspace=0.14)
    save_both(fig, "Figure_S2")


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURE S3: External Benchmarks — USPI CRS (a), USPI Inf (b), CT.gov Arms (c) (§3.5)
# ---------------------------------------------------------------------------
def make_figure_s3(v3):
    ub = v3["uspi_corrected_benchmark"]
    rows = ub["rows"]
    crs_df = pd.DataFrame([r for r in rows if r["uspi_crs_any_pct"] is not None])
    inf_df = pd.DataFrame([r for r in rows if r["uspi_g34_or_ser_inf_pct"] is not None])
    ct_arm = v3["ctgov_audited_benchmark"]
    arms = pd.DataFrame(ct_arm["rows"])
    tce_set = {"teclistamab", "elranatamab", "linvoseltamab", "talquetamab", "epcoritamab",
               "glofitamab", "mosunetuzumab", "blinatumomab", "tarlatamab", "tebentafusp"}

    fig = plt.figure(figsize=(W_IN, 178.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], left=0.095, right=0.975, top=0.945, bottom=0.075, hspace=0.34, wspace=0.28)

    # Panel a: 16 verified USPI CRS labels
    ax = fig.add_subplot(gs[0, 0])
    for is_tce, col, mk, lab in [(True, NAVY, "o", "CD3 TCE (n=10)"), (False, VERM, "s", "CAR-T (n=6)")]:
        sub = crs_df[crs_df["drug"].isin(tce_set) == is_tce]
        ax.scatter(sub["uspi_crs_any_pct"], sub["faers_crs_pct"], s=28, color=col, marker=mk,
                   edgecolor="black", lw=0.35, label=lab, zorder=3)
    c1 = np.polyfit(crs_df["uspi_crs_any_pct"], crs_df["faers_crs_pct"], 1)
    xs = np.linspace(12, 96, 100)
    ax.plot(xs, np.polyval(c1, xs), color="#9AA5B1", lw=0.9, ls="--", zorder=1)
    pos_a = {
        "idecabtagene vicleucel": (85, 64.5, "right"), "axicabtagene ciloleucel": (85, 53.5, "right"),
        "brexucabtagene autoleucel": (93, 41.2, "center"), "tisagenlecleucel": (70, 46.8, "right"),
        "lisocabtagene maraleucel": (52, 43.2, "right"), "tarlatamab": (57, 52.8, "left"),
        "glofitamab": (74, 39.2, "left"), "epcoritamab": (48, 35.6, "right"),
        "mosunetuzumab": (36, 32.0, "right"), "teclistamab": (69, 20.0, "center"),
        "talquetamab": (78, 29.8, "left"), "tebentafusp": (94, 17.8, "center"),
        "elranatamab": (57, 13.5, "right"), "linvoseltamab": (43, 21.8, "right"),
        "ciltacabtagene autoleucel": (78, 12.2, "right"), "blinatumomab": (19, 9.2, "left"),
    }
    for _, row in crs_df.iterrows():
        d = row["drug"]; tx, ty, ha = pos_a[d]
        ax.annotate(SHORT_NAMES[d], xy=(row["uspi_crs_any_pct"], row["faers_crs_pct"]), xytext=(tx, ty),
                    fontsize=5.6, ha=ha, va="center", color="black",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
                    arrowprops={"arrowstyle": "-", "color": "#B0B8C0", "lw": 0.4, "shrinkA": 1.2, "shrinkB": 3.0})
    sc = ub["spearman_crs_composite"]
    ax.text(13, 66.5, f"Spearman ρ = {dr(sc['rho'],3)} (P = {dr(sc['p'],3)})", fontsize=6.2, fontweight="bold")
    ax.set_xlim(10, 108); ax.set_ylim(4, 70)
    ax.set_xlabel("Verified FDA USPI any-grade CRS (%)", fontsize=6.9)
    ax.set_ylabel("FAERS CRS reporting share (%)", fontsize=6.9)
    ax.set_title("FDA USPI CRS (16 verified labels, N = 4,417)", loc="left", fontsize=7.3, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=5.8)
    despine(ax); panel_letter(ax, "a", x=-0.18, y=1.05)

    # Panel b: 15 verified USPI G3-4 / serious infection labels
    ax = fig.add_subplot(gs[0, 1])
    for is_tce, col, mk, lab in [(True, NAVY, "o", "CD3 TCE (n=9)"), (False, VERM, "s", "CAR-T (n=6)")]:
        sub = inf_df[inf_df["drug"].isin(tce_set) == is_tce]
        ax.scatter(sub["uspi_g34_or_ser_inf_pct"], sub["faers_inf_pct"], s=28, color=col, marker=mk,
                   edgecolor="black", lw=0.35, label=lab, zorder=3)
    pos_b = {
        "elranatamab": (31.0, 37.5, "center"), "epcoritamab": (16.5, 36.2, "left"),
        "teclistamab": (35.8, 32.5, "left"), "mosunetuzumab": (15.0, 28.0, "left"),
        "glofitamab": (10.5, 21.0, "left"), "tisagenlecleucel": (33.8, 24.4, "left"),
        "lisocabtagene maraleucel": (11.2, 19.6, "right"), "axicabtagene ciloleucel": (18.2, 18.0, "left"),
        "blinatumomab": (26.2, 17.4, "left"), "linvoseltamab": (38.0, 18.2, "center"),
        "brexucabtagene autoleucel": (33.5, 12.2, "center"), "talquetamab": (16.2, 11.8, "right"),
        "ciltacabtagene autoleucel": (24.6, 11.0, "left"), "idecabtagene vicleucel": (20.8, 8.8, "center"),
        "tarlatamab": (15.2, 5.2, "left"),
    }
    for _, row in inf_df.iterrows():
        d = row["drug"]; tx, ty, ha = pos_b[d]
        ax.annotate(SHORT_NAMES[d], xy=(row["uspi_g34_or_ser_inf_pct"], row["faers_inf_pct"]), xytext=(tx, ty),
                    fontsize=5.6, ha=ha, va="center", color="black",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
                    arrowprops={"arrowstyle": "-", "color": "#B0B8C0", "lw": 0.4, "shrinkA": 1.2, "shrinkB": 3.0})
    si = ub["spearman_inf_severe"]
    ax.text(8.5, 38.5, f"Spearman ρ = {dr(si['rho'],3)} (P = {dr(si['p'],2)})", fontsize=6.2, fontweight="bold")
    ax.set_xlim(7, 43); ax.set_ylim(2, 41)
    ax.set_xlabel("Verified FDA USPI G3–4 / ≥3 / serious inf. (%)", fontsize=6.6)
    ax.set_ylabel("FAERS infection-PT share (%)", fontsize=6.9)
    ax.set_title("FDA USPI infection (15 verified labels, N = 4,172)", loc="left", fontsize=7.3, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=5.8)
    despine(ax); panel_letter(ax, "b", x=-0.18, y=1.05)

    # Panel c (bottom full width centered): Audited ClinicalTrials.gov single experimental arms (10 products)
    ax = fig.add_subplot(gs[1, :])
    tce_drugs = {"elranatamab", "epcoritamab", "blinatumomab", "tebentafusp"}
    cart_drugs = {"axicabtagene ciloleucel", "brexucabtagene autoleucel", "ciltacabtagene autoleucel",
                  "idecabtagene vicleucel", "lisocabtagene maraleucel", "tisagenlecleucel"}
    for col, mk, lab, dset in [(NAVY, "o", "CD3 TCE (n=4)", tce_drugs), (VERM, "s", "CAR-T (n=6)", cart_drugs)]:
        sub = arms[arms["drug"].isin(dset)]
        ax.scatter(sub["max_single_infection_term_per_100"], sub["faers_inf_pct_exact"], s=34,
                   color=col, marker=mk, edgecolor="black", lw=0.35, label=lab, zorder=3)
    coef = np.polyfit(arms["max_single_infection_term_per_100"], arms["faers_inf_pct_exact"], 1)
    xs2 = np.linspace(0, 20, 100)
    ax.plot(xs2, np.polyval(coef, xs2), color="#9AA5B1", lw=0.9, ls="--", zorder=1)
    pos_c = {
        "epcoritamab": (18.4, 37.8, "center"), "elranatamab": (12.2, 31.2, "center"),
        "tisagenlecleucel": (8.6, 25.0, "left"), "lisocabtagene maraleucel": (2.5, 20.8, "left"),
        "axicabtagene ciloleucel": (10.5, 18.2, "left"), "blinatumomab": (4.6, 10.2, "right"),
        "brexucabtagene autoleucel": (17.5, 11.4, "center"), "ciltacabtagene autoleucel": (6.8, 10.8, "left"),
        "idecabtagene vicleucel": (11.8, 8.6, "left"), "tebentafusp": (1.4, 6.2, "left"),
    }
    for _, row in arms.iterrows():
        d = row["drug"]; tx, ty, ha = pos_c[d]
        ax.annotate(SHORT_NAMES[d], xy=(row["max_single_infection_term_per_100"], row["faers_inf_pct_exact"]),
                    xytext=(tx, ty), fontsize=6.0, ha=ha, va="center", color="black",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
                    arrowprops={"arrowstyle": "-", "color": "#B0B8C0", "lw": 0.45, "shrinkA": 1.5, "shrinkB": 3.5})
    st_c = ct_arm["max_single_pt_vs_faers_inf"]
    st_sum = ct_arm["summed_pts_vs_faers_inf"]
    ci_lo_s = dr(st_c["pearson_ci_lo"], 2).replace("-", "−")
    ax.text(0.2, 41.0,
            f"Largest single PT: Pearson r = {dr(st_c['pearson_r'],3)} (95% CI {ci_lo_s} to {dr(st_c['pearson_ci_hi'],2)}, P = {dr(st_c['pearson_p'],3)}); "
            f"Spearman ρ = {dr(st_c['spearman_rho'],2)} (P = {dr(st_c['spearman_p'],2)})\n"
            f"Summed infection PTs (same 10 arms): Pearson r = {dr(st_sum['pearson_r'],3)} (P = {dr(st_sum['pearson_p'],3)}); "
            f"Spearman ρ = {dr(st_sum['spearman_rho'],2)} (P = {dr(st_sum['spearman_p'],2)})",
            fontsize=5.9, va="top", ha="left")
    ax.set_xlim(-0.8, 21.5); ax.set_ylim(0, 43.0)
    ax.set_xlabel("Largest single serious infection preferred term per 100 participants (ClinicalTrials.gov)", fontsize=6.9)
    ax.set_ylabel("FAERS infection-PT share (%)", fontsize=6.9)
    ax.set_title("Audited ClinicalTrials.gov single experimental arms (10 products, N = 1,661)", loc="left", fontsize=7.4, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=6.0)
    despine(ax); panel_letter(ax, "c", x=-0.10, y=1.05)

    save_both(fig, "Figure_S3")


def main():
    v3 = json.loads((RES / "v3_recompute_results.json").read_text(encoding="utf-8"))
    cohort = pd.read_csv(RES / "v3_cohort_enriched.csv.gz")
    make_figure_1(v3)
    make_figure_2(v3)
    make_figure_3(v3)
    make_figure_4(v3, cohort)
    make_figure_s1(v3)
    make_figure_s2(v3)
    make_figure_s3(v3)
    print("ALL 7 MONOTONIC v3.0 FIGURES GENERATED CLEANLY!")


if __name__ == "__main__":
    main()
