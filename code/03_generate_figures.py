#!/usr/bin/env python3
"""Publication-grade multi-panel vector figures for Study (Drug Safety and universal submissions)."""
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
sys.path.insert(
    0,
    ". .",
)
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARTICLE = Path(__file__).resolve().parents[2]
RES = ARTICLE / "_WORK" / "03_results"
FIG = ARTICLE / "_WORK" / "04_figures"
PREV = FIG / "previews"
SUBS = [
    ARTICLE / "SUBMISSION" / "figures_universal" / "Figure",
    ARTICLE / "SUBMISSION" / "figures_reach" / "Figure",
]
for d in [FIG, PREV, *SUBS]:
    d.mkdir(parents=True, exist_ok=True)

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

plt.rcParams.update({
    "font.size": 7.2,
    "axes.labelsize": 7.4,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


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
        fontsize=9.8,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def save_fig(fig, name):
    pdf = FIG / f"{name}.pdf"
    png = PREV / f"{name}.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=300)
    if name.startswith("Figure_") and not name.startswith("Figure_S"):
        for dest in SUBS:
            shutil.copy2(pdf, dest / f"{name}.pdf")
    plt.close(fig)


def load():
    master = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
    cohort = pd.read_csv(RES / "primary_cohort_dedup_ps.csv.gz")
    return master, cohort


# ---------------------------------------------------------------------------
# FIGURE 1: Pan-Cancer Fatal-Infection Landscape, Reaction Audit & Toxicity Matrix
# ---------------------------------------------------------------------------
def make_figure_1(master):
    audit = master["endpoint_validity_upgrade"]["reaction_outcome_audit"]
    axis_map = {r["name"]: r for r in master["per_axis_summary"]}
    order = [
        ("MM_BCMA_CD3", "MM: BCMA TCE"),
        ("MM_GPRC5D_CD3", "MM: GPRC5D TCE"),
        ("MM_BCMA_CART", "MM: BCMA CAR T"),
        ("BNHL_CD20_CD3", "B-NHL: CD20 TCE"),
        ("BNHL_CD19_CART", "B-NHL: CD19 CAR T"),
        ("BNHL_ALL_CD19_CART", "B-NHL/ALL: CAR T"),
        ("BALL_CD19_CD3", "B-ALL: CD19 TCE"),
        ("SOLID_DLL3_CD3", "SCLC: DLL3 TCE"),
        ("SOLID_GP100_CD3", "Melanoma: gp100 TCE"),
        ("SOLID_AMIV_MONO", "NSCLC: Amivantamab mono"),
    ]

    fig = plt.figure(figsize=(W_IN, 178.0 / 25.4))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.10, 1.05],
        width_ratios=[1.20, 1.05],
        left=0.25, right=0.97, top=0.94, bottom=0.08,
        hspace=0.38, wspace=0.22,
    )

    # Panel A: Grouped bar chart (Report-level vs Reaction-coded fatal infection)
    axA = fig.add_subplot(gs[0, 0])
    y = np.arange(len(order))
    legacy = [audit["by_axis"][k]["legacy_fatal_inf_pct"] for k, _ in order]
    coded = [audit["by_axis"][k]["reaction_coded_fatal_inf_pct"] for k, _ in order]
    ns = [audit["by_axis"][k]["n_reports"] for k, _ in order]

    axA.barh(y - 0.18, legacy, height=0.34, color=NAVY, label="Report-level fatal infection")
    axA.barh(y + 0.18, coded, height=0.34, color=TEAL, label="Infection PT coded fatal (code 5)")
    for i, (a, b) in enumerate(zip(legacy, coded)):
        # Preserve the count-derived two-decimal values in the frozen audit.
        axA.text(a + 0.16, i - 0.18, f"{a:.2f}%", va="center", ha="left", fontsize=6.2, color=NAVY)
        axA.text(b + 0.16, i + 0.18, f"{b:.2f}%", va="center", ha="left", fontsize=6.2, color=TEAL)
    axA.axhline(6.5, color="#888888", lw=0.6, ls=":")
    axA.text(12.4, 6.28, "Haematologic", fontsize=6.2, style="italic", color=SLATE, ha="right", va="bottom")
    axA.text(12.4, 6.72, "Solid tumours", fontsize=6.2, style="italic", color=SLATE, ha="right", va="top")

    axA.set_yticks(y)
    axA.set_yticklabels([f"{lab} (n={n:,})" for (_, lab), n in zip(order, ns)], fontsize=6.3)
    axA.set_xlabel("Share of suspect-drug reports (%)", fontsize=7.0)
    axA.set_xlim(0, 12.8)
    axA.set_ylim(-0.6, len(order) - 0.4)
    axA.invert_yaxis()
    axA.set_title("Fatal infection by target class", loc="left", fontsize=7.8, fontweight="bold")
    axA.legend(frameon=False, loc="lower right", fontsize=6.2, bbox_to_anchor=(1.02, 0.01))
    despine(axA)
    panel_letter(axA, "a", x=-0.52, y=1.04)

    # Panel B: Attribution decomposition of all 3,325 report-level fatal infections
    axB = fig.add_subplot(gs[0, 1])
    total = audit["legacy_fatal_infection_n"]
    n_fat = audit["reaction_outcome_fatal_among_legacy_n"]["n"]
    n_unk = audit["unknown_infection_outcome_n"]["n"]
    n_non = audit["explicit_nonfatal_infection_outcome_n"]["n"]

    n_crs = audit["co_coded_crs_n"]["n"]
    n_either = audit["co_coded_crs_or_icans_n"]["n"]
    n_icans_only = n_either - n_crs
    n_none = audit["no_crs_no_icans_n"]["n"]

    bh = 0.44
    # Top bar: reaction outcome (note 10.05% -> place label cleanly centered with crisp font)
    p1 = [100 * n_fat / total, 100 * n_unk / total, 100 * n_non / total]
    c1 = [NAVY, SLATE, GOLD]
    left = 0.0
    for idx_seg, (pct, col) in enumerate(zip(p1, c1)):
        axB.barh(1.15, pct, left=left, height=bh, color=col, edgecolor="white", linewidth=0.7)
        if idx_seg < 2:
            axB.text(left + pct / 2.0, 1.15, f"{pct:.1f}%", ha="center", va="center", fontsize=6.3, color="white", fontweight="bold")
        else:
            axB.text(left + pct / 2.0, 1.44, f"{pct:.1f}%", ha="center", va="bottom", fontsize=6.2, color="#8A5E00", fontweight="bold")
        left += pct

    # Bottom bar: co-coded CRS / ICANS
    p2 = [100 * n_crs / total, 100 * n_icans_only / total, 100 * n_none / total]
    c2 = [VERM, CORAL, TEAL]
    left = 0.0
    for idx_seg, (pct, col) in enumerate(zip(p2, c2)):
        axB.barh(0.0, pct, left=left, height=bh, color=col, edgecolor="white", linewidth=0.7)
        if idx_seg != 1:
            axB.text(left + pct / 2.0, 0.0, f"{pct:.1f}%", ha="center", va="center", fontsize=6.3, color="white", fontweight="bold")
        else:
            axB.text(left + pct / 2.0, 0.28, f"{pct:.1f}%", ha="center", va="bottom", fontsize=6.2, color="#A84C28", fontweight="bold")
        left += pct

    axB.text(0, 1.50, "Infection PT reaction outcome (N = 3,325)", fontsize=6.7, fontweight="bold", ha="left", va="bottom")
    axB.text(0, 0.40, "Co-coded CRS or acute neurotoxicity", fontsize=6.7, fontweight="bold", ha="left", va="bottom")

    axB.text(0, 0.85, f"Coded fatal: {n_fat:,}  |  Unknown: {n_unk:,}  |  Non-fatal: {n_non:,}",
             fontsize=6.2, color="black", ha="left", va="top")
    axB.text(0, -0.30, f"CRS: {n_crs:,}  |  ICANS only: {n_icans_only:,}  |  Neither: {n_none:,}",
             fontsize=6.2, color="black", ha="left", va="top")

    leg_y = 1.92
    for sx, scol, slab in ((0, NAVY, "Coded fatal"), (36, SLATE, "Unknown"), (68, GOLD, "Non-fatal")):
        axB.add_patch(plt.Rectangle((sx, leg_y), 5.0, 0.11, color=scol, clip_on=False))
        axB.text(sx + 6.5, leg_y + 0.055, slab, fontsize=6.2, va="center", ha="left")

    leg_y2 = -0.66
    for sx, scol, slab in ((0, VERM, "Co-coded CRS"), (39, CORAL, "ICANS only"), (73, TEAL, "Neither")):
        axB.add_patch(plt.Rectangle((sx, leg_y2), 5.0, 0.11, color=scol, clip_on=False))
        axB.text(sx + 6.5, leg_y2 + 0.055, slab, fontsize=6.2, va="center", ha="left")

    axB.set_xlim(0, 100)
    axB.set_ylim(-0.88, 2.18)
    axB.set_yticks([])
    axB.set_xticks([0, 25, 50, 75, 100])
    axB.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=6.4)
    axB.set_xlabel("Proportion of report-level fatal infections", fontsize=7.0)
    axB.set_title("Attribution audit (N = 3,325)", loc="left", fontsize=7.8, fontweight="bold")
    despine(axB, left=False)
    panel_letter(axB, "b", x=-0.06, y=1.04)

    # Panel C: Pan-cancer 10-axis x 7-endpoint toxicity landscape matrix
    axC = fig.add_subplot(gs[1, :])
    cols = [
        ("crs_pct", "CRS"),
        ("icans_pct", "Acute\nICANS"),
        ("inf_pct", "Severe\ninfection"),
        ("fatal_inf_pct", "Fatal inf.\n(report)"),
        ("rx_coded", "Fatal inf.\n(coded)"),
        ("dneuro_pct", "Delayed\nneuro."),
        ("spm_hem_pct", "Haem.\nSPM"),
    ]
    mat = np.zeros((len(order), len(cols)))
    for i, (k, _) in enumerate(order):
        r = axis_map[k]
        for j, (ck, _) in enumerate(cols):
            mat[i, j] = audit["by_axis"][k]["reaction_coded_fatal_inf_pct"] if ck == "rx_coded" else r[ck]

    norm_mat = np.zeros_like(mat)
    for j in range(mat.shape[1]):
        norm_mat[:, j] = mat[:, j] / max(mat[:, j].max(), 1.0)

    axC.imshow(norm_mat, aspect="auto", cmap=plt.cm.Blues, vmin=0.0, vmax=1.08)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt_col = "white" if norm_mat[i, j] > 0.75 else "black"
            axC.text(j, i, f"{mat[i, j]:.2f}%", ha="center", va="center", fontsize=6.3, color=txt_col)
    for xline in np.arange(-0.5, len(cols), 1):
        axC.axvline(xline, color="white", lw=0.8)
    for yline in np.arange(-0.5, len(order), 1):
        axC.axhline(yline, color="white", lw=0.8)
    axC.axhline(6.5, color="black", lw=0.9, ls="--")

    axC.set_xticks(np.arange(len(cols)))
    axC.set_xticklabels([lab for _, lab in cols], fontsize=6.6)
    axC.set_yticks(np.arange(len(order)))
    axC.set_yticklabels([lab for _, lab in order], fontsize=6.4)
    axC.tick_params(length=0)
    for sp in axC.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    axC.set_title(
        "Pan-cancer safety profile by target class (column-scaled shading; % of reports)",
        loc="left", fontsize=7.5, fontweight="bold",
    )
    panel_letter(axC, "c", x=-0.27, y=1.05)

    save_fig(fig, "Figure_1")


# ---------------------------------------------------------------------------
# FIGURE 2: Active-Comparator Forest, Solid-Tumour Dissociation & Null Uncertainty
# ---------------------------------------------------------------------------
def make_figure_2(master):
    u = master["endpoint_validity_upgrade"]
    C = u["contrasts"]
    cal = u["calibration_uncertainty"]

    rows = [
        ("MM: BCMA vs GPRC5D\nReaction-coded fatal inf.", "MM_BCMA_TCE_vs_GPRC5D__RX_FATAL_INF"),
        ("MM: BCMA vs GPRC5D\nReport-level fatal inf.", "MM_BCMA_TCE_vs_GPRC5D__FATAL_INF"),
        ("MM: BCMA TCE vs CAR T\nReaction-coded fatal inf.", "MM_BCMA_TCE_vs_BCMA_CART__RX_FATAL_INF"),
        ("MM: BCMA TCE vs CAR T\nReport-level fatal inf.", "MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF"),
        ("MM: BCMA TCE vs CAR T\nNo CRS/ICANS fatal inf.", "MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF_NO_CRS_ICANS"),
        ("B-NHL: CD20 vs CD19 CAR T\nReaction-coded fatal inf.", "BNHL_CD20_vs_CD19_CART__RX_FATAL_INF"),
        ("Pan-cancer: CAR T vs TCE\nHaematologic SPM", "PAN_CART_vs_TCE__SPM_HEM"),
        ("MM: Cilta-cel vs ide-cel\nDelayed neurotoxicity", "CILTA_vs_IDE__DELAYED_NEURO"),
    ]

    fig = plt.figure(figsize=(W_IN, 190.0 / 25.4))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.55, 0.92],
        width_ratios=[1.00, 1.05],
        left=0.25, right=0.97, top=0.94, bottom=0.12,
        hspace=0.44, wspace=0.46,
    )

    # Panel A: Forest plot spanning top width
    axA = fig.add_subplot(gs[0, :])
    estimators = [
        ("crude", "Crude ROR", NAVY, "o"),
        ("baseline_logit", "Baseline logistic aOR (no rescue drugs)", TEAL, "s"),
        ("mantel_haenszel_country_year_reporter", "Country-year-reporter MH OR", VERM, "D"),
        ("mantel_haenszel_indication_confirmed", "Indication-restricted MH OR", PURPLE, "^"),
    ]
    y_base = np.arange(len(rows))[::-1]
    offsets = [-0.24, -0.08, 0.08, 0.24]

    for i, (_lab, key) in enumerate(rows):
        y0 = y_base[i]
        if i % 2 == 1:
            axA.axhspan(y0 - 0.45, y0 + 0.45, color="#F4F6F8", zorder=0)
        for j, (field, _name, color, marker) in enumerate(estimators):
            block = C[key][field]
            if field == "crude":
                est, lo, hi = block["ror"], block["ci_lo"], block["ci_hi"]
            elif field == "baseline_logit":
                est, lo, hi = block["aOR"], block["ci_lo"], block["ci_hi"]
            else:
                est, lo, hi = block["mh_or"], block["ci_lo"], block["ci_hi"]
            yy = y0 + offsets[j]
            axA.plot([lo, hi], [yy, yy], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
            axA.plot(
                est, yy, marker=marker, color=color, markersize=4.1,
                markeredgecolor="black", markeredgewidth=0.3, zorder=3,
            )
        mh = C[key]["mantel_haenszel_country_year_reporter"]
        axA.text(
            18.5, y0,
            f"{mh['mh_or']:.2f} ({mh['ci_lo']:.2f}–{mh['ci_hi']:.2f})  [{mh['n_shared_strata']}]",
            va="center", ha="left", fontsize=6.4, color="black",
        )

    axA.text(18.5, len(rows) - 0.30, "MH OR (95% CI) [strata]", va="bottom", ha="left", fontsize=6.5, fontweight="bold")
    axA.axvline(1.0, color="black", lw=0.75, ls="--", zorder=1)
    axA.set_yticks(y_base)
    axA.set_yticklabels([lab for lab, _ in rows], fontsize=6.4)
    axA.set_xscale("log")
    axA.set_xlim(0.45, 75.0)
    axA.set_xticks([0.5, 1, 2, 4, 8, 16])
    axA.set_xticklabels(["0.5", "1", "2", "4", "8", "16"], fontsize=6.5)
    axA.set_xlabel("Odds ratio (log scale)", fontsize=7.0)
    axA.set_ylim(-0.58, len(rows) - 0.15)
    axA.set_title("Active-comparator contrasts across crude, baseline, and stratified estimators", loc="left", fontsize=7.8, fontweight="bold")
    handles = [
        plt.Line2D([0], [0], marker=m, color=c, lw=1.1, markersize=4.3, label=n)
        for _f, n, c, m in estimators
    ]
    axA.legend(handles=handles, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.40, -0.25), fontsize=6.3)
    despine(axA)
    panel_letter(axA, "a", x=-0.30, y=1.03)

    # Panel B (bottom-left): Solid-tumour dissociation
    axB = fig.add_subplot(gs[1, 0])
    s_rows = [
        ("CRS\n(43.7% vs 0.4%)", "SOLID_CD3_vs_AMIV__CRS"),
        ("Fatal infection\n(1.2% vs 1.2%)", "SOLID_CD3_vs_AMIV__FATAL_INF"),
    ]
    sy = np.array([1.0, 0.0])
    s_est = [
        ("crude", "Crude", NAVY, "o", -0.18),
        ("baseline_logit", "Baseline", TEAL, "s", 0.0),
        ("mantel_haenszel_country_year_reporter", "MH", VERM, "D", 0.18),
    ]
    for i, (_lab, key) in enumerate(s_rows):
        for field, _nm, col, mk, off in s_est:
            b = C[key][field]
            est = b["ror"] if field == "crude" else (b["aOR"] if field == "baseline_logit" else b["mh_or"])
            lo, hi = b["ci_lo"], b["ci_hi"]
            yy = sy[i] + off
            axB.plot([lo, hi], [yy, yy], color=col, lw=1.15)
            axB.plot(est, yy, marker=mk, color=col, markersize=4.3, markeredgecolor="black", markeredgewidth=0.3)
        mh = C[key]["mantel_haenszel_country_year_reporter"]
        if i == 0:
            axB.text(mh["mh_or"], sy[i] + 0.36, f"MH {mh['mh_or']:.1f}",
                     fontsize=6.2, color=VERM, va="bottom", ha="center", fontweight="bold")
        else:
            axB.text(4.8, sy[i] + 0.18, f"MH {mh['mh_or']:.2f}",
                     fontsize=6.2, color=VERM, va="center", ha="left", fontweight="bold")
    axB.axvline(1.0, color="black", lw=0.7, ls="--")
    axB.set_xscale("log")
    axB.set_xlim(0.35, 900)
    axB.set_xticks([0.5, 1, 5, 25, 100, 400])
    axB.set_xticklabels(["0.5", "1", "5", "25", "100", "400"], fontsize=6.4)
    axB.set_yticks(sy)
    axB.set_yticklabels([lab for lab, _ in s_rows], fontsize=6.5)
    axB.set_ylim(-0.55, 1.68)
    axB.set_xlabel("Odds ratio (log scale)", fontsize=7.0)
    axB.set_title("Solid-tumour CD3 TCE vs amivantamab", loc="left", fontsize=7.4, fontweight="bold")
    despine(axB)
    panel_letter(axB, "b", x=-0.42, y=1.06)

    # Panel C (bottom-right): Plug-in vs Bayesian posterior predictive P values (zero overlaps!)
    axC = fig.add_subplot(gs[1, 1])
    c_items = [
        ("BCMA vs GPRC5D\n(coded)", "MM_BCMA_TCE_vs_GPRC5D__RX_FATAL_INF"),
        ("BCMA vs GPRC5D\n(report)", "MM_BCMA_TCE_vs_GPRC5D__FATAL_INF"),
        ("BCMA vs CAR T\n(coded)", "MM_BCMA_TCE_vs_BCMA_CART__RX_FATAL_INF"),
        ("BCMA vs CAR T\n(report)", "MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF"),
    ]
    cy = np.arange(len(c_items))[::-1]
    plug_vals = []
    pred_vals = []
    for _lab, k in c_items:
        p_plug = cal[k]["plug_in_p_at_posterior_mean_mu_sigma0"]
        p_pred = cal[k]["posterior_predictive_two_sided_p"]
        plug_vals.append(-math.log10(p_plug))
        pred_vals.append(-math.log10(p_pred))

    axC.barh(cy - 0.16, plug_vals, height=0.30, color=LIGHT_SLATE, edgecolor="black", lw=0.4,
             label="Plug-in (heterogeneity fixed at 0)")
    axC.barh(cy + 0.16, pred_vals, height=0.30, color=NAVY, label="Posterior predictive (uncertainty integrated)")
    p05_x = -math.log10(0.05)
    axC.axvline(p05_x, color=VERM, lw=0.8, ls="--")
    axC.text(p05_x + 0.25, 3.68, "P = 0.05", fontsize=6.2, color=VERM, va="center", ha="left")
    for i, (_lab, k) in enumerate(c_items):
        pp = cal[k]["posterior_predictive_two_sided_p"]
        lbl = f"P = {pp:.3f}" if pp < 0.05 else f"P = {pp:.2f}"
        x_pos = pred_vals[i] + 0.28 if pred_vals[i] > p05_x else p05_x + 0.25
        axC.text(x_pos, cy[i] + 0.16, lbl, va="center", ha="left", fontsize=6.2, color=NAVY)
    axC.set_yticks(cy)
    axC.set_yticklabels([lab for lab, _ in c_items], fontsize=6.3)
    axC.set_xlim(0, max(22, math.ceil(max(plug_vals + pred_vals)) + 1))
    axC.set_ylim(-0.58, 3.92)
    axC.set_xticks([0, 5, 10, 15, 20])
    axC.set_xlabel("Empirical-null evidence (-log10 two-sided P)", fontsize=6.9)
    axC.set_title("Empirical-null calibration uncertainty", loc="left", fontsize=7.5, fontweight="bold")
    axC.legend(frameon=False, loc="upper center", ncol=1, bbox_to_anchor=(0.45, -0.24), fontsize=6.2)
    despine(axC)
    panel_letter(axC, "c", x=-0.38, y=1.06)

    save_fig(fig, "Figure_2")


# ---------------------------------------------------------------------------
# FIGURE 3: Temporal Onset, Co-Reaction Confounding & Missing-Date Bounds (2x2)
# ---------------------------------------------------------------------------
def _onset(df, mask):
    sub = df.loc[mask & (df["FATAL_SEVERE_INFECTION"] == 1) & (df["has_tto"] == 1), "tto_days"]
    return sub.to_numpy(dtype=float)


def make_figure_3(master, cohort):
    no_hyper = (cohort["CRS_HYPERINFLAM"] == 0) & (cohort["ICANS_ACUTE_NEURO"] == 0)
    bcma_tce = cohort["target_axis"] == "MM_BCMA_CD3"
    bcma_cart = cohort["target_axis"] == "MM_BCMA_CART"
    all_tce = cohort["modality"] == "CD3_TCE"
    all_cart = cohort["modality"] == "CAR_T"
    t = master["endpoint_validity_upgrade"]["timing"]

    fig = plt.figure(figsize=(W_IN, 154.0 / 25.4))
    gs = gridspec.GridSpec(
        2, 2,
        left=0.09, right=0.97, top=0.93, bottom=0.09,
        hspace=0.40, wspace=0.38,
    )

    def ecdf_plot(ax, x, color, label, ls="-", lw=1.45):
        xs = np.sort(x)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.step(xs, ys, where="post", color=color, lw=lw, ls=ls, label=label)

    # Panel A: MM BCMA all dated report-level fatal infections
    axA = fig.add_subplot(gs[0, 0])
    x1 = _onset(cohort, bcma_tce)
    x2 = _onset(cohort, bcma_cart)
    ecdf_plot(axA, x1, NAVY, f"BCMA engagers: 47 d (n={len(x1)}/512)")
    ecdf_plot(axA, x2, VERM, f"BCMA CAR T: 23 d (n={len(x2)}/390)")
    axA.axvline(47, color=NAVY, lw=0.7, ls=":")
    axA.axvline(23, color=VERM, lw=0.7, ls=":")
    axA.axhline(0.5, color="#AAAAAA", lw=0.55, ls=":")
    axA.text(355, 0.08, "Mann-Whitney P = 0.006", fontsize=6.4, ha="right", va="bottom")
    axA.set_xlim(0, 365)
    axA.set_ylim(0, 1.03)
    axA.set_xlabel("Days from product start to case date", fontsize=7.0)
    axA.set_ylabel("Cumulative proportion", fontsize=7.0)
    axA.set_title("Myeloma BCMA: all dated fatal infections", loc="left", fontsize=7.5, fontweight="bold")
    axA.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.16), fontsize=6.2)
    despine(axA)
    panel_letter(axA, "a", x=-0.16, y=1.05)

    # Panel B: MM BCMA excluding co-coded CRS/ICANS
    axB = fig.add_subplot(gs[0, 1])
    x1c = _onset(cohort, bcma_tce & no_hyper)
    x2c = _onset(cohort, bcma_cart & no_hyper)
    ecdf_plot(axB, x1c, NAVY, f"BCMA engagers: 69 d (n={len(x1c)}/348)")
    ecdf_plot(axB, x2c, VERM, f"BCMA CAR T: 71 d (n={len(x2c)}/203)")
    axB.axvline(69, color=NAVY, lw=0.7, ls=":")
    axB.axvline(71, color=VERM, lw=0.7, ls=":")
    axB.axhline(0.5, color="#AAAAAA", lw=0.55, ls=":")
    axB.text(355, 0.08, "Mann-Whitney P = 0.87", fontsize=6.4, ha="right", va="bottom")
    axB.set_xlim(0, 365)
    axB.set_ylim(0, 1.03)
    axB.set_xlabel("Days from product start to case date", fontsize=7.0)
    axB.set_ylabel("Cumulative proportion", fontsize=7.0)
    axB.set_title("Myeloma BCMA: no CRS or acute ICANS", loc="left", fontsize=7.5, fontweight="bold")
    axB.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.16), fontsize=6.2)
    despine(axB)
    panel_letter(axB, "b", x=-0.16, y=1.05)

    # Panel C: Pan-cancer CD3 TCE vs CAR T
    axC = fig.add_subplot(gs[1, 0])
    p1 = _onset(cohort, all_tce)
    p2 = _onset(cohort, all_cart)
    p1c = _onset(cohort, all_tce & no_hyper)
    p2c = _onset(cohort, all_cart & no_hyper)
    ecdf_plot(axC, p1, BLUE, "All CD3 TCE (all): 35 d", ls="--", lw=1.0)
    ecdf_plot(axC, p2, CORAL, "All CAR T (all): 7 d (P < 0.001)", ls="--", lw=1.0)
    ecdf_plot(axC, p1c, NAVY, "CD3 TCE (no CRS/ICANS): 56 d", ls="-", lw=1.45)
    ecdf_plot(axC, p2c, VERM, "CAR T (no CRS/ICANS): 58 d (P = 0.73)", ls="-", lw=1.45)
    axC.axhline(0.5, color="#AAAAAA", lw=0.55, ls=":")
    axC.set_xlim(0, 365)
    axC.set_ylim(0, 1.03)
    axC.set_xlabel("Days from product start to case date", fontsize=7.0)
    axC.set_ylabel("Cumulative proportion", fontsize=7.0)
    axC.set_title("Pan-cancer timing with and without CRS/ICANS", loc="left", fontsize=7.5, fontweight="bold")
    axC.legend(frameon=False, loc="lower right", fontsize=6.2)
    despine(axC)
    panel_letter(axC, "c", x=-0.16, y=1.05)

    # Panel D: Missing-date tipping-point bounds for MM BCMA TCE vs BCMA CAR T
    axD = fig.add_subplot(gs[1, 1])
    brows = [
        ("Complete case\n(report-level)", t["MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection"]["complete_case"]),
        ("Complete case\n(reaction-coded)", t["MM_BCMA_TCE_vs_BCMA_CART_reaction_coded_fatal_infection"]["complete_case"]),
        ("No CRS/ICANS\n(complete case)", t["MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection_without_crs_icans"]["complete_case"]),
        ("Missing: TCE 7 d\nvs CAR T 180 d", t["MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection"]["missing_set_to_day7_vs_day180"]),
        ("Missing: TCE 180 d\nvs CAR T 7 d", t["MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection"]["missing_set_to_day180_vs_day7"]),
    ]
    by = np.arange(len(brows))[::-1]
    for i, (_lab, blk) in enumerate(brows):
        m1, m2 = blk["med1"], blk["med2"]
        # Separate close markers within the same categorical row. Keep exact days on x.
        dy = 0.15 if abs(m1 - m2) < 8 else 0
        axD.plot([m2, m1], [by[i] - dy, by[i] + dy], color="#9EA7B0", lw=1.2, zorder=1)
        axD.scatter([m1], [by[i] + dy], s=34, color=NAVY, edgecolor="black", linewidth=0.3, zorder=3,
                    label="BCMA engagers" if i == 0 else None)
        axD.scatter([m2], [by[i] - dy], s=34, color=VERM, marker="s", edgecolor="black", linewidth=0.3, zorder=3,
                    label="BCMA CAR T cells" if i == 0 else None)
        if abs(m1 - m2) < 8:
            axD.text(m1 - 8, by[i] + dy, f"{m1:.0f} d", color=NAVY, fontsize=6.2, ha="right", va="center")
            axD.text(m2 + 8, by[i] - dy, f"{m2:.0f} d", color=VERM, fontsize=6.2, ha="left", va="center")
        elif i >= 3:
            # Put side labels cleanly left/right of the endpoints (zero vertical collision!)
            if m1 < m2:
                axD.text(m1 - 8, by[i], f"{m1:.0f} d", color=NAVY, fontsize=6.2, ha="right", va="center")
                axD.text(m2 + 8, by[i], f"{m2:.0f} d", color=VERM, fontsize=6.2, ha="left", va="center")
            else:
                axD.text(m2 - 8, by[i], f"{m2:.0f} d", color=VERM, fontsize=6.2, ha="right", va="center")
                axD.text(m1 + 8, by[i], f"{m1:.0f} d", color=NAVY, fontsize=6.2, ha="left", va="center")
        else:
            axD.text(m1 + 8, by[i], f"{m1:.0f} d", color=NAVY, fontsize=6.2, ha="left", va="center")
            axD.text(m2 - 8, by[i], f"{m2:.0f} d", color=VERM, fontsize=6.2, ha="right", va="center")

    axD.set_yticks(by)
    axD.set_yticklabels([lab for lab, _ in brows], fontsize=6.2)
    axD.set_xlim(-32, 232)
    axD.set_xticks([0, 60, 120, 180])
    axD.set_ylim(-0.62, len(brows) - 0.35)
    axD.set_xlabel("Median days to case date", fontsize=7.0)
    axD.set_title("Missing-onset tipping-point bounds (BCMA)", loc="left", fontsize=7.5, fontweight="bold")
    axD.legend(frameon=False, loc="upper right", fontsize=6.2)
    despine(axD)
    panel_letter(axD, "d", x=-0.36, y=1.05)

    save_fig(fig, "Figure_3")


# ---------------------------------------------------------------------------
# FIGURE 4: Multiverse Audit & Reporting-Regime Confounding Mechanism (A, B, C)
# ---------------------------------------------------------------------------
def make_figure_4(master):
    mv = master["multiverse_28specs"]
    mva = master["endpoint_validity_upgrade"]["multiverse_specification_audit"]
    reg = master["endpoint_validity_upgrade"]["reporting_regime_breakdown"]

    fig = plt.figure(figsize=(W_IN, 174.0 / 25.4))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.15, 1.0],
        width_ratios=[1.05, 1.0],
        left=0.24, right=0.97, top=0.94, bottom=0.13,
        hspace=0.46, wspace=0.36,
    )

    # Panel A: Audited multiverse sensitivity curve
    axA = fig.add_subplot(gs[0, :])
    rows = [
        ("MM_BCMA_TCE_vs_GPRC5D_TCE__FATAL_INF", "MM: BCMA vs GPRC5D\nFatal infection"),
        ("MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF", "MM: BCMA TCE vs CAR T\nFatal infection"),
        ("BNHL_CD20_TCE_vs_CD19_CART__FATAL_INF", "B-NHL: CD20 vs CD19 CAR T\nFatal infection"),
        ("PAN_CART_vs_CD3_TCE__SPM_HEM_TCELL", "Pan-cancer: CAR T vs TCE\nHaematologic SPM"),
        ("SOLID_CD3_TCE_vs_AMIV_MONO__CRS", "Solid: CD3 TCE vs amiv.\nCytokine release"),
    ]
    y = np.arange(len(rows))[::-1]
    rng = np.random.default_rng(18)
    for i, (key, _lab) in enumerate(rows):
        if i % 2 == 1:
            axA.axhspan(y[i] - 0.45, y[i] + 0.45, color="#F4F6F8", zorder=0)
        excl_specs = {e["spec"] for e in mva[key]["excluded"]}
        specs = [s for s in mv[key]["specs"] if s.get("or") and s["spec"] not in excl_specs]
        ors = np.array([s["or"] for s in specs], dtype=float)
        sig = np.array([(s.get("p") or 1.0) < 0.05 for s in specs])
        jitter = rng.uniform(-0.15, 0.15, size=len(ors))
        axA.scatter(ors[~sig], np.full((~sig).sum(), y[i]) + jitter[~sig], s=18,
                    facecolors="white", edgecolors=SLATE, linewidths=0.6, zorder=3)
        axA.scatter(ors[sig], np.full(sig.sum(), y[i]) + jitter[sig], s=18,
                    color=NAVY, alpha=0.88, zorder=3)
        primary = next(s for s in specs if str(s["spec"]).startswith("S01"))
        axA.scatter([primary["or"]], [y[i]], s=36, marker="D", color=VERM, edgecolor="black", lw=0.4, zorder=4)
        a = mva[key]
        note = (
            f"{a['n_same_direction']}/{a['n_evaluable']} (med {a['median_or']:.2f})"
            if a["median_or"] < 20
            else f"{a['n_same_direction']}/{a['n_evaluable']} (med {a['median_or']:.0f})"
        )
        axA.text(1250, y[i], note, va="center", ha="left", fontsize=6.4, color="black")

    axA.text(1250, len(rows) - 0.35, "Concordant / eval. (med OR)", va="bottom", ha="left", fontsize=6.4, fontweight="bold")
    axA.axvline(1.0, color="black", lw=0.75, ls="--", zorder=1)
    axA.set_yticks(y)
    axA.set_yticklabels([lab for _k, lab in rows], fontsize=6.4)
    axA.set_xscale("log")
    axA.set_xlim(0.45, 16000)
    axA.set_xticks([0.5, 1, 2, 5, 10, 50, 200, 600])
    axA.set_xticklabels(["0.5", "1", "2", "5", "10", "50", "200", "600"], fontsize=6.4)
    axA.set_xlabel("Odds ratio across evaluable sensitivity specifications (log scale)", fontsize=7.0)
    axA.set_ylim(-0.6, len(rows) - 0.15)
    axA.set_title("Audited 28-specification multiverse sensitivity analysis (excluded non-applicable/0-event rows)", loc="left", fontsize=7.5, fontweight="bold")
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=NAVY, markeredgecolor=NAVY, markersize=4.5, label="Evaluable spec (P < 0.05)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=SLATE, markersize=4.5, label="Evaluable spec (P \u2265 0.05)"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=VERM, markeredgecolor="black", markersize=4.8, label="Primary specification (S01)"),
    ]
    axA.legend(handles=handles, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.45, -0.28), fontsize=6.2)
    despine(axA)
    panel_letter(axA, "a", x=-0.30, y=1.04)

    # Panel B (bottom-left): Reporting-regime composition
    axB = fig.add_subplot(gs[1, 0])
    b_axes = [
        ("MM_BCMA_CD3", "MM BCMA TCE"),
        ("MM_GPRC5D_CD3", "MM GPRC5D TCE"),
        ("MM_BCMA_CART", "MM BCMA CAR T"),
        ("BNHL_CD20_CD3", "B-NHL CD20 TCE"),
        ("BNHL_CD19_CART", "B-NHL CD19 CAR T"),
    ]
    by = np.arange(len(b_axes))[::-1]
    reg_cols = [
        ("US_HCP", "US HCP", NAVY),
        ("US_NonHCP", "US, no HCP recorded", GOLD),
        ("NonUS_HCP", "Other/unknown, HCP", TEAL),
        ("NonUS_NonHCP", "Other/unknown, no HCP recorded", LIGHT_SLATE),
    ]
    for i, (axk, _lab) in enumerate(b_axes):
        left = 0.0
        for rk, rlab, rcol in reg_cols:
            pct = reg[axk]["regimes"][rk]["share_of_axis_pct"]
            axB.barh(by[i], pct, left=left, height=0.56, color=rcol, edgecolor="white", lw=0.5,
                     label=rlab if i == 0 else None)
            if pct >= 14.0:
                tcol = "white" if rcol in (NAVY, TEAL) else "black"
                axB.text(left + pct / 2.0, by[i], f"{pct:.0f}%", ha="center", va="center", fontsize=6.2, color=tcol)
            left += pct
    axB.set_yticks(by)
    axB.set_yticklabels([lab for _, lab in b_axes], fontsize=6.4)
    axB.set_xlim(0, 100)
    axB.set_xticks([0, 25, 50, 75, 100])
    axB.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=6.4)
    axB.set_xlabel("Share of axis reports by geography and reporter", fontsize=6.9)
    axB.set_title("Reporting-regime composition", loc="left", fontsize=7.5, fontweight="bold")
    axB.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.48, -0.23), fontsize=6.2)
    despine(axB)
    panel_letter(axB, "b", x=-0.38, y=1.06)

    # Panel C (bottom-right): Stratified fatal-infection share inside US HCP vs Non-US HCP
    axC = fig.add_subplot(gs[1, 1])
    c_axes = [
        ("MM_BCMA_CD3", "BCMA TCE", NAVY),
        ("MM_GPRC5D_CD3", "GPRC5D TCE", TEAL),
        ("MM_BCMA_CART", "BCMA CAR T", VERM),
    ]
    x = np.arange(2)
    w = 0.24
    for j, (axk, lab, col) in enumerate(c_axes):
        v_us = reg[axk]["regimes"]["US_HCP"]["legacy_fatal_inf_pct"]
        v_non = reg[axk]["regimes"]["NonUS_HCP"]["legacy_fatal_inf_pct"]
        pos = x + (j - 1) * w
        axC.bar(pos, [v_us, v_non], width=w * 0.92, color=col, label=lab)
        for px, pv in zip(pos, [v_us, v_non]):
            axC.text(px, pv + 0.35, f"{pv:.1f}%", ha="center", va="bottom", fontsize=6.2, color=col, fontweight="bold")
    axC.set_xticks(x)
    axC.set_xticklabels(["US HCP reports", "Other/unknown, HCP"], fontsize=6.6)
    axC.set_ylim(0, 16.5)
    axC.set_ylabel("Report-level fatal infection (%)", fontsize=6.9)
    axC.set_title("Myeloma fatal infection inside HCP strata", loc="left", fontsize=7.5, fontweight="bold")
    axC.legend(frameon=False, loc="upper left", fontsize=6.2)
    despine(axC)
    panel_letter(axC, "c", x=-0.24, y=1.06)

    save_fig(fig, "Figure_4")


# ---------------------------------------------------------------------------
# FIGURE 5: External Prescribing-Label & Audited Trial Denominator Benchmarks
# ---------------------------------------------------------------------------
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


def make_figure_5(master):
    uspi = pd.DataFrame(master["uspi_17products_benchmark"])
    arms = pd.DataFrame(master["endpoint_validity_upgrade"]["trial_arm_audit"]["per_drug_largest_arm"])
    corr = master["endpoint_validity_upgrade"]["trial_arm_audit"]["correlation"]
    u17 = master["trial_denominator_calibration_stats"]["uspi_17_products"]
    rho = u17["spearman_uspi_crs_vs_faers_crs_rho"]
    rho_p = u17["spearman_uspi_crs_vs_faers_crs_p"]

    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 112.0 / 25.4))

    # Panel A: 17 FDA prescribing labels (CRS) — zero overlapping labels!
    ax = axes[0]
    for modality, color, mk, lab in (
        ("CD3_TCE", NAVY, "o", "CD3 engagers (n = 10)"),
        ("CAR_T", VERM, "s", "CAR T cells (n = 6)"),
        ("NEG_CTRL_BSAB", SLATE, "^", "Amivantamab mono (n = 1)"),
    ):
        sub = uspi[uspi["modality"] == modality]
        ax.scatter(sub["uspi_crs_any_pct"], sub["faers_crs_pct"], s=32, color=color, marker=mk,
                   edgecolor="black", lw=0.35, label=lab, zorder=3)
    coef = np.polyfit(uspi["uspi_crs_any_pct"], uspi["faers_crs_pct"], 1)
    xs = np.linspace(0, 96, 100)
    ax.plot(xs, np.polyval(coef, xs), color="#9AA5B1", lw=0.9, ls="--", zorder=1)

    # Exact calibrated text positions (tx, ty, ha) with subtle pointer when offset > 5
    pos_a = {
        "idecabtagene vicleucel": (86, 64.5, "right"),
        "axicabtagene ciloleucel": (86, 54.0, "right"),
        "brexucabtagene autoleucel": (93, 41.5, "center"),
        "tisagenlecleucel": (72, 46.8, "right"),
        "lisocabtagene maraleucel": (52, 43.2, "right"),
        "tarlatamab": (57, 52.4, "left"),
        "glofitamab": (74, 37.8, "left"),
        "epcoritamab": (48, 35.6, "right"),
        "mosunetuzumab": (36, 32.0, "right"),
        "teclistamab": (61, 27.6, "right"),
        "talquetamab": (79, 28.0, "left"),
        "tebentafusp": (80, 21.6, "left"),
        "elranatamab": (61, 14.5, "left"),
        "linvoseltamab": (43, 21.8, "right"),
        "ciltacabtagene autoleucel": (84, 10.5, "center"),
        "blinatumomab": (18, 9.2, "left"),
        "amivantamab": (4, 2.2, "left"),
    }
    for _, row in uspi.iterrows():
        d = row["drug"]
        px, py = row["uspi_crs_any_pct"], row["faers_crs_pct"]
        tx, ty, ha = pos_a[d]
        ax.annotate(
            SHORT_NAMES[d],
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.2,
            ha=ha,
            va="center",
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25},
            arrowprops={"arrowstyle": "-", "color": "#B0B8C0", "lw": 0.45, "shrinkA": 1.5, "shrinkB": 3.5},
        )

    ax.set_xlabel("FDA label: any-grade CRS incidence (%)", fontsize=7.0)
    ax.set_ylabel("FAERS: CRS reporting share (%)", fontsize=7.0)
    ax.set_xlim(-5, 108)
    ax.set_ylim(-4, 70)
    ax.set_title("Prescribing labels (17 products, N = 4,549)", loc="left", fontsize=7.5, fontweight="bold")
    ax.text(1, 65.5, f"Spearman rho = {rho:.2f} (P = {rho_p:.3f})", fontsize=6.4, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=6.2, bbox_to_anchor=(1.02, 0.0))
    despine(ax)
    panel_letter(ax, "a", x=-0.16, y=1.05)

    # Panel B: 10 audited ClinicalTrials.gov single experimental arms
    ax = axes[1]
    tce_drugs = {"elranatamab", "epcoritamab", "blinatumomab", "tebentafusp"}
    cart_drugs = {
        "axicabtagene ciloleucel", "brexucabtagene autoleucel", "ciltacabtagene autoleucel",
        "idecabtagene vicleucel", "lisocabtagene maraleucel", "tisagenlecleucel",
    }
    for col, mk, lab, dset in (
        (NAVY, "o", "CD3 engagers (n = 4)", tce_drugs),
        (VERM, "s", "CAR T cells (n = 6)", cart_drugs),
    ):
        sub = arms[arms["drug"].isin(dset)]
        ax.scatter(sub["max_single_infection_term_per_100"], sub["faers_inf_pct"], s=34, color=col,
                   marker=mk, edgecolor="black", lw=0.35, label=lab, zorder=3)
    coef2 = np.polyfit(arms["max_single_infection_term_per_100"], arms["faers_inf_pct"], 1)
    xs2 = np.linspace(0, 20, 100)
    ax.plot(xs2, np.polyval(coef2, xs2), color="#9AA5B1", lw=0.9, ls="--", zorder=1)

    pos_b = {
        "epcoritamab": (18.4, 37.3, "center"),
        "elranatamab": (12.2, 31.0, "center"),
        "tisagenlecleucel": (8.6, 24.4, "left"),
        "lisocabtagene maraleucel": (2.6, 20.0, "left"),
        "axicabtagene ciloleucel": (10.3, 18.0, "left"),
        "blinatumomab": (5.3, 10.4, "right"),
        "brexucabtagene autoleucel": (17.5, 11.8, "center"),
        "ciltacabtagene autoleucel": (6.6, 10.6, "left"),
        "idecabtagene vicleucel": (11.8, 9.2, "left"),
        "tebentafusp": (1.2, 6.4, "left"),
    }
    for _, row in arms.iterrows():
        d = row["drug"]
        px, py = row["max_single_infection_term_per_100"], row["faers_inf_pct"]
        tx, ty, ha = pos_b[d]
        ax.annotate(
            SHORT_NAMES[d],
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.2,
            ha=ha,
            va="center",
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25},
            arrowprops={"arrowstyle": "-", "color": "#B0B8C0", "lw": 0.45, "shrinkA": 1.5, "shrinkB": 3.5},
        )

    ax.set_xlabel("Most frequent serious infection term (% affected)", fontsize=7.0)
    ax.set_ylabel("FAERS: severe infection reporting share (%)", fontsize=7.0)
    ax.set_xlim(-1.0, 22.0)
    ax.set_ylim(0, 43)
    ax.set_title("Audited trial arms (10 products, N = 1,661)", loc="left", fontsize=7.5, fontweight="bold")
    ax.text(
        0.0, 40.6,
        f"Pearson r = {corr['pearson_max_term_vs_faers_inf_r']:.3f} (P = {corr['pearson_max_term_vs_faers_inf_p']:.3f})\n"
        f"Spearman rho = {corr['spearman_max_term_vs_faers_inf_rho']:.2f} (P = {corr['spearman_max_term_vs_faers_inf_p']:.2f})",
        fontsize=6.3, va="top", ha="left",
    )
    ax.legend(frameon=False, loc="lower right", fontsize=6.2)
    despine(ax)
    panel_letter(ax, "b", x=-0.16, y=1.05)

    fig.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.14, wspace=0.28)
    save_fig(fig, "Figure_5")


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURES S1 & S2
# ---------------------------------------------------------------------------
def make_supplements(master):
    # Figure S1: Three-window mutually exclusive fatal-cause shares in dated reports
    ws = master["three_window_fatal_shift"]
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 108.0 / 25.4), sharey=True)
    causes = [
        ("Fatal Infection", "Fatal infection", NAVY),
        ("Acute CRS/ICANS/IEC-HS", "Acute CRS/ICANS/IEC-HS", VERM),
        ("Second Primary Malignancy", "Second primary malignancy", PURPLE),
        ("Cytopenia/ICAHT", "Cytopenia / ICAHT", GOLD),
        ("Delayed Neuro/MNT", "Delayed neuro. / MNT", TEAL),
        ("Other", "Other / progression co-reported", LIGHT_SLATE),
    ]
    win_keys = [("le30d", "\u2264 30 d"), ("31_180d", "31\u2013180 d"), ("gt180d", "> 180 d")]

    for ax, axk, title, letter in (
        (axes[0], "MM_BCMA_CD3", "MM: BCMA CD3 engagers", "a"),
        (axes[1], "MM_BCMA_CART", "MM: BCMA CAR T cells", "b"),
    ):
        wdata = ws[axk]["windows"]
        x = np.arange(len(win_keys))
        bottoms = np.zeros(len(win_keys))
        for ckey, clab, ccol in causes:
            vals = []
            for wk, _wl in win_keys:
                dist = wdata[wk]["primary_cause_dist"]
                if ckey == "Other":
                    v = dist.get("Other Organ/Unspecified", 0.0) + dist.get("Progression Co-Reported", 0.0)
                else:
                    v = dist.get(ckey, 0.0)
                n = wdata[wk]["n_fatal"]
                vals.append(100 * round(n * v / 100) / n)
            vals = np.array(vals)
            ax.bar(x, vals, bottom=bottoms, width=0.58, color=ccol, edgecolor="white", lw=0.5, label=clab)
            for xi, v, b in zip(x, vals, bottoms):
                if v >= 10.0:
                    tcol = "white" if ccol in (NAVY, VERM, PURPLE, TEAL) else "black"
                    ax.text(xi, b + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=6.3, color=tcol, fontweight="bold")
            bottoms += vals
        xlabels = [f"{wl}\n(n = {wdata[wk]['n_fatal']})" for wk, wl in win_keys]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=6.5)
        ax.set_ylim(0, 104)
        ax.set_title(title, loc="left", fontsize=7.6, fontweight="bold")
        despine(ax)
        panel_letter(ax, letter, x=-0.12, y=1.05)

    axes[0].set_ylabel("Share of dated fatal reports (%)", fontsize=7.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.53, 0.01), fontsize=6.3)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.87, bottom=0.24, wspace=0.16)
    save_fig(fig, "Figure_S1")

    # Figure S2: Sentence-verified USPI Grade 3-4 / serious infection % vs FAERS severe infection %
    uspi = pd.DataFrame(master["uspi_17products_benchmark"])
    unver = set(master["endpoint_validity_upgrade"]["uspi_sentence_audit"]["products_lacking_sentence_level_infection_percentage"])
    info = master["endpoint_validity_upgrade"]["uspi_sentence_audit"]["spearman_g3inf_sentence_verified_subset"]

    fig, ax = plt.subplots(figsize=(W_IN, 108.0 / 25.4))
    use = uspi[~uspi["drug"].isin(unver)]
    drop = uspi[uspi["drug"].isin(unver)]
    ax.scatter(use["uspi_g34_or_serious_inf_pct"], use["faers_inf_pct"], s=12, color=NAVY,
               edgecolor="black", lw=0.35, label="Sentence-verified label percentage (n = 16)", zorder=3)
    if len(drop):
        ax.scatter(drop["uspi_g34_or_serious_inf_pct"], drop["faers_inf_pct"], s=12, facecolors="white",
                   edgecolors=VERM, lw=0.7, label="Excluded: not recovered beside infection sentence (tebentafusp)", zorder=3)

    pos_s2 = {
        "elranatamab": (31.0, 36.8, "center"),
        "epcoritamab": (16.2, 35.8, "left"),
        "teclistamab": (35.8, 32.2, "left"),
        "mosunetuzumab": (15.0, 27.6, "left"),
        "glofitamab": (9.2, 22.2, "right"),
        "tisagenlecleucel": (33.8, 24.0, "left"),
        "lisocabtagene maraleucel": (11.2, 19.3, "right"),
        "axicabtagene ciloleucel": (17.8, 17.8, "left"),
        "blinatumomab": (25.8, 17.2, "left"),
        "linvoseltamab": (38.0, 17.6, "center"),
        "brexucabtagene autoleucel": (33.2, 12.2, "center"),
        "talquetamab": (16.2, 12.3, "right"),
        "ciltacabtagene autoleucel": (24.6, 11.4, "left"),
        "idecabtagene vicleucel": (20.8, 9.4, "center"),
        "tarlatamab": (14.8, 5.8, "left"),
        "amivantamab": (3.2, 7.2, "left"),
        "tebentafusp": (2.6, 2.2, "left"),
    }
    for _, row in uspi.iterrows():
        d = row["drug"]
        px, py = row["uspi_g34_or_serious_inf_pct"], row["faers_inf_pct"]
        tx, ty, ha = pos_s2[d]
        ax.annotate(
            SHORT_NAMES[d],
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.3,
            ha=ha,
            va="center",
            color=VERM if d in unver else "black",
            arrowprops={"arrowstyle": "-", "color": "#B0B8C0", "lw": 0.45, "shrinkA": 1.5, "shrinkB": 3.5},
        )

    ax.set_xlabel("FDA prescribing label: Grade 3\u20134 or serious infection (%)", fontsize=7.2)
    ax.set_ylabel("FAERS: severe infection reporting share (%)", fontsize=7.2)
    ax.set_xlim(-1.0, 44.0)
    ax.set_ylim(0, 41.0)
    ax.text(0.5, 38.2, f"Sentence-verified subset (n = 16): Spearman rho = {info['rho']:.2f}, P = {info['p']:.2f}",
            fontsize=6.8, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=6.4)
    ax.set_title("Prescribing-label infection percentages versus FAERS severe-infection reporting shares", loc="left", fontsize=7.8, fontweight="bold")
    despine(ax)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.14)
    save_fig(fig, "Figure_S2")


def main():
    master, cohort = load()
    make_figure_1(master)
    make_figure_2(master)
    make_figure_3(master, cohort)
    make_figure_4(master)
    make_figure_5(master)
    make_supplements(master)
    print("All publication-grade multi-panel figures regenerated and synced.")


if __name__ == "__main__":
    main()
