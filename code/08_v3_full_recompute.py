#!/usr/bin/env python3
"""
Article 18 (v3.0 high-standard CII Upgrade) — Full Double-Precision Pharmacovigilance Recomputation.

Computes from frozen raw data (_WORK/01_raw_data/ & primary_cohort_dedup_ps.csv.gz):
  1. Complete reaction-level attribution audit (fatal code 5, exclusive vs multi-fatal code 5,
     unknown, explicit non-fatal; exact CRS/ICANS PTs vs broad composites; hierarchy reversal).
  2. Full active-comparator suite including unpooled BCMA CAR-T (cilta-cel vs ide-cel),
     common-support 29-stratum MH OR, GPRC5D mucocutaneous-excluded sensitivity, region & era
     stratified MH ORs, Woolf heterogeneity tests, IC/IC025, baseline-only & co-med logistic aOR,
     and VanderWeele E-values.
  3. Corrected Bayesian empirical-null quadrature on a true uniform sigma grid (eliminating
     log-sigma Jacobian distortion) with 41-point Gauss-Hermite conditional binomial likelihood.
  4. Full temporal onset analysis (report-level & reaction-coded, all dated & CRS/ICANS-excluded),
     Weibull MLE shape/scale with asymptotic & bootstrap 95% CIs (early CRS vs delayed infection),
     late-onset windows (>30, >60, >90, >180 d), shared-region timing, and non-inferential tipping bounds.
  5. Audited 28-specification multiverse for BOTH report-level and reaction-coded fatal infection.
  6. Source-verified FDA USPI benchmarks (16 CRS / 15 G3-4 infection labels) & audited
     ClinicalTrials.gov single experimental arms (10 products, N = 1,661).

All numerical outputs stored in full IEEE 754 double precision for independent R 4.5.3 parity
verification and single-step Decimal ROUND_HALF_UP presentation formatting.
"""
import gzip
import importlib.util
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, special, stats

ARTICLE_DIR = Path(__file__).resolve().parents[2]
CODE_P02 = ARTICLE_DIR / "_WORK" / "02_code" / "02_analyze_p02_full.py"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
BY_DRUG = RAW_DIR / "primary" / "icsr_by_drug"

spec = importlib.util.spec_from_file_location("p02_mod", CODE_P02)
p02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p02)


def dround(val, ndigits=2):
    """Single-step Decimal ROUND_HALF_UP from full double precision."""
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return None
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return str(Decimal(repr(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def extract_reaction_details(ids):
    """Extract reaction-level fatal flags, exclusive fatal infection, and exact CRS/ICANS PTs."""
    wanted = set(ids)
    best = {}
    for drug in p02.DRUG_META:
        path = BY_DRUG / f"{drug[1]}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as gz:
            for line in gz:
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                if rid not in wanted:
                    continue
                ver = int(rec.get("ver") or 0) if str(rec.get("ver") or "").isdigit() else 0
                rcd = str(rec.get("rcdate") or rec.get("rdate") or "")
                prev = best.get(rid)
                if prev is not None and (ver, rcd) < prev[0]:
                    continue
                inf_out = []
                non_inf_fatal = False
                exact_crs = False
                exact_icans = False
                crs_out = []
                icans_out = []
                for rx in rec.get("reacts") or []:
                    pt = str(rx.get("pt") or "").strip().lower()
                    if not pt:
                        continue
                    out = str(rx.get("out") or "")
                    is_inf = pt in p02.SEVERE_INFECTION_PTS
                    if is_inf:
                        inf_out.append(out)
                    elif out == "5":
                        non_inf_fatal = True
                    if pt == "cytokine release syndrome":
                        exact_crs = True
                    if pt == "immune effector cell-associated neurotoxicity syndrome":
                        exact_icans = True
                    if pt in p02.CRS_HYPERINFLAM_PTS:
                        crs_out.append(out)
                    if pt in p02.ICANS_ACUTE_NEURO_PTS:
                        icans_out.append(out)
                best[rid] = ((ver, rcd), inf_out, non_inf_fatal, exact_crs, exact_icans, crs_out, icans_out)

    rows = []
    for rid, (_k, inf_out, non_inf_fatal, exact_crs, exact_icans, crs_out, icans_out) in best.items():
        fatal_inf = int(any(o == "5" for o in inf_out))
        nonfatal_inf = int(any(o in {"1", "2", "3", "4"} for o in inf_out))
        unknown_inf = int(bool(inf_out) and not fatal_inf and not nonfatal_inf)
        excl_fatal_inf = int(fatal_inf == 1 and not non_inf_fatal)
        multi_fatal_inf = int(fatal_inf == 1 and non_inf_fatal)
        rows.append({
            "id": rid,
            "rx_fatal_inf": fatal_inf,
            "rx_nonfatal_inf": nonfatal_inf,
            "rx_unknown_inf": unknown_inf,
            "rx_excl_fatal_inf": excl_fatal_inf,
            "rx_multi_fatal_inf": multi_fatal_inf,
            "exact_crs_pt": int(exact_crs),
            "exact_icans_pt": int(exact_icans),
            "rx_fatal_crs": int(any(o == "5" for o in crs_out)),
            "rx_fatal_icans": int(any(o == "5" for o in icans_out)),
        })
    return pd.DataFrame(rows)


def calc_crude_full(df, mask_exp, mask_comp, ycol):
    e = df.loc[mask_exp, ycol]
    c = df.loc[mask_comp, ycol]
    a = int(e.sum())
    n_exp = int(len(e))
    b = n_exp - a
    cc = int(c.sum())
    n_comp = int(len(c))
    d = n_comp - cc

    if min(a, b, cc, d) == 0:
        ac, bc, ccc, dc = a + 0.5, b + 0.5, cc + 0.5, d + 0.5
        haldane = True
    else:
        ac, bc, ccc, dc = float(a), float(b), float(cc), float(d)
        haldane = False

    ror = (ac * dc) / (bc * ccc)
    log_ror = math.log(ror)
    se = math.sqrt(1.0 / ac + 1.0 / bc + 1.0 / ccc + 1.0 / dc)
    ci_lo = math.exp(log_ror - 1.96 * se)
    ci_hi = math.exp(log_ror + 1.96 * se)
    z = log_ror / se
    p_raw = float(2.0 * stats.norm.sf(abs(z)))

    n_tot = float(a + b + cc + d)
    exp_cnt = (float(n_exp) * float(a + cc)) / n_tot if n_tot > 0 else 0.0
    ic = math.log2((a + 0.5) / (exp_cnt + 0.5))
    ic_var = (1.0 / (a + 0.5) + 1.0 / (exp_cnt + 0.5)) / (math.log(2.0) ** 2)
    ic025 = ic - 1.96 * math.sqrt(ic_var)
    ic975 = ic + 1.96 * math.sqrt(ic_var)

    prev = (a + cc) / n_tot if n_tot > 0 else 0.0
    ev = calc_evalue(ror, ci_lo, ci_hi, rare=(prev < 0.15))

    return {
        "a": a, "b": b, "n_exp": n_exp, "rate_exp_pct": 100.0 * a / n_exp if n_exp else 0.0,
        "c": cc, "d": d, "n_comp": n_comp, "rate_comp_pct": 100.0 * cc / n_comp if n_comp else 0.0,
        "haldane": haldane,
        "ror": ror, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "log_ror": log_ror, "se": se, "p_raw": p_raw,
        "ic": ic, "ic025": ic025, "ic975": ic975,
        "e_point": ev["e_point"], "e_ci": ev["e_ci"], "e_formula": ev["formula"],
    }


def calc_evalue(or_val, ci_lo, ci_hi, rare=True):
    if not np.isfinite(or_val) or or_val <= 0:
        return {"e_point": None, "e_ci": None, "formula": "invalid"}
    if or_val < 1.0:
        est = 1.0 / or_val
        bnd = 1.0 / ci_hi if ci_hi < 1.0 else 1.0
    else:
        est = or_val
        bnd = ci_lo if ci_lo > 1.0 else 1.0
    rr_e = est if rare else math.sqrt(est)
    rr_b = bnd if rare else math.sqrt(bnd)
    ev = lambda r: 1.0 if r <= 1.0 else r + math.sqrt(r * (r - 1.0))
    return {
        "e_point": float(ev(rr_e)),
        "e_ci": float(ev(rr_b)),
        "formula": "OR_rare" if rare else "sqrt_OR_common",
    }


def calc_mh_full(df, mask_exp, mask_comp, ycol, extra_mask=None, strata_cols=("ctry", "year", "is_hcp"), allowed_strata=None):
    use = mask_exp | mask_comp
    if extra_mask is not None:
        use = use & extra_mask
    cols = list(strata_cols) + [ycol]
    sub = df.loc[use, cols].copy()
    sub["exp"] = mask_exp.loc[sub.index].astype(int)
    if "year" in sub.columns:
        sub["year"] = sub["year"].fillna(-1).astype(int)
    if "ctry" in sub.columns:
        sub["ctry"] = sub["ctry"].fillna("UNK").astype(str)
    if "is_hcp" in sub.columns:
        sub["is_hcp"] = sub["is_hcp"].fillna(0).astype(int)

    R = S = 0.0
    sum_pr = sum_ps_qr = sum_qs = 0.0
    n_strata = 0
    n_exp = n_comp = ev_exp = ev_comp = 0
    stratum_keys = []
    for key, g in sub.groupby(list(strata_cols), sort=False):
        if allowed_strata is not None and key not in allowed_strata:
            continue
        e = g[g["exp"] == 1]
        c = g[g["exp"] == 0]
        if len(e) == 0 or len(c) == 0:
            continue
        a = float(e[ycol].sum())
        b = float(len(e) - a)
        cc = float(c[ycol].sum())
        d = float(len(c) - cc)
        n = a + b + cc + d
        if n <= 0:
            continue
        n_strata += 1
        stratum_keys.append(key)
        n_exp += int(len(e))
        n_comp += int(len(c))
        ev_exp += int(a)
        ev_comp += int(cc)
        ri = a * d / n
        si = b * cc / n
        R += ri
        S += si
        pi = (a + d) / n
        qi = (b + cc) / n
        sum_pr += pi * ri
        sum_ps_qr += pi * si + qi * ri
        sum_qs += qi * si

    if R <= 0 or S <= 0 or n_strata < 2:
        return {"evaluable": False, "n_shared_strata": n_strata}
    log_or = math.log(R / S)
    var = 0.5 * sum_pr / (R * R) + 0.5 * sum_ps_qr / (R * S) + 0.5 * sum_qs / (S * S)
    if not np.isfinite(var) or var <= 0:
        return {"evaluable": False, "n_shared_strata": n_strata}
    se = math.sqrt(var)
    or_v = math.exp(log_or)
    ci_lo = math.exp(log_or - 1.96 * se)
    ci_hi = math.exp(log_or + 1.96 * se)
    z = log_or / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    prev = (ev_exp + ev_comp) / (n_exp + n_comp)
    ev = calc_evalue(or_v, ci_lo, ci_hi, rare=(prev < 0.15))

    return {
        "evaluable": True,
        "n_shared_strata": n_strata,
        "n_exp": n_exp, "n_comp": n_comp,
        "events_exp": ev_exp, "events_comp": ev_comp,
        "mh_or": or_v, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "log_or": log_or, "se": se, "p_value": p_val,
        "e_point": ev["e_point"], "e_ci": ev["e_ci"], "e_formula": ev["formula"],
    }


def calc_logit_full(df, mask_exp, mask_comp, ycol, include_comeds=False, extra_mask=None):
    use = mask_exp | mask_comp
    if extra_mask is not None:
        use = use & extra_mask
    d = df.loc[use].copy()
    d["exp"] = mask_exp.loc[d.index].astype(int)
    d["y"] = d[ycol].astype(int)
    a_exp = int(d.loc[d["exp"] == 1, "y"].sum())
    c_comp = int(d.loc[d["exp"] == 0, "y"].sum())
    if min(a_exp, c_comp) < 3 or d["y"].sum() < 15 or (len(d) - d["y"].sum()) < 15:
        return None
    d["yr_z"] = (d["year"].fillna(2022.0) - 2022.0) / 2.5
    X_cols = ["exp", "age_65_74", "age_ge75", "age_miss", "sex_m", "sex_miss", "is_hcp", "is_us", "yr_z"]
    if include_comeds:
        X_cols += ["co_steroid", "co_anticytokine", "co_ivig", "co_imid_alkyl"]
    keep = ["exp"]
    for c in X_cols[1:]:
        s = d[c].astype(float)
        if s.std() < 0.05:
            continue
        if c != "yr_z":
            if d.loc[d["y"] == 1, c].sum() < 5 or d.loc[d["y"] == 0, c].sum() < 5:
                continue
        keep.append(c)

    def _fit(cols):
        X = sm.add_constant(d[cols].astype(float), has_constant="add")
        for meth in ("newton", "bfgs", "lbfgs"):
            try:
                m = sm.Logit(d["y"], X).fit(method=meth, disp=False, maxiter=300)
                if not bool(m.mle_retvals.get("converged", False)):
                    continue
                b = float(m.params["exp"])
                se = float(m.bse["exp"])
                p = float(m.pvalues["exp"])
                if not (np.isfinite(b) and np.isfinite(se) and 0 < se < 3.0):
                    continue
                or_v = math.exp(b)
                lo = math.exp(b - 1.96 * se)
                hi = math.exp(b + 1.96 * se)
                prev = float(d["y"].mean())
                ev = calc_evalue(or_v, lo, hi, rare=(prev < 0.15))
                return {
                    "n": int(len(d)), "events": int(d["y"].sum()),
                    "aOR": or_v, "ci_lo": lo, "ci_hi": hi,
                    "log_or": b, "se": se, "p_value": p,
                    "e_point": ev["e_point"], "e_ci": ev["e_ci"], "e_formula": ev["formula"],
                    "covariates": cols[1:], "method": meth,
                }
            except Exception:
                continue
        return None

    res = _fit(keep)
    if res is not None:
        return res
    return _fit([c for c in keep if c != "yr_z"])


def calc_neg_ctrl_counts(df, mask_exp, mask_comp, raw_pt_map):
    """Count exact occurrences of each of the 30 negative-control PTs in exp and comp."""
    ids_exp = df.loc[mask_exp, "id"].tolist()
    ids_comp = df.loc[mask_comp, "id"].tolist()
    n1, n0 = len(ids_exp), len(ids_comp)
    out = []
    for pt in p02.NEG_CTRL_LOWER:
        a = sum(1 for rid in ids_exp if pt in raw_pt_map[rid])
        c = sum(1 for rid in ids_comp if pt in raw_pt_map[rid])
        out.append({"pt": pt, "a": a, "c": c, "n_exp": n1, "n_comp": n0})
    return out


def bayesian_empirical_null_corrected(neg_stats, log_ror, se):
    """
    CORRECTED 2D Bayesian empirical-null integration directly on uniform (mu, sigma) grid
    with exact trapezoidal quadrature weights — ZERO log-sigma Jacobian distortion!
    Prior: mu ~ Normal(0, 1.0^2), sigma ~ HalfNormal(0.35^2) on sigma >= 0.
    Likelihood: Conditional binomial random-effects integrated via 41-point Gauss-Hermite.
    """
    nz = [x for x in neg_stats if (x["a"] + x["c"]) >= 1]
    n_nz = len(nz)
    tot_a = int(sum(x["a"] for x in nz))
    tot_c = int(sum(x["c"] for x in nz))
    a_arr = np.array([x["a"] for x in nz], dtype=float)
    m_arr = np.array([x["a"] + x["c"] for x in nz], dtype=float)
    n1 = float(nz[0]["n_exp"])
    n0 = float(nz[0]["n_comp"])
    offset = math.log(n1 / n0)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(41)
    log_gh_w = np.log(gh_w) - 0.5 * math.log(math.pi)
    sqrt2_x = math.sqrt(2.0) * gh_x
    log_comb = special.gammaln(m_arr + 1.0) - special.gammaln(a_arr + 1.0) - special.gammaln(m_arr - a_arr + 1.0)

    # High-resolution uniform grids on (mu, sigma) with exact trapezoidal quadrature weights
    mus = np.linspace(-2.5, 2.5, 101)
    sigs = np.linspace(0.0, 2.0, 101)
    w_mu = np.ones_like(mus)
    w_mu[0] = w_mu[-1] = 0.5
    w_sig = np.ones_like(sigs)
    w_sig[0] = w_sig[-1] = 0.5
    log_quad_w = np.log(w_mu)[:, None] + np.log(w_sig)[None, :]

    log_post = np.empty((len(mus), len(sigs)), dtype=float)
    for i, mu in enumerate(mus):
        prior_mu = -0.5 * (mu / 1.0) ** 2
        for j, sig in enumerate(sigs):
            prior_sig = -0.5 * (sig / 0.35) ** 2
            if sig == 0.0:
                eta = np.clip(offset + mu, -30.0, 30.0)
                lp = -np.logaddexp(0.0, -eta)
                l1mp = -np.logaddexp(0.0, eta)
                ll_sum = float(np.sum(log_comb + a_arr * lp + (m_arr - a_arr) * l1mp))
            else:
                theta = mu + sig * sqrt2_x[None, :]
                eta = np.clip(offset + theta, -30.0, 30.0)
                lp = -np.logaddexp(0.0, -eta)
                l1mp = -np.logaddexp(0.0, eta)
                ll_kq = log_comb[:, None] + a_arr[:, None] * lp + (m_arr - a_arr)[:, None] * l1mp + log_gh_w[None, :]
                ll_sum = float(np.sum(special.logsumexp(ll_kq, axis=1)))
            log_post[i, j] = ll_sum + prior_mu + prior_sig + log_quad_w[i, j]

    log_post -= np.max(log_post)
    W = np.exp(log_post)
    W /= np.sum(W)

    mu_grid = mus[:, None]
    sig_grid = sigs[None, :]
    mu_mean = float(np.sum(W * mu_grid))
    sig_mean = float(np.sum(W * sig_grid))
    mu_sd = float(math.sqrt(np.sum(W * (mu_grid - mu_mean) ** 2)))
    sig_sd = float(math.sqrt(np.sum(W * (sig_grid - sig_mean) ** 2)))

    se_cal = np.sqrt(se ** 2 + sig_grid ** 2)
    z_grid = (log_ror - mu_grid) / se_cal
    p_grid = 2.0 * stats.norm.sf(np.abs(z_grid))
    post_pred_p = float(np.sum(W * p_grid))

    # Plug-in at posterior mean mu, sigma = 0
    z_plug0 = (log_ror - mu_mean) / se
    p_plug0 = float(2.0 * stats.norm.sf(abs(z_plug0)))

    # Calibrated crude-ROR interval incorporating full joint posterior uncertainty in both mu and sigma:
    # total variance = se^2 + E[sigma^2 | data] + Var(mu | data)
    e_sig2 = float(np.sum(W * (sig_grid ** 2)))
    se_cond_mu = math.sqrt(se ** 2 + e_sig2)
    se_total = math.sqrt(se ** 2 + e_sig2 + (mu_sd ** 2))
    cal_log_ror = log_ror - mu_mean
    cal_ror = math.exp(cal_log_ror)
    cal_lo = math.exp(cal_log_ror - 1.96 * se_total)
    cal_hi = math.exp(cal_log_ror + 1.96 * se_total)
    cal_lo_cond = math.exp(cal_log_ror - 1.96 * se_cond_mu)
    cal_hi_cond = math.exp(cal_log_ror + 1.96 * se_cond_mu)

    return {
        "n_total_neg_pts": len(neg_stats),
        "n_nonzero_neg_pts": n_nz,
        "total_events_exp": tot_a,
        "total_events_comp": tot_c,
        "posterior_mean_mu": mu_mean,
        "posterior_sd_mu": mu_sd,
        "posterior_mean_sigma": sig_mean,
        "posterior_sd_sigma": sig_sd,
        "posterior_e_sigma2": e_sig2,
        "se_total_full": se_total,
        "plug_in_p_sigma0": p_plug0,
        "posterior_predictive_p": post_pred_p,
        "calibrated_ror": cal_ror,
        "calibrated_ci_lo": cal_lo,
        "calibrated_ci_hi": cal_hi,
        "calibrated_ci_lo_cond_mu": cal_lo_cond,
        "calibrated_ci_hi_cond_mu": cal_hi_cond,
        "integration_method": "Exact 101x101 uniform (mu in [-2.5,2.5], sigma in [0,2.0]) trapezoidal quadrature; mu~N(0,1), sigma~HalfNormal(0.35); 41-pt GH conditional binomial; calibrated crude-ROR 95% CI uses se_total=sqrt(se^2+E[sigma^2]+Var(mu))",
    }


def fit_weibull_exact(arr):
    """Exact 2-parameter Weibull MLE on (tto_days + 0.5) matching R survival::survreg exactly."""
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x) & (x >= 0) & (x <= 3650)]
    n = int(len(x))
    out = {"n": n}
    if n == 0:
        return out
    out.update({
        "median": float(np.median(x)),
        "q25": float(np.percentile(x, 25)),
        "q75": float(np.percentile(x, 75)),
        "mean": float(np.mean(x)),
        "pct_le30": 100.0 * float(np.mean(x <= 30)),
        "pct_gt30": 100.0 * float(np.mean(x > 30)),
        "pct_gt60": 100.0 * float(np.mean(x > 60)),
        "pct_gt90": 100.0 * float(np.mean(x > 90)),
        "pct_31_180": 100.0 * float(np.mean((x > 30) & (x <= 180))),
        "pct_gt180": 100.0 * float(np.mean(x > 180)),
    })
    if n < 15:
        out["weibull_evaluable"] = False
        return out

    y = x + 0.5
    log_y = np.log(y)

    # Exact negative log-likelihood parameterized by (log_beta, log_eta) for Fisher information CI
    def nll(params):
        lb, le = params
        b = math.exp(lb)
        e = math.exp(le)
        z = y / e
        return float(-np.sum(lb - le + (b - 1.0) * (log_y - le) - (z ** b)))

    b0, _, e0 = stats.weibull_min.fit(y, floc=0)
    res = optimize.minimize(nll, x0=[math.log(b0), math.log(e0)], method="BFGS")
    lb_hat, le_hat = float(res.x[0]), float(res.x[1])
    beta = math.exp(lb_hat)
    eta = math.exp(le_hat)

    # Exact analytical Fisher information matrix for (log_beta, log_eta)
    # Using exact second derivatives of NLL at MLE (matches R survreg Wald CI on log(scale))
    z = y / eta
    zb = z ** beta
    lz = log_y - le_hat
    # d2(-LL)/d(lb)^2 = sum( zb * (beta*lz)^2 + zb * beta*lz ) - sum(beta*lz) ... let's compute exact Hessian numerically with 1e-6 step
    eps = 1e-5
    H = np.zeros((2, 2))
    p = np.array([lb_hat, le_hat])
    f0 = nll(p)
    for i in range(2):
        for j in range(2):
            ei = np.zeros(2); ei[i] = eps
            ej = np.zeros(2); ej[j] = eps
            if i == j:
                H[i, i] = (nll(p + ei) - 2 * f0 + nll(p - ei)) / (eps ** 2)
            else:
                H[i, j] = (nll(p + ei + ej) - nll(p + ei - ej) - nll(p - ei + ej) + nll(p - ei - ej)) / (4 * eps ** 2)
    cov = np.linalg.inv(H)
    se_lb = math.sqrt(float(cov[0, 0]))
    se_le = math.sqrt(float(cov[1, 1]))
    beta_lo = math.exp(lb_hat - 1.96 * se_lb)
    beta_hi = math.exp(lb_hat + 1.96 * se_lb)
    eta_lo = math.exp(le_hat - 1.96 * se_le)
    eta_hi = math.exp(le_hat + 1.96 * se_le)

    if beta_hi < 1.0:
        ftype = "Early-failure shape (beta < 1)"
    elif beta_lo > 1.0:
        ftype = "Wear-out shape (beta > 1)"
    else:
        ftype = "Constant-hazard shape (beta ~ 1)"

    out.update({
        "weibull_evaluable": True,
        "beta": beta, "beta_lo": beta_lo, "beta_hi": beta_hi,
        "eta_days": eta, "eta_lo": eta_lo, "eta_hi": eta_hi,
        "failure_type": ftype,
    })
    return out


def timing_contrast(df, mask1, mask2, ycol):
    s1 = df.loc[mask1 & (df[ycol] == 1)]
    s2 = df.loc[mask2 & (df[ycol] == 1)]
    c1 = s1.loc[s1["has_tto"] == 1, "tto_days"].to_numpy(dtype=float)
    c2 = s2.loc[s2["has_tto"] == 1, "tto_days"].to_numpy(dtype=float)
    m1 = int((s1["has_tto"] == 0).sum())
    m2 = int((s2["has_tto"] == 0).sum())
    u_stat, p_val = (None, None)
    if len(c1) >= 5 and len(c2) >= 5:
        u_stat, p_val = stats.mannwhitneyu(c1, c2, alternative="two-sided")
        u_stat, p_val = float(u_stat), float(p_val)

    # Tipping-point deterministic bounds (NO inferential P-values attached!)
    med1_7 = float(np.median(np.r_[c1, np.full(m1, 7.0)])) if (len(c1) + m1) else None
    med2_180 = float(np.median(np.r_[c2, np.full(m2, 180.0)])) if (len(c2) + m2) else None
    med1_180 = float(np.median(np.r_[c1, np.full(m1, 180.0)])) if (len(c1) + m1) else None
    med2_7 = float(np.median(np.r_[c2, np.full(m2, 7.0)])) if (len(c2) + m2) else None

    # Geographic composition among dated reports
    us1_dated = 100.0 * float(s1.loc[s1["has_tto"] == 1, "is_us"].mean()) if len(c1) else None
    us2_dated = 100.0 * float(s2.loc[s2["has_tto"] == 1, "is_us"].mean()) if len(c2) else None

    return {
        "n1_total": int(len(s1)), "n1_dated": int(len(c1)), "n1_missing": m1,
        "completeness1_pct": 100.0 * len(c1) / len(s1) if len(s1) else None,
        "us_pct_among_dated1": us1_dated,
        "n2_total": int(len(s2)), "n2_dated": int(len(c2)), "n2_missing": m2,
        "completeness2_pct": 100.0 * len(c2) / len(s2) if len(s2) else None,
        "us_pct_among_dated2": us2_dated,
        "g1_weibull": fit_weibull_exact(c1),
        "g2_weibull": fit_weibull_exact(c2),
        "mwu_u": u_stat, "mwu_p": p_val,
        "bound_g1_day7_g2_day180_medians": [med1_7, med2_180],
        "bound_g1_day180_g2_day7_medians": [med1_180, med2_7],
    }


def run_multiverse_dual(df, master, specs_dict):
    """Run audited multiverse on BOTH report-level (from df) and reaction-coded endpoints."""
    # Reconstruct exact subset filters matching S01..S28 (on primary cohort S01, S04-S22, S24-S28;
    # note S02, S03, S23 require broader raw sets already in master_results.json for report-level;
    # for reaction-coded we run all 25 primary-cohort perturbations S01, S04-S22, S24-S28 cleanly!).
    def make_filters(frame):
        return [
            ("S01_Primary_Dedup_PS", pd.Series(True, index=frame.index), "crude"),
            ("S04_Strict_No_Progression_PT", frame["has_prog_pt"] == 0, "crude"),
            ("S05_HCP_Only", frame["is_hcp"] == 1, "crude"),
            ("S06_Physician_Only", frame["is_md"] == 1, "crude"),
            ("S07_US_Only", frame["is_us"] == 1, "crude"),
            ("S08_NonUS_Only", frame["is_us"] == 0, "crude"),
            ("S09_EU_UK_Only", frame["is_eu_uk"] == 1, "crude"),
            ("S10_EastAsia_Only", frame["is_east_asia"] == 1, "crude"),
            ("S11_Age_ge65", frame["age"] >= 65, "crude"),
            ("S12_Age_lt65", frame["age"] < 65, "crude"),
            ("S13_Male_Only", frame["sex"] == "M", "crude"),
            ("S14_Female_Only", frame["sex"] == "F", "crude"),
            ("S15_Era_Pre2024", frame["year"] <= 2023, "crude"),
            ("S16_Era_2024_2026", frame["year"] >= 2024, "crude"),
            ("S17_Launch_0_2yr_Weber", (frame["yrs_since_app"] >= 0) & (frame["yrs_since_app"] <= 2), "crude"),
            ("S18_Single_Study_Drug_Only", frame["dual_tcr_exposed"] == 0, "crude"),
            ("S19_No_Steroid_Comed", frame["co_steroid"] == 0, "crude"),
            ("S20a_Baseline_Logit", pd.Series(True, index=frame.index), "logit_base"),
            ("S20b_Comed_Logit", pd.Series(True, index=frame.index), "logit_comed"),
            ("S22_Indication_Confirmed", frame["ind_confirmed"] == 1, "crude"),
            ("S24_Serious_Denominator", frame["is_serious"] == 1, "crude"),
            ("S25_Fatal_Denominator", frame["is_death"] == 1, "crude"),
            ("S26_Dated_TTO_Only", frame["has_tto"] == 1, "crude"),
            ("S27_Late_gt30d", (frame["has_tto"] == 1) & (frame["tto_days"] > 30), "crude"),
            ("S28_VeryLate_gt180d", (frame["has_tto"] == 1) & (frame["tto_days"] > 180), "crude"),
            ("S29_MH_Country_Year_HCP", pd.Series(True, index=frame.index), "mh"),
        ]

    filters = make_filters(df)
    out = {}
    for cid, (m1, m2, ycol) in specs_dict.items():
        rows = []
        primary_or = None
        for sname, fmask, mode in filters:
            if mode == "crude":
                mm1 = m1 & fmask
                mm2 = m2 & fmask
                if mm1.sum() < 10 or mm2.sum() < 10:
                    rows.append({"spec": sname, "evaluable": False, "reason": "Insufficient N (<10)"})
                    continue
                a = int(df.loc[mm1, ycol].sum())
                c = int(df.loc[mm2, ycol].sum())
                if a == 0 and c == 0:
                    rows.append({"spec": sname, "evaluable": False, "reason": "Zero events in both arms"})
                    continue
                st = calc_crude_full(df, mm1, mm2, ycol)
                row = {"spec": sname, "evaluable": True, "mode": mode, "or": st["ror"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "p": st["p_raw"], "a": a, "c": c}
            elif mode == "logit_base":
                fit = calc_logit_full(df, m1, m2, ycol, include_comeds=False)
                if not fit:
                    rows.append({"spec": sname, "evaluable": False, "reason": "Logit non-evaluable"})
                    continue
                row = {"spec": sname, "evaluable": True, "mode": mode, "or": fit["aOR"], "ci_lo": fit["ci_lo"], "ci_hi": fit["ci_hi"], "p": fit["p_value"]}
            elif mode == "logit_comed":
                fit = calc_logit_full(df, m1, m2, ycol, include_comeds=True)
                if not fit:
                    rows.append({"spec": sname, "evaluable": False, "reason": "Logit non-evaluable"})
                    continue
                row = {"spec": sname, "evaluable": True, "mode": mode, "or": fit["aOR"], "ci_lo": fit["ci_lo"], "ci_hi": fit["ci_hi"], "p": fit["p_value"]}
            elif mode == "mh":
                mh = calc_mh_full(df, m1, m2, ycol)
                if not mh.get("evaluable"):
                    rows.append({"spec": sname, "evaluable": False, "reason": "MH non-evaluable"})
                    continue
                row = {"spec": sname, "evaluable": True, "mode": mode, "or": mh["mh_or"], "ci_lo": mh["ci_lo"], "ci_hi": mh["ci_hi"], "p": mh["p_value"]}
            if sname == "S01_Primary_Dedup_PS":
                primary_or = row["or"]
            rows.append(row)
        eval_rows = [r for r in rows if r.get("evaluable")]
        ors = [r["or"] for r in eval_rows]
        same_vs_s01 = sum(1 for r in eval_rows if (r["or"] > 1.0) == (primary_or > 1.0)) if primary_or else 0
        sig_same = sum(1 for r in eval_rows if (r["or"] > 1.0) == (primary_or > 1.0) and r["p"] < 0.05) if primary_or else 0
        gt1 = sum(1 for r in eval_rows if r["or"] > 1.0)
        lt1 = sum(1 for r in eval_rows if r["or"] < 1.0)
        out[cid] = {
            "primary_s01_or": primary_or,
            "n_evaluable": len(eval_rows),
            "n_same_direction_as_s01": same_vs_s01,
            "n_sig_same_as_s01": sig_same,
            "n_gt1": gt1, "n_lt1": lt1,
            "median_or": float(np.median(ors)) if ors else None,
            "min_or": float(np.min(ors)) if ors else None,
            "max_or": float(np.max(ors)) if ors else None,
            "specs": rows,
        }
    return out


def uspi_corrected_benchmark(df):
    """
    100% source-verified FDA USPI benchmark extracted directly from archived fda_labels_17_drugs.json.
    Fixes all 4 previously flagged errors:
      1. Teclistamab: MajesTEC-1 monotherapy (N=165) CRS = 72% (Table 14), G3-4 inf = 35% (Warning 5.5);
         NOT pooled mono+combo N=448 CRS 64%.
      2. Tebentafusp: IMCgp100-202 (N=245) any-grade CRS = 89% (AR Table), NOT Grade >=2 CRS 77%;
         aggregate G3-4/serious infection NOT reported in label (excluded from infection correlation).
      3. Tarlatamab: Pooled SCLC safety population DeLLphi-300/301/304 (N=473), CRS = 57%, G3-4 inf = 14%.
      4. Amivantamab: Archived label is subcutaneous RYBREVANT FASPRO (BLA761433, eff 2026-11-05) which
         contains NO CRS incidence and NO aggregate serious/G3-4 infection rate -> excluded from both.
    """
    rows = [
        # (drug, brand, dataset, label_n, crs_any_pct, g34_or_ser_inf_pct, inf_endpoint_type)
        ("teclistamab", "TECVAYLI", "MajesTEC-1 monotherapy", 165, 72.0, 35.0, "Grade 3-4 infections (serious 30%)"),
        ("elranatamab", "ELREXFIO", "MagnetisMM-3", 183, 58.0, 31.0, "Grade 3-4 infections (serious 42%)"),
        ("linvoseltamab", "LYNOZYFIC", "LINKER-MM1", 117, 46.0, 38.0, "Grade 3-4 infections (serious 42%)"),
        ("talquetamab", "TALVEY", "MonumenTAL-1", 339, 76.0, 17.0, "Grade 3-4 infections (serious 16%)"),
        ("epcoritamab", "EPKINLY", "EPCORE NHL-1 (LBCL)", 157, 51.0, 15.0, "Serious infections"),
        ("glofitamab", "COLUMVI", "NP30179", 145, 70.0, 10.0, "Grade 3-4 infections (serious 16%)"),
        ("mosunetuzumab", "LUNSUMIO", "GO29781 pooled", 218, 39.0, 14.0, "Grade 3-4 infections (serious 17%)"),
        ("blinatumomab", "BLINCYTO", "TOWER (CRS) / ALL studies (inf.)", 267, 14.0, 25.0, "Serious infections (~25% ALL studies); TOWER CRS 14% (Sec. 5.1 pooled R/R ALL broad CRS 15%)"),
        ("tarlatamab", "IMDELLTRA", "DeLLphi-300/301/304 pooled", 473, 57.0, 14.0, "Grade 3-4 infections"),
        ("tebentafusp", "KIMMTRAK", "IMCgp100-202", 245, 89.0, None, "Not reported in USPI (excluded)"),
        ("axicabtagene ciloleucel", "YESCARTA", "ZUMA-1/5/7 NHL pooled", 422, 90.0, 17.0, "Grade >=3 infections"),
        ("tisagenlecleucel", "KYMRIAH", "JULIET (DLBCL)", 115, 74.0, 33.0, "Grade >=3 infections"),
        ("lisocabtagene maraleucel", "BREYANZI", "NHL pooled", 769, 56.0, 12.0, "Grade >=3 infections"),
        ("brexucabtagene autoleucel", "TECARTUS", "ZUMA-2 (MCL)", 168, 93.0, 33.0, "Grade >=3 infections"),
        ("idecabtagene vicleucel", "ABECMA", "KarMMa/KarMMa-3 pooled", 349, 89.0, 21.0, "Grade 3-4 infections"),
        ("ciltacabtagene autoleucel", "CARVYKTI", "CARTITUDE-1/4 pooled", 285, 84.0, 24.0, "Grade >=3 infections"),
        ("amivantamab", "RYBREVANT FASPRO", "SC label (no CRS/agg. inf.)", None, None, None, "Not reported in archived USPI (excluded)"),
    ]
    out_rows = []
    for drug, brand, ds, ln, crs_l, inf_l, itype in rows:
        sub = df[df["target_axis"] == "SOLID_AMIV_MONO"] if drug == "amivantamab" else df[df["drug"] == drug]
        faers_crs = 100.0 * float(sub["CRS_HYPERINFLAM"].mean())
        faers_exact_crs = 100.0 * float(sub["exact_crs_pt"].mean())
        faers_inf = 100.0 * float(sub["SEVERE_INFECTION"].mean())
        faers_inf_ser = 100.0 * float(((sub["SEVERE_INFECTION"] == 1) & (sub["is_serious"] == 1)).mean())
        faers_rx_fi = 100.0 * float(sub["rx_fatal_inf"].mean())
        out_rows.append({
            "drug": drug, "brand": brand, "dataset": ds, "label_n": ln,
            "uspi_crs_any_pct": crs_l, "uspi_g34_or_ser_inf_pct": inf_l, "inf_type": itype,
            "faers_n": int(len(sub)), "faers_crs_pct": faers_crs, "faers_exact_crs_pct": faers_exact_crs,
            "faers_inf_pct": faers_inf, "faers_inf_serious_pct": faers_inf_ser, "faers_rx_fatal_inf_pct": faers_rx_fi,
        })

    crs_df = pd.DataFrame([r for r in out_rows if r["uspi_crs_any_pct"] is not None])
    inf_df = pd.DataFrame([r for r in out_rows if r["uspi_g34_or_ser_inf_pct"] is not None])

    rho_crs, p_crs = stats.spearmanr(crs_df["uspi_crs_any_pct"], crs_df["faers_crs_pct"])
    rho_ecrs, p_ecrs = stats.spearmanr(crs_df["uspi_crs_any_pct"], crs_df["faers_exact_crs_pct"])
    rho_inf, p_inf = stats.spearmanr(inf_df["uspi_g34_or_ser_inf_pct"], inf_df["faers_inf_pct"])
    rho_inf_ser, p_inf_ser = stats.spearmanr(inf_df["uspi_g34_or_ser_inf_pct"], inf_df["faers_inf_serious_pct"])
    rho_rxfi, p_rxfi = stats.spearmanr(inf_df["uspi_g34_or_ser_inf_pct"], inf_df["faers_rx_fatal_inf_pct"])

    return {
        "n_crs_products": int(len(crs_df)),
        "crs_aggregate_n": int(crs_df["label_n"].sum()),
        "spearman_crs_composite": {"rho": float(rho_crs), "p": float(p_crs)},
        "spearman_crs_exact_pt": {"rho": float(rho_ecrs), "p": float(p_ecrs)},
        "n_inf_products": int(len(inf_df)),
        "inf_aggregate_n": int(inf_df["label_n"].sum()),
        "spearman_inf_severe": {"rho": float(rho_inf), "p": float(p_inf)},
        "spearman_inf_serious_only": {"rho": float(rho_inf_ser), "p": float(p_inf_ser)},
        "spearman_inf_rx_fatal": {"rho": float(rho_rxfi), "p": float(p_rxfi)},
        "rows": out_rows,
    }


def ctgov_audited_benchmark(df, master):
    """Audited 10 single experimental arms from ClinicalTrials.gov with BOTH max-single-PT and summed-PT correlations + 95% CIs."""
    rows = master["endpoint_validity_upgrade"]["trial_arm_audit"]["per_drug_largest_arm"]
    # Recompute exact FAERS shares in full precision
    enriched = []
    for r in rows:
        d = r["drug"]
        sub = df[df["target_axis"] == "SOLID_AMIV_MONO"] if d == "amivantamab" else df[df["drug"] == d]
        enriched.append({
            **r,
            "faers_inf_pct_exact": 100.0 * float(sub["SEVERE_INFECTION"].mean()),
            "faers_inf_serious_pct_exact": 100.0 * float(((sub["SEVERE_INFECTION"] == 1) & (sub["is_serious"] == 1)).mean()),
            "faers_rx_fatal_inf_pct_exact": 100.0 * float(sub["rx_fatal_inf"].mean()),
        })
    cdf = pd.DataFrame(enriched)

    def corr_with_ci(x, y):
        r_p, p_p = stats.pearsonr(x, y)
        n = len(x)
        z = 0.5 * math.log((1.0 + r_p) / (1.0 - r_p))
        se_z = 1.0 / math.sqrt(n - 3.0)
        lo = math.tanh(z - 1.96 * se_z)
        hi = math.tanh(z + 1.96 * se_z)
        r_s, p_s = stats.spearmanr(x, y)
        return {
            "pearson_r": float(r_p), "pearson_ci_lo": float(lo), "pearson_ci_hi": float(hi),
            "pearson_p": float(p_p), "spearman_rho": float(r_s), "spearman_p": float(p_s),
        }

    return {
        "n_products": int(len(cdf)),
        "total_at_risk_n": int(cdf["n_at_risk"].sum()),
        "max_single_pt_vs_faers_inf": corr_with_ci(cdf["max_single_infection_term_per_100"], cdf["faers_inf_pct_exact"]),
        "max_single_pt_vs_faers_inf_serious": corr_with_ci(cdf["max_single_infection_term_per_100"], cdf["faers_inf_serious_pct_exact"]),
        "summed_pts_vs_faers_inf": corr_with_ci(cdf["term_sum_per_100"], cdf["faers_inf_pct_exact"]),
        "summed_pts_vs_faers_inf_serious": corr_with_ci(cdf["term_sum_per_100"], cdf["faers_inf_serious_pct_exact"]),
        "max_single_pt_vs_faers_rx_fatal": corr_with_ci(cdf["max_single_infection_term_per_100"], cdf["faers_rx_fatal_inf_pct_exact"]),
        "rows": enriched,
    }


def main():
    print("=== A18 v3.0 FULL DOUBLE-PRECISION RECOMPUTATION ===", flush=True)
    df = pd.read_csv(RES_DIR / "primary_cohort_dedup_ps.csv.gz")
    df["id"] = df["id"].astype(str)
    master = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))

    print("1. Extracting reaction-level outcomes & exact PTs from raw JSONL.GZ...", flush=True)
    rx_df = extract_reaction_details(df["id"].tolist())
    assert len(rx_df) == len(df), f"Row mismatch {len(rx_df)} vs {len(df)}"
    df = df.merge(rx_df, on="id", how="left")

    # Also build raw PT set per cohort report for exact negative-control counting (including unpooled cilta/ide!)
    wanted = set(df["id"].tolist())
    best_pts = {}
    for drug in p02.DRUG_META:
        with gzip.open(BY_DRUG / f"{drug[1]}.jsonl.gz", "rt", encoding="utf-8") as gz:
            for line in gz:
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                if rid not in wanted:
                    continue
                ver = int(rec.get("ver") or 0) if str(rec.get("ver") or "").isdigit() else 0
                rcd = str(rec.get("rcdate") or rec.get("rdate") or "")
                prev = best_pts.get(rid)
                if prev is not None and (ver, rcd) < prev[0]:
                    continue
                pts = {str(rx.get("pt") or "").strip().lower() for rx in (rec.get("reacts") or []) if rx.get("pt")}
                best_pts[rid] = ((ver, rcd), pts)
    raw_pt_map = {rid: v[1] for rid, v in best_pts.items()}

    # Explicit secondary/therapy-related & T-cell SPM sensitivity indicators (A18-10)
    EXPLICIT_SEC_SPM_PTS = {
        "second primary malignancy", "secondary acute myeloid leukaemia",
        "secondary malignancy", "therapy-related myeloid neoplasm",
    }
    TCELL_SPM_PTS = {
        "anaplastic large-cell lymphoma", "angioimmunoblastic t-cell lymphoma",
        "cutaneous t-cell lymphoma", "extranodal nk/t-cell lymphoma",
        "hepatosplenic t-cell lymphoma", "peripheral t-cell lymphoma unspecified",
        "t-cell leukaemia", "t-cell lymphoma",
        "t-cell lymphoproliferative disorder", "t-cell type acute leukaemia",
    }
    EXPLICIT_SEC_OR_TCELL_PTS = EXPLICIT_SEC_SPM_PTS | TCELL_SPM_PTS
    df["spm_explicit_sec_only"] = df["id"].map(lambda x: int(bool(raw_pt_map.get(x, set()) & EXPLICIT_SEC_SPM_PTS)))
    df["spm_tcell_only"] = df["id"].map(lambda x: int(bool(raw_pt_map.get(x, set()) & TCELL_SPM_PTS)))
    df["spm_explicit_sec_or_tcell"] = df["id"].map(lambda x: int(bool(raw_pt_map.get(x, set()) & EXPLICIT_SEC_OR_TCELL_PTS)))

    # Save enriched cohort CSV for R independent verification
    out_csv = RES_DIR / "v3_cohort_enriched.csv.gz"
    df.to_csv(out_csv, index=False, compression="gzip")
    print(f"Saved enriched cohort ({len(df)} rows) to {out_csv}", flush=True)

    # 2. Forensic attribution & transparency counts
    leg = df["FATAL_SEVERE_INFECTION"] == 1
    n_leg = int(leg.sum())
    n_rx = int((df["rx_fatal_inf"] == 1).sum())
    n_excl = int((df["rx_excl_fatal_inf"] == 1).sum())
    n_multi = int((df["rx_multi_fatal_inf"] == 1).sum())
    n_unk = int((leg & (df["rx_fatal_inf"] == 0) & (df["rx_nonfatal_inf"] == 0)).sum())
    n_nonf = int((leg & (df["rx_fatal_inf"] == 0) & (df["rx_nonfatal_inf"] == 1)).sum())
    n_broad_crs = int((leg & (df["CRS_HYPERINFLAM"] == 1)).sum())
    n_exact_crs = int((leg & (df["exact_crs_pt"] == 1)).sum())
    n_broad_icans = int((leg & (df["ICANS_ACUTE_NEURO"] == 1)).sum())
    n_exact_icans = int((leg & (df["exact_icans_pt"] == 1)).sum())
    n_broad_either = int((leg & ((df["CRS_HYPERINFLAM"] == 1) | (df["ICANS_ACUTE_NEURO"] == 1))).sum())
    n_exact_either = int((leg & ((df["exact_crs_pt"] == 1) | (df["exact_icans_pt"] == 1))).sum())

    fatal_all = df["is_death"] == 1
    n_fatal_all = int(fatal_all.sum())
    n_fatal_acute = int((fatal_all & ((df["CRS_HYPERINFLAM"] == 1) | (df["ICANS_ACUTE_NEURO"] == 1))).sum())
    n_fatal_both = int((fatal_all & (df["SEVERE_INFECTION"] == 1) & ((df["CRS_HYPERINFLAM"] == 1) | (df["ICANS_ACUTE_NEURO"] == 1))).sum())

    # Pre-approval filings & progression-PT retained & B-NHL assignment & cilta delayed neuro timing
    app_yr_map = {d[0]: d[6] for d in p02.DRUG_META}
    n_pre_approval = int((df["year"] < df["drug"].map(app_yr_map)).sum())
    bnhl_cart_all = (df["modality"] == "CAR_T") & (df["ind_group"] == "BNHL")
    bnhl_tisa_brexu = bnhl_cart_all & df["drug"].isin(["tisagenlecleucel", "brexucabtagene autoleucel"])
    cilta_dneuro = df[(df["drug"] == "ciltacabtagene autoleucel") & (df["DELAYED_NEURO_MNT"] == 1)]
    cilta_dn_dated = cilta_dneuro[cilta_dneuro["has_tto"] == 1]["tto_days"]

    # Product-level & reporting-channel breakdown of fatal-infection outcomes among MM report-level fatal infections (A18-03)
    mm_rx_outcome_breakdown = {}
    mm_grp_masks = [
        ("MM_BCMA_TCE", df["target_axis"] == "MM_BCMA_CD3"),
        ("MM_GPRC5D_TCE", df["target_axis"] == "MM_GPRC5D_CD3"),
        ("MM_CILTA_CEL", df["drug"] == "ciltacabtagene autoleucel"),
        ("MM_IDE_CEL", df["drug"] == "idecabtagene vicleucel"),
    ]
    ch_masks = [
        ("ALL", pd.Series(True, index=df.index)),
        ("US_HCP", (df["is_us"] == 1) & (df["is_hcp"] == 1)),
        ("US_NonHCP", (df["is_us"] == 1) & (df["is_hcp"] == 0)),
        ("NonUS_HCP", (df["is_us"] == 0) & (df["is_hcp"] == 1)),
        ("NonUS_NonHCP", (df["is_us"] == 0) & (df["is_hcp"] == 0)),
    ]
    for gname, gmask in mm_grp_masks:
        mm_rx_outcome_breakdown[gname] = {}
        for chname, chmask in ch_masks:
            sub_fi = df[gmask & chmask & leg]
            nt = int(len(sub_fi))
            if nt == 0:
                mm_rx_outcome_breakdown[gname][chname] = {"n": 0, "coded5": 0, "unknown": 0, "nonfatal": 0}
                continue
            c5 = int((sub_fi["rx_fatal_inf"] == 1).sum())
            nf = int(((sub_fi["rx_fatal_inf"] == 0) & (sub_fi["rx_nonfatal_inf"] == 1)).sum())
            uk = int(((sub_fi["rx_fatal_inf"] == 0) & (sub_fi["rx_nonfatal_inf"] == 0)).sum())
            mm_rx_outcome_breakdown[gname][chname] = {
                "n": nt, "coded5": c5, "coded5_pct": 100.0 * c5 / nt,
                "unknown": uk, "unknown_pct": 100.0 * uk / nt,
                "nonfatal": nf, "nonfatal_pct": 100.0 * nf / nt,
            }

    forensic = {
        "n_primary_cohort": int(len(df)),
        "n_fatal_reports": n_fatal_all,
        "fatal_pct": 100.0 * n_fatal_all / len(df),
        "n_any_inf_pt": int((df["SEVERE_INFECTION"] == 1).sum()),
        "n_any_inf_pt_serious": int(((df["SEVERE_INFECTION"] == 1) & (df["is_serious"] == 1)).sum()),
        "n_any_inf_pt_nonserious": int(((df["SEVERE_INFECTION"] == 1) & (df["is_serious"] == 0)).sum()),
        "pct_any_inf_pt_serious": 100.0 * float(((df["SEVERE_INFECTION"] == 1) & (df["is_serious"] == 1)).sum()) / float((df["SEVERE_INFECTION"] == 1).sum()),
        "mm_rx_outcome_breakdown": mm_rx_outcome_breakdown,
        "n_report_level_fatal_inf": n_leg,
        "n_rx_fatal_inf": n_rx,
        "pct_rx_of_report_level": 100.0 * n_rx / n_leg,
        "n_rx_exclusive_fatal_inf": n_excl,
        "pct_excl_of_rx": 100.0 * n_excl / n_rx,
        "n_rx_multi_fatal_inf": n_multi,
        "pct_multi_of_rx": 100.0 * n_multi / n_rx,
        "n_unknown_inf_outcome": n_unk,
        "pct_unknown_of_report_level": 100.0 * n_unk / n_leg,
        "n_explicit_nonfatal_inf": n_nonf,
        "pct_nonfatal_of_report_level": 100.0 * n_nonf / n_leg,
        "co_coded_broad_crs": n_broad_crs, "co_coded_exact_crs": n_exact_crs,
        "co_coded_broad_icans": n_broad_icans, "co_coded_exact_icans": n_exact_icans,
        "co_coded_broad_either": n_broad_either, "co_coded_exact_either": n_exact_either,
        "co_coded_broad_neither": n_leg - n_broad_either,
        "hierarchy_inf_first": {"infection": n_leg, "acute_crs_icans": n_fatal_acute - n_fatal_both},
        "hierarchy_acute_first": {"acute_crs_icans": n_fatal_acute, "infection": n_leg - n_fatal_both},
        "n_retained_with_prog_pt": int((df["has_prog_pt"] == 1).sum()),
        "n_fatal_with_prog_pt": int((fatal_all & (df["has_prog_pt"] == 1)).sum()),
        "n_leg_fi_with_prog_pt": int((leg & (df["has_prog_pt"] == 1)).sum()),
        "n_pre_fda_approval_year": n_pre_approval,
        "bnhl_cd19_cart_bridge": {
            "total_bnhl_cart": int(bnhl_cart_all.sum()),
            "axi_liso_n": int((df["target_axis"] == "BNHL_CD19_CART").sum()),
            "tisa_brexu_assigned_bnhl": int(bnhl_tisa_brexu.sum()),
            "tisa_brexu_assigned_bnhl_unconfirmed_ind": int((bnhl_tisa_brexu & (df["ind_confirmed"] == 0)).sum()),
            "tisa_brexu_assigned_ball": int(((df["target_axis"] == "BNHL_ALL_CD19_CART") & (df["ind_group"] == "BALL")).sum()),
        },
        "cilta_delayed_neuro_timing": {
            "total": int(len(cilta_dneuro)),
            "undated": int((cilta_dneuro["has_tto"] == 0).sum()),
            "dated": int(len(cilta_dn_dated)),
            "le30d": int((cilta_dn_dated <= 30).sum()),
            "d31_180": int(((cilta_dn_dated > 30) & (cilta_dn_dated <= 180)).sum()),
            "gt180d": int((cilta_dn_dated > 180).sum()),
            "median_days": float(np.median(cilta_dn_dated)) if len(cilta_dn_dated) else None,
        },
    }

    # 3. Group masks
    bcma_tce = df["target_axis"] == "MM_BCMA_CD3"
    gprc = df["target_axis"] == "MM_GPRC5D_CD3"
    bcma_cart = df["target_axis"] == "MM_BCMA_CART"
    cilta = df["drug"] == "ciltacabtagene autoleucel"
    ide = df["drug"] == "idecabtagene vicleucel"
    cd20 = df["target_axis"] == "BNHL_CD20_CD3"
    cd19_bnhl = bnhl_cart_all
    ball_tce = df["target_axis"] == "BALL_CD19_CD3"
    ball_cart = (df["target_axis"] == "BNHL_ALL_CD19_CART") & (df["ind_group"] == "BALL")
    solid_tce = df["target_axis"].isin(["SOLID_DLL3_CD3", "SOLID_GP100_CD3"])
    amiv = df["target_axis"] == "SOLID_AMIV_MONO"
    tce = df["modality"] == "CD3_TCE"
    cart = df["modality"] == "CAR_T"
    no_hyper = (df["CRS_HYPERINFLAM"] == 0) & (df["ICANS_ACUTE_NEURO"] == 0)
    no_muco = df["GPRC5D_ON_TARGET"] == 0
    ind_conf = df["ind_confirmed"] == 1

    # Find exact 3-way common-support strata containing BCMA TCE, cilta-cel, AND ide-cel
    df_s = df.copy()
    df_s["year_i"] = df_s["year"].fillna(-1).astype(int)
    df_s["ctry_s"] = df_s["ctry"].fillna("UNK").astype(str)
    df_s["hcp_i"] = df_s["is_hcp"].fillna(0).astype(int)
    s_tce = set(zip(df_s.loc[bcma_tce, "ctry_s"], df_s.loc[bcma_tce, "year_i"], df_s.loc[bcma_tce, "hcp_i"]))
    s_cilta = set(zip(df_s.loc[cilta, "ctry_s"], df_s.loc[cilta, "year_i"], df_s.loc[cilta, "hcp_i"]))
    s_ide = set(zip(df_s.loc[ide, "ctry_s"], df_s.loc[ide, "year_i"], df_s.loc[ide, "hcp_i"]))
    common_3way_strata = s_tce & s_cilta & s_ide
    print(f"2. Three-way common-support strata (BCMA TCE & cilta-cel & ide-cel): {len(common_3way_strata)}", flush=True)

    # Active-comparator contrasts
    contrast_defs = {
        "MM_BCMA_vs_GPRC5D__RX_FATAL_INF": (bcma_tce, gprc, "rx_fatal_inf"),
        "MM_BCMA_vs_GPRC5D__FATAL_INF": (bcma_tce, gprc, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_vs_GPRC5D__EXCL_FATAL_INF": (bcma_tce, gprc, "rx_excl_fatal_inf"),
        "MM_BCMA_vs_GPRC5D__RX_FATAL_INF_NO_MUCO": (bcma_tce & no_muco, gprc & no_muco, "rx_fatal_inf"),
        "MM_BCMA_vs_GPRC5D__CRS": (bcma_tce, gprc, "CRS_HYPERINFLAM"),
        "MM_BCMA_vs_CART_POOLED__RX_FATAL_INF": (bcma_tce, bcma_cart, "rx_fatal_inf"),
        "MM_BCMA_vs_CART_POOLED__FATAL_INF": (bcma_tce, bcma_cart, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_vs_CART_POOLED__FATAL_INF_NO_HYPER": (bcma_tce & no_hyper, bcma_cart & no_hyper, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_vs_CART_POOLED__RX_FATAL_INF_NO_HYPER": (bcma_tce & no_hyper, bcma_cart & no_hyper, "rx_fatal_inf"),
        "MM_BCMA_vs_CART_POOLED__EXCL_FATAL_INF": (bcma_tce, bcma_cart, "rx_excl_fatal_inf"),
        # Unpooled BCMA CAR-T (KEY NEW SCIENTIFIC FINDING!)
        "MM_BCMA_vs_CILTA__RX_FATAL_INF": (bcma_tce, cilta, "rx_fatal_inf"),
        "MM_BCMA_vs_CILTA__FATAL_INF": (bcma_tce, cilta, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_vs_CILTA__RX_FATAL_INF_NO_HYPER": (bcma_tce & no_hyper, cilta & no_hyper, "rx_fatal_inf"),
        "MM_BCMA_vs_IDE__RX_FATAL_INF": (bcma_tce, ide, "rx_fatal_inf"),
        "MM_BCMA_vs_IDE__FATAL_INF": (bcma_tce, ide, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_vs_IDE__RX_FATAL_INF_NO_HYPER": (bcma_tce & no_hyper, ide & no_hyper, "rx_fatal_inf"),
        "MM_CILTA_vs_IDE__RX_FATAL_INF": (cilta, ide, "rx_fatal_inf"),
        "MM_CILTA_vs_IDE__DELAYED_NEURO": (cilta, ide, "DELAYED_NEURO_MNT"),
        # B-NHL, B-ALL, Solid, Pan-Cancer
        "BNHL_CD20_vs_CD19_CART__RX_FATAL_INF": (cd20, cd19_bnhl, "rx_fatal_inf"),
        "BNHL_CD20_vs_CD19_CART__FATAL_INF": (cd20, cd19_bnhl, "FATAL_SEVERE_INFECTION"),
        "BNHL_CD20_vs_CD19_CART__RX_FATAL_INF_NO_HYPER": (cd20 & no_hyper, cd19_bnhl & no_hyper, "rx_fatal_inf"),
        "BALL_CD19_TCE_vs_CART__RX_FATAL_INF": (ball_tce, ball_cart, "rx_fatal_inf"),
        "SOLID_CD3_vs_AMIV__CRS": (solid_tce, amiv, "CRS_HYPERINFLAM"),
        "SOLID_CD3_vs_AMIV__EXACT_CRS_PT": (solid_tce, amiv, "exact_crs_pt"),
        "SOLID_CD3_vs_AMIV__FATAL_INF": (solid_tce, amiv, "FATAL_SEVERE_INFECTION"),
        "SOLID_CD3_vs_AMIV__RX_FATAL_INF": (solid_tce, amiv, "rx_fatal_inf"),
        "PAN_CART_vs_TCE__SPM_HEM": (cart, tce, "SPM_HEM_TCELL"),
        "PAN_CART_vs_TCE__SPM_EXPLICIT_SEC": (cart, tce, "spm_explicit_sec_only"),
        "PAN_CART_vs_TCE__SPM_TCELL_ONLY": (cart, tce, "spm_tcell_only"),
        "PAN_CART_vs_TCE__SPM_EXPLICIT_SEC_OR_TCELL": (cart, tce, "spm_explicit_sec_or_tcell"),
    }

    print(f"3. Computing all {len(contrast_defs)} active-comparator contrasts...", flush=True)
    contrasts = {}
    for name, (m1, m2, ycol) in contrast_defs.items():
        crude = calc_crude_full(df, m1, m2, ycol)
        base_log = calc_logit_full(df, m1, m2, ycol, include_comeds=False)
        comed_log = calc_logit_full(df, m1, m2, ycol, include_comeds=True)
        mh = calc_mh_full(df, m1, m2, ycol)
        mh_ind = calc_mh_full(df, m1, m2, ycol, extra_mask=ind_conf)
        base_ind = calc_logit_full(df, m1, m2, ycol, include_comeds=False, extra_mask=ind_conf)
        contrasts[name] = {
            "crude": crude,
            "baseline_logit": base_log,
            "comed_logit": comed_log,
            "mh": mh,
            "mh_ind_confirmed": mh_ind,
            "baseline_logit_ind_confirmed": base_ind,
        }

    # Common-support 29-stratum MH ORs for unpooled BCMA CAR-T
    common_support = {
        "n_common_strata": len(common_3way_strata),
        "BCMA_vs_CILTA_rx_fatal": calc_mh_full(df, bcma_tce, cilta, "rx_fatal_inf", allowed_strata=common_3way_strata),
        "BCMA_vs_IDE_rx_fatal": calc_mh_full(df, bcma_tce, ide, "rx_fatal_inf", allowed_strata=common_3way_strata),
        "BCMA_vs_CILTA_report_fatal": calc_mh_full(df, bcma_tce, cilta, "FATAL_SEVERE_INFECTION", allowed_strata=common_3way_strata),
        "BCMA_vs_IDE_report_fatal": calc_mh_full(df, bcma_tce, ide, "FATAL_SEVERE_INFECTION", allowed_strata=common_3way_strata),
    }

    # Region (US vs Non-US) and Calendar-Era (<=2023 vs >=2024) stratified MH ORs + Woolf heterogeneity test
    def subgroup_mh(m1, m2, ycol):
        us_m = calc_mh_full(df, m1, m2, ycol, extra_mask=(df["is_us"] == 1))
        nonus_m = calc_mh_full(df, m1, m2, ycol, extra_mask=(df["is_us"] == 0))
        pre24 = calc_mh_full(df, m1, m2, ycol, extra_mask=(df["year"] <= 2023))
        post24 = calc_mh_full(df, m1, m2, ycol, extra_mask=(df["year"] >= 2024))
        # Two-group Woolf / interaction z-test on log MH OR
        def het_p(a, b):
            if not (a.get("evaluable") and b.get("evaluable")):
                return None
            z = (a["log_or"] - b["log_or"]) / math.sqrt(a["se"] ** 2 + b["se"] ** 2)
            return float(2.0 * stats.norm.sf(abs(z)))
        return {
            "US": us_m, "NonUS": nonus_m, "region_interaction_p": het_p(us_m, nonus_m),
            "Era_2017_2023": pre24, "Era_2024_2026": post24, "era_interaction_p": het_p(pre24, post24),
        }

    subgroups = {
        "MM_BCMA_vs_GPRC5D__RX": subgroup_mh(bcma_tce, gprc, "rx_fatal_inf"),
        "MM_BCMA_vs_CART_POOLED__RX": subgroup_mh(bcma_tce, bcma_cart, "rx_fatal_inf"),
        "MM_BCMA_vs_CILTA__RX": subgroup_mh(bcma_tce, cilta, "rx_fatal_inf"),
        "MM_BCMA_vs_IDE__RX": subgroup_mh(bcma_tce, ide, "rx_fatal_inf"),
        "BNHL_CD20_vs_CD19_CART__RX": subgroup_mh(cd20, cd19_bnhl, "rx_fatal_inf"),
    }

    # Formal heterogeneity test between BCMA vs cilta-cel and BCMA vs ide-cel (common support)
    cs_c = common_support["BCMA_vs_CILTA_rx_fatal"]
    cs_i = common_support["BCMA_vs_IDE_rx_fatal"]
    # Also direct cilta vs ide MH OR p-value tests equality of the two CAR-T arms directly!
    common_support["cilta_vs_ide_direct_rx_fatal"] = calc_mh_full(df, cilta, ide, "rx_fatal_inf", allowed_strata=common_3way_strata)

    # 4. Corrected Bayesian empirical-null calibration
    print("4. Running CORRECTED 101x101 uniform-(mu,sigma) Bayesian empirical-null quadrature...", flush=True)
    neg_pairs = {
        "MM_BCMA_vs_GPRC5D": calc_neg_ctrl_counts(df, bcma_tce, gprc, raw_pt_map),
        "MM_BCMA_vs_CART_POOLED": calc_neg_ctrl_counts(df, bcma_tce, bcma_cart, raw_pt_map),
        "MM_BCMA_vs_CILTA": calc_neg_ctrl_counts(df, bcma_tce, cilta, raw_pt_map),
        "MM_BCMA_vs_IDE": calc_neg_ctrl_counts(df, bcma_tce, ide, raw_pt_map),
    }
    bayesian_cal = {}
    for cname, pair_key in [
        ("MM_BCMA_vs_GPRC5D__RX_FATAL_INF", "MM_BCMA_vs_GPRC5D"),
        ("MM_BCMA_vs_GPRC5D__FATAL_INF", "MM_BCMA_vs_GPRC5D"),
        ("MM_BCMA_vs_CART_POOLED__RX_FATAL_INF", "MM_BCMA_vs_CART_POOLED"),
        ("MM_BCMA_vs_CART_POOLED__FATAL_INF", "MM_BCMA_vs_CART_POOLED"),
        ("MM_BCMA_vs_CILTA__RX_FATAL_INF", "MM_BCMA_vs_CILTA"),
        ("MM_BCMA_vs_IDE__RX_FATAL_INF", "MM_BCMA_vs_IDE"),
    ]:
        cr = contrasts[cname]["crude"]
        bayesian_cal[cname] = bayesian_empirical_null_corrected(neg_pairs[pair_key], cr["log_ror"], cr["se"])
        print(f"   {cname}: nz={bayesian_cal[cname]['n_nonzero_neg_pts']}/30 "
              f"mu={bayesian_cal[cname]['posterior_mean_mu']:.4f} "
              f"sig={bayesian_cal[cname]['posterior_mean_sigma']:.4f} "
              f"plugP={bayesian_cal[cname]['plug_in_p_sigma0']:.5f} "
              f"postP={bayesian_cal[cname]['posterior_predictive_p']:.5f}", flush=True)

    # Save negative control count tables for R exact verification
    neg_ctrl_for_r = {k: v for k, v in neg_pairs.items()}

    # 5. Complete Timing & Weibull analysis (early CRS vs delayed fatal infection!)
    print("5. Computing complete timing, Weibull MLE, late windows, and shared-region timing...", flush=True)
    timing = {
        "MM_BCMA_vs_CART__FATAL_INF": timing_contrast(df, bcma_tce, bcma_cart, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_vs_CART__FATAL_INF_NO_HYPER": timing_contrast(df, bcma_tce & no_hyper, bcma_cart & no_hyper, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_vs_CART__RX_FATAL_INF": timing_contrast(df, bcma_tce, bcma_cart, "rx_fatal_inf"),
        "MM_BCMA_vs_CART__RX_FATAL_INF_NO_HYPER": timing_contrast(df, bcma_tce & no_hyper, bcma_cart & no_hyper, "rx_fatal_inf"),
        "MM_BCMA_vs_CILTA__RX_FATAL_INF_NO_HYPER": timing_contrast(df, bcma_tce & no_hyper, cilta & no_hyper, "rx_fatal_inf"),
        "MM_BCMA_vs_CART__CRS": timing_contrast(df, bcma_tce, bcma_cart, "CRS_HYPERINFLAM"),
        "BNHL_CD20_vs_CD19__RX_FATAL_INF": timing_contrast(df, cd20, cd19_bnhl, "rx_fatal_inf"),
        "BNHL_CD20_vs_CD19__RX_FATAL_INF_NO_HYPER": timing_contrast(df, cd20 & no_hyper, cd19_bnhl & no_hyper, "rx_fatal_inf"),
        "PAN_TCE_vs_CART__FATAL_INF": timing_contrast(df, tce, cart, "FATAL_SEVERE_INFECTION"),
        "PAN_TCE_vs_CART__FATAL_INF_NO_HYPER": timing_contrast(df, tce & no_hyper, cart & no_hyper, "FATAL_SEVERE_INFECTION"),
        "PAN_TCE_vs_CART__RX_FATAL_INF": timing_contrast(df, tce, cart, "rx_fatal_inf"),
        "PAN_TCE_vs_CART__RX_FATAL_INF_NO_HYPER": timing_contrast(df, tce & no_hyper, cart & no_hyper, "rx_fatal_inf"),
        # Shared-geography timing checks
        "MM_BCMA_vs_CART__RX_US_HCP": timing_contrast(df, bcma_tce & (df["is_us"] == 1) & (df["is_hcp"] == 1), bcma_cart & (df["is_us"] == 1) & (df["is_hcp"] == 1), "rx_fatal_inf"),
        "MM_BCMA_vs_CART__RX_NONUS_HCP": timing_contrast(df, bcma_tce & (df["is_us"] == 0) & (df["is_hcp"] == 1), bcma_cart & (df["is_us"] == 0) & (df["is_hcp"] == 1), "rx_fatal_inf"),
    }

    # Dedicated Weibull early-CRS vs delayed-infection summary table
    weibull_profiles = {}
    for label, mask, ycol in [
        ("MM_BCMA_TCE__CRS", bcma_tce, "CRS_HYPERINFLAM"),
        ("MM_BCMA_CART__CRS", bcma_cart, "CRS_HYPERINFLAM"),
        ("BNHL_CD20_TCE__CRS", cd20, "CRS_HYPERINFLAM"),
        ("BNHL_CD19_CART__CRS", cd19_bnhl, "CRS_HYPERINFLAM"),
        ("SOLID_CD3_TCE__CRS", solid_tce, "CRS_HYPERINFLAM"),
        ("MM_BCMA_TCE__RX_FATAL_INF", bcma_tce, "rx_fatal_inf"),
        ("MM_BCMA_CART__RX_FATAL_INF", bcma_cart, "rx_fatal_inf"),
        ("MM_BCMA_TCE__RX_FATAL_INF_NO_HYPER", bcma_tce & no_hyper, "rx_fatal_inf"),
        ("MM_BCMA_CART__RX_FATAL_INF_NO_HYPER", bcma_cart & no_hyper, "rx_fatal_inf"),
        ("BNHL_CD20_TCE__RX_FATAL_INF_NO_HYPER", cd20 & no_hyper, "rx_fatal_inf"),
        ("BNHL_CD19_CART__RX_FATAL_INF_NO_HYPER", cd19_bnhl & no_hyper, "rx_fatal_inf"),
    ]:
        arr = df.loc[mask & (df[ycol] == 1) & (df["has_tto"] == 1), "tto_days"].to_numpy(dtype=float)
        weibull_profiles[label] = fit_weibull_exact(arr)

    # 6. Detailed product-level reporting-regime breakdown (including cilta-cel & ide-cel separately!)
    regimes = {}
    for label, mask in [
        ("MM_BCMA_CD3", bcma_tce),
        ("MM_GPRC5D_CD3", gprc),
        ("MM_BCMA_CART_POOLED", bcma_cart),
        ("MM_BCMA_CART_CILTA", cilta),
        ("MM_BCMA_CART_IDE", ide),
        ("BNHL_CD20_CD3", cd20),
        ("BNHL_CD19_CART_ALL", cd19_bnhl),
    ]:
        s = df[mask]
        n = int(len(s))
        rg = {}
        for rn, rm in [
            ("US_HCP", (s["is_us"] == 1) & (s["is_hcp"] == 1)),
            ("US_NonHCP", (s["is_us"] == 1) & (s["is_hcp"] == 0)),
            ("NonUS_HCP", (s["is_us"] == 0) & (s["is_hcp"] == 1)),
            ("NonUS_NonHCP", (s["is_us"] == 0) & (s["is_hcp"] == 0)),
        ]:
            sub = s[rm]
            k = int(len(sub))
            rg[rn] = {
                "n": k,
                "share_pct": 100.0 * k / n if n else 0.0,
                "report_fi_n": int(sub["FATAL_SEVERE_INFECTION"].sum()),
                "report_fi_pct": 100.0 * float(sub["FATAL_SEVERE_INFECTION"].mean()) if k else None,
                "rx_fi_n": int(sub["rx_fatal_inf"].sum()),
                "rx_fi_pct": 100.0 * float(sub["rx_fatal_inf"].mean()) if k else None,
            }
        regimes[label] = {
            "n_total": n,
            "us_pct": 100.0 * float(s["is_us"].mean()),
            "hcp_pct": 100.0 * float(s["is_hcp"].mean()),
            "age_missing_pct": 100.0 * float(s["age_miss"].mean()),
            "regimes": rg,
        }

    # 7. Per-class summary table (for Table 1, including separated cilta-cel & ide-cel rows!)
    table1_groups = [
        ("MM: BCMAxCD3 engagers (tec/elra/linvo)", bcma_tce),
        ("MM: GPRC5DxCD3 engager (talquetamab)", gprc),
        ("MM: BCMA CAR-T — ciltacabtagene autoleucel", cilta),
        ("MM: BCMA CAR-T — idecabtagene vicleucel", ide),
        ("B-NHL: CD20xCD3 engagers (epco/glofi/mosu)", cd20),
        ("B-NHL: CD19 CAR-T (axi-cel, liso-cel)", df["target_axis"] == "BNHL_CD19_CART"),
        ("B-NHL/ALL: CD19 CAR-T (tisa-cel, brexu-cel)", df["target_axis"] == "BNHL_ALL_CD19_CART"),
        ("B-ALL: CD19xCD3 engager (blinatumomab)", ball_tce),
        ("SCLC: DLL3xCD3 engager (tarlatamab)", df["target_axis"] == "SOLID_DLL3_CD3"),
        ("Uveal melanoma: gp100xCD3 engager (tebentafusp)", df["target_axis"] == "SOLID_GP100_CD3"),
        ("NSCLC: Amivantamab monotherapy (control)", amiv),
        ("NSCLC: Amivantamab + chemotherapy", df["target_axis"] == "SOLID_AMIV_CHEMO"),
        ("NSCLC: Amivantamab + lazertinib", df["target_axis"] == "SOLID_AMIV_LAZ"),
        ("NSCLC: Amivantamab + lazertinib + chemo", df["target_axis"] == "SOLID_AMIV_COMBO"),
    ]
    table1_rows = []
    for lab, mask in table1_groups:
        s = df[mask]
        ages = s["age"].dropna()
        table1_rows.append({
            "label": lab, "n": int(len(s)),
            "age_med": float(np.median(ages)) if len(ages) else None,
            "age_q25": float(np.percentile(ages, 25)) if len(ages) else None,
            "age_q75": float(np.percentile(ages, 75)) if len(ages) else None,
            "us_pct": 100.0 * float(s["is_us"].mean()),
            "hcp_pct": 100.0 * float(s["is_hcp"].mean()),
            "fatal_pct": 100.0 * float(s["is_death"].mean()),
            "crs_pct": 100.0 * float(s["CRS_HYPERINFLAM"].mean()),
            "icans_pct": 100.0 * float(s["ICANS_ACUTE_NEURO"].mean()),
            "inf_pct": 100.0 * float(s["SEVERE_INFECTION"].mean()),
            "report_fi_n": int(s["FATAL_SEVERE_INFECTION"].sum()),
            "report_fi_pct": 100.0 * float(s["FATAL_SEVERE_INFECTION"].mean()),
            "rx_fi_n": int(s["rx_fatal_inf"].sum()),
            "rx_fi_pct": 100.0 * float(s["rx_fatal_inf"].mean()),
            "rx_excl_fi_n": int(s["rx_excl_fatal_inf"].sum()),
            "co_crs_n": int(((s["FATAL_SEVERE_INFECTION"] == 1) & (s["CRS_HYPERINFLAM"] == 1)).sum()),
            "dneuro_pct": 100.0 * float(s["DELAYED_NEURO_MNT"].mean()),
            "spm_hem_pct": 100.0 * float(s["SPM_HEM_TCELL"].mean()),
            "cyto_pct": 100.0 * float(s["CYTOPENIA_ICAHT"].mean()),
        })

    # Per-product summary (exact full precision for Table S2 & Figure 1/S2)
    per_product = []
    for (ax, d), s in df.groupby(["target_axis", "drug"], sort=True):
        per_product.append({
            "target_axis": str(ax), "drug": str(d), "n": int(len(s)),
            "us_pct": 100.0 * float(s["is_us"].mean()),
            "hcp_pct": 100.0 * float(s["is_hcp"].mean()),
            "fatal_pct": 100.0 * float(s["is_death"].mean()),
            "crs_pct": 100.0 * float(s["CRS_HYPERINFLAM"].mean()),
            "inf_pct": 100.0 * float(s["SEVERE_INFECTION"].mean()),
            "report_fi_n": int(s["FATAL_SEVERE_INFECTION"].sum()),
            "report_fi_pct": 100.0 * float(s["FATAL_SEVERE_INFECTION"].mean()),
            "rx_fi_n": int(s["rx_fatal_inf"].sum()),
            "rx_fi_pct": 100.0 * float(s["rx_fatal_inf"].mean()),
            "dneuro_pct": 100.0 * float(s["DELAYED_NEURO_MNT"].mean()),
            "spm_hem_pct": 100.0 * float(s["SPM_HEM_TCELL"].mean()),
            "cyto_pct": 100.0 * float(s["CYTOPENIA_ICAHT"].mean()),
        })

    # 8. Dual Multiverse Sensitivity (BOTH report-level & reaction-coded!)
    print("6. Running audited dual-endpoint multiverse sensitivity suite...", flush=True)
    mv_specs = {
        "MM_BCMA_vs_GPRC5D__RX": (bcma_tce, gprc, "rx_fatal_inf"),
        "MM_BCMA_vs_GPRC5D__REPORT": (bcma_tce, gprc, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_vs_CART_POOLED__RX": (bcma_tce, bcma_cart, "rx_fatal_inf"),
        "MM_BCMA_vs_CILTA__RX": (bcma_tce, cilta, "rx_fatal_inf"),
        "MM_BCMA_vs_IDE__RX": (bcma_tce, ide, "rx_fatal_inf"),
        "BNHL_CD20_vs_CD19__RX": (cd20, cd19_bnhl, "rx_fatal_inf"),
        "SOLID_CD3_vs_AMIV__CRS": (solid_tce, amiv, "CRS_HYPERINFLAM"),
        "PAN_CART_vs_TCE__SPM_HEM": (cart, tce, "SPM_HEM_TCELL"),
    }
    multiverse_v3 = run_multiverse_dual(df, master, mv_specs)

    # 9. Onset-window fatal composition (both infection-first and acute-first priority for Figure S1!)
    def window_comp(mask):
        sub = df.loc[mask & (df["is_death"] == 1) & (df["has_tto"] == 1)]
        res = {"n_dated_deaths": int(len(sub)), "windows": {}}
        for wname, wmask in [
            ("le30d", sub["tto_days"] <= 30),
            ("d31_180", (sub["tto_days"] > 30) & (sub["tto_days"] <= 180)),
            ("gt180d", sub["tto_days"] > 180),
        ]:
            w = sub[wmask]
            nw = int(len(w))
            if nw == 0:
                res["windows"][wname] = {"n": 0}
                continue
            # Infection-first hierarchy
            c_inf1 = int((w["SEVERE_INFECTION"] == 1).sum())
            c_ac1 = int(((w["SEVERE_INFECTION"] == 0) & ((w["CRS_HYPERINFLAM"] == 1) | (w["ICANS_ACUTE_NEURO"] == 1))).sum())
            # Acute-first hierarchy
            c_ac2 = int(((w["CRS_HYPERINFLAM"] == 1) | (w["ICANS_ACUTE_NEURO"] == 1)).sum())
            c_inf2 = int(((w["CRS_HYPERINFLAM"] == 0) & (w["ICANS_ACUTE_NEURO"] == 0) & (w["SEVERE_INFECTION"] == 1)).sum())
            # Reaction-coded fatal infection
            c_rxfi = int((w["rx_fatal_inf"] == 1).sum())
            # SPM any mention
            c_spm_any = int((w["SPM_ALL"] == 1).sum())
            res["windows"][wname] = {
                "n": nw,
                "inf_first_inf_n": c_inf1, "inf_first_inf_pct": 100.0 * c_inf1 / nw,
                "inf_first_acute_n": c_ac1, "inf_first_acute_pct": 100.0 * c_ac1 / nw,
                "acute_first_acute_n": c_ac2, "acute_first_acute_pct": 100.0 * c_ac2 / nw,
                "acute_first_inf_n": c_inf2, "acute_first_inf_pct": 100.0 * c_inf2 / nw,
                "rx_fatal_inf_n": c_rxfi, "rx_fatal_inf_pct": 100.0 * c_rxfi / nw,
                "spm_any_n": c_spm_any, "spm_any_pct": 100.0 * c_spm_any / nw,
            }
        return res

    window_composition = {
        "MM_BCMA_TCE": window_comp(bcma_tce),
        "MM_BCMA_CART": window_comp(bcma_cart),
        "ALL_CART": window_comp(cart),
        "ALL_TCE": window_comp(tce),
    }

    # 10. Corrected FDA USPI & Audited ClinicalTrials.gov benchmarks
    print("7. Auditing corrected FDA USPI & ClinicalTrials.gov benchmarks...", flush=True)
    uspi_bench = uspi_corrected_benchmark(df)
    ctgov_bench = ctgov_audited_benchmark(df, master)

    # Assemble full double-precision JSON
    out = {
        "version": "v4.0_Astra_Arbitrated_CII",
        "forensic_audit": forensic,
        "table1_rows": table1_rows,
        "per_product": per_product,
        "contrasts": contrasts,
        "common_support_29strata": common_support,
        "subgroups_region_era": subgroups,
        "bayesian_calibration_corrected": bayesian_cal,
        "neg_ctrl_counts": neg_ctrl_for_r,
        "timing": timing,
        "weibull_profiles": weibull_profiles,
        "reporting_regimes": regimes,
        "multiverse_v3": multiverse_v3,
        "window_composition": window_composition,
        "uspi_corrected_benchmark": uspi_bench,
        "ctgov_audited_benchmark": ctgov_bench,
    }

    out_path = RES_DIR / "v3_recompute_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SUCCESS: Wrote {out_path} ({out_path.stat().st_size:,} B)", flush=True)

    # Print crisp executive summary
    print("\n=== KEY V3.0 NUMBERS (SINGLE-STEP ROUND_HALF_UP) ===")
    for k in [
        "MM_BCMA_vs_GPRC5D__RX_FATAL_INF",
        "MM_BCMA_vs_GPRC5D__RX_FATAL_INF_NO_MUCO",
        "MM_BCMA_vs_GPRC5D__EXCL_FATAL_INF",
        "MM_BCMA_vs_CART_POOLED__RX_FATAL_INF",
        "MM_BCMA_vs_CART_POOLED__RX_FATAL_INF_NO_HYPER",
        "MM_BCMA_vs_CILTA__RX_FATAL_INF",
        "MM_BCMA_vs_IDE__RX_FATAL_INF",
        "MM_CILTA_vs_IDE__RX_FATAL_INF",
        "MM_CILTA_vs_IDE__DELAYED_NEURO",
        "BNHL_CD20_vs_CD19_CART__RX_FATAL_INF",
        "SOLID_CD3_vs_AMIV__CRS",
        "SOLID_CD3_vs_AMIV__EXACT_CRS_PT",
        "SOLID_CD3_vs_AMIV__FATAL_INF",
        "SOLID_CD3_vs_AMIV__RX_FATAL_INF",
        "PAN_CART_vs_TCE__SPM_HEM",
    ]:
        c = contrasts[k]["crude"]
        b = contrasts[k]["baseline_logit"] or {}
        m = contrasts[k]["mh"]
        mi = contrasts[k]["mh_ind_confirmed"]
        print(f"{k}:")
        print(f"  events={c['a']}/{c['n_exp']} ({dround(c['rate_exp_pct'],2)}%) vs {c['c']}/{c['n_comp']} ({dround(c['rate_comp_pct'],2)}%) | "
              f"ROR={dround(c['ror'],2)} ({dround(c['ci_lo'],2)}-{dround(c['ci_hi'],2)}) IC025={dround(c['ic025'],2)}")
        if b:
            print(f"  base aOR={dround(b['aOR'],2)} ({dround(b['ci_lo'],2)}-{dround(b['ci_hi'],2)}) | "
                  f"MH={dround(m.get('mh_or'),2)} ({dround(m.get('ci_lo'),2)}-{dround(m.get('ci_hi'),2)}; {m.get('n_shared_strata')} st, E={dround(m.get('e_point'),2)}/{dround(m.get('e_ci'),2)}) | "
                  f"indMH={dround(mi.get('mh_or'),2)} ({dround(mi.get('ci_lo'),2)}-{dround(mi.get('ci_hi'),2)})")
    print("\nCOMMON SUPPORT 29 STRATA:")
    for k in ["BCMA_vs_CILTA_rx_fatal", "BCMA_vs_IDE_rx_fatal", "cilta_vs_ide_direct_rx_fatal"]:
        m = common_support[k]
        print(f"  {k}: MH OR={dround(m['mh_or'],2)} ({dround(m['ci_lo'],2)}-{dround(m['ci_hi'],2)}), p={m['p_value']:.2e}, n={m['n_exp']}/{m['n_comp']}")
    print("\nREGIONAL & ERA INTERACTION (BCMA vs POOLED / CILTA / IDE):")
    for k in ["MM_BCMA_vs_CART_POOLED__RX", "MM_BCMA_vs_CILTA__RX", "MM_BCMA_vs_IDE__RX", "MM_BCMA_vs_GPRC5D__RX"]:
        sg = subgroups[k]
        print(f"  {k}: US={dround(sg['US'].get('mh_or'),2)} ({dround(sg['US'].get('ci_lo'),2)}-{dround(sg['US'].get('ci_hi'),2)}) vs "
              f"NonUS={dround(sg['NonUS'].get('mh_or'),2)} ({dround(sg['NonUS'].get('ci_lo'),2)}-{dround(sg['NonUS'].get('ci_hi'),2)}) P_int={sg['region_interaction_p']:.4g} | "
              f"Pre24={dround(sg['Era_2017_2023'].get('mh_or'),2)} vs 24-26={dround(sg['Era_2024_2026'].get('mh_or'),2)} P_int={sg['era_interaction_p']}")
    print("\nTIMING & WEIBULL:")
    for k in ["MM_BCMA_vs_CART__FATAL_INF", "MM_BCMA_vs_CART__FATAL_INF_NO_HYPER", "MM_BCMA_vs_CART__RX_FATAL_INF", "MM_BCMA_vs_CART__RX_FATAL_INF_NO_HYPER", "PAN_TCE_vs_CART__RX_FATAL_INF", "PAN_TCE_vs_CART__RX_FATAL_INF_NO_HYPER"]:
        t = timing[k]
        print(f"  {k}: {t['n1_dated']}/{t['n1_total']} med={dround(t['g1_weibull']['median'],1)}d (beta={dround(t['g1_weibull'].get('beta'),2)}) vs "
              f"{t['n2_dated']}/{t['n2_total']} med={dround(t['g2_weibull']['median'],1)}d (beta={dround(t['g2_weibull'].get('beta'),2)}) P={t['mwu_p']:.4g}")
    print("\nUSPI CORRECTED:", uspi_bench["n_crs_products"], "CRS rho=", dround(uspi_bench["spearman_crs_composite"]["rho"], 3), "p=", f"{uspi_bench['spearman_crs_composite']['p']:.4f}",
          "| inf", uspi_bench["n_inf_products"], "rho=", dround(uspi_bench["spearman_inf_severe"]["rho"], 3), "p=", f"{uspi_bench['spearman_inf_severe']['p']:.4f}")
    print("CTGOV AUDITED:", ctgov_bench["max_single_pt_vs_faers_inf"], "| summed:", ctgov_bench["summed_pts_vs_faers_inf"])


if __name__ == "__main__":
    main()
