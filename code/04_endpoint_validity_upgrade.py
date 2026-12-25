#!/usr/bin/env python3
"""
Endpoint-validity, reporting-stratum, and trial-arm audit for T-Cell Redirecting Therapy Pharmacovigilance Study.

Recomputes, from the frozen public ICSRs and the pre-specified cohort:
  1. Reaction-outcome fatal infection (MedDRA outcome code 5), versus report-level
     death plus any infection term.
  2. Onset comparisons after removing co-coded CRS/ICANS, plus missing-onset bounds.
  3. Baseline-only logistic odds ratios (rescue medicines omitted) and
     country x year x reporter Mantel-Haenszel odds ratios.
  4. Posterior predictive tail probabilities that integrate the empirical-null prior.
  5. Single-arm trial denominators that drop control and retreatment cohorts.
  6. The 37 amivantamab triple-combination reports omitted from the product table.

Does not replace the pre-specified report-level estimates. Writes
endpoint_validity_upgrade into master_results.json.
"""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special, stats

ARTICLE_DIR = Path(__file__).resolve().parents[2]
CODE = ARTICLE_DIR / "_WORK" / "02_code" / "02_analyze_full.py"
RES = ARTICLE_DIR / "_WORK" / "03_results"
RAW = ARTICLE_DIR / "_WORK" / "01_raw_data"
BY_DRUG = RAW / "primary" / "icsr_by_drug"

spec = importlib.util.spec_from_file_location("pv_analyze", CODE)
p02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p02)


def r3(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), 3)


def r4(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), 4)


def load_cohort():
    df = pd.read_csv(RES / "primary_cohort_dedup_ps.csv.gz")
    df["id"] = df["id"].astype(str)
    return df


def reaction_flags_for_cohort(ids):
    """Latest-version reaction outcomes for cohort safety report identifiers."""
    import gzip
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
                crs_out = []
                icans_out = []
                for rx in rec.get("reacts") or []:
                    pt = str(rx.get("pt") or "").strip().lower()
                    if not pt:
                        continue
                    out = str(rx.get("out") or "")
                    if pt in p02.SEVERE_INFECTION_PTS:
                        inf_out.append(out)
                    if pt in p02.CRS_HYPERINFLAM_PTS:
                        crs_out.append(out)
                    if pt in p02.ICANS_ACUTE_NEURO_PTS:
                        icans_out.append(out)
                best[rid] = ((ver, rcd), inf_out, crs_out, icans_out)
    rows = []
    for rid, (_k, inf_out, crs_out, icans_out) in best.items():
        fatal_inf = int(any(o == "5" for o in inf_out))
        nonfatal_inf = int(any(o in {"1", "2", "3", "4"} for o in inf_out))
        unknown_only = int(bool(inf_out) and not fatal_inf and not nonfatal_inf)
        rows.append({
            "id": rid,
            "rx_fatal_inf": fatal_inf,
            "rx_nonfatal_inf": nonfatal_inf,
            "rx_unknown_inf": unknown_only,
            "rx_n_inf": int(len(inf_out)),
            "rx_fatal_crs": int(any(o == "5" for o in crs_out)),
            "rx_fatal_icans": int(any(o == "5" for o in icans_out)),
        })
    return pd.DataFrame(rows)


def classify_legacy_fatal_infection(df):
    leg = df["FATAL_SEVERE_INFECTION"] == 1
    n = int(leg.sum())
    crs = leg & (df["CRS_HYPERINFLAM"] == 1)
    icans = leg & (df["ICANS_ACUTE_NEURO"] == 1)
    either = leg & ((df["CRS_HYPERINFLAM"] == 1) | (df["ICANS_ACUTE_NEURO"] == 1))
    neither = leg & (df["CRS_HYPERINFLAM"] == 0) & (df["ICANS_ACUTE_NEURO"] == 0)
    coded = leg & (df["rx_fatal_inf"] == 1)
    nonfatal = leg & (df["rx_fatal_inf"] == 0) & (df["rx_nonfatal_inf"] == 1)
    unknown = leg & (df["rx_fatal_inf"] == 0) & (df["rx_nonfatal_inf"] == 0)

    def pack(mask):
        return {"n": int(mask.sum()), "pct_of_legacy": round(100.0 * float(mask.sum()) / n, 2) if n else 0.0}

    by_axis = {}
    for axis, sub in df.groupby("target_axis"):
        m = sub["FATAL_SEVERE_INFECTION"] == 1
        nn = int(m.sum())
        by_axis[str(axis)] = {
            "n_reports": int(len(sub)),
            "legacy_fatal_inf_n": nn,
            "legacy_fatal_inf_pct": round(100.0 * nn / len(sub), 2) if len(sub) else 0.0,
            "reaction_coded_fatal_inf_n": int(((sub["rx_fatal_inf"] == 1)).sum()),
            "reaction_coded_fatal_inf_pct": round(100.0 * float((sub["rx_fatal_inf"] == 1).mean()), 2),
            "legacy_without_crs_icans_n": int((m & (sub["CRS_HYPERINFLAM"] == 0) & (sub["ICANS_ACUTE_NEURO"] == 0)).sum()),
            "legacy_with_crs_n": int((m & (sub["CRS_HYPERINFLAM"] == 1)).sum()),
        }
    return {
        "definition_legacy": "Report-level death flag or any reaction outcome 5, plus any severe-infection preferred term, regardless of that term's own outcome.",
        "definition_reaction_coded": "At least one severe-infection preferred term coded with reaction outcome 5 (fatal). Outcome 6 and blank outcomes are unknown, not fatal.",
        "legacy_fatal_infection_n": n,
        "co_coded_crs_n": pack(crs),
        "co_coded_icans_n": pack(icans),
        "co_coded_crs_or_icans_n": pack(either),
        "no_crs_no_icans_n": pack(neither),
        "reaction_outcome_fatal_among_legacy_n": pack(coded),
        "explicit_nonfatal_infection_outcome_n": pack(nonfatal),
        "unknown_infection_outcome_n": pack(unknown),
        "reaction_coded_fatal_infection_in_cohort_n": int((df["rx_fatal_inf"] == 1).sum()),
        "by_axis": by_axis,
    }


def mwu_block(x1, x2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x2 = x2[np.isfinite(x2)]
    out = {"n1": int(len(x1)), "n2": int(len(x2)), "evaluable": False}
    if len(x1) < 5 or len(x2) < 5:
        return out
    _u, p = stats.mannwhitneyu(x1, x2, alternative="two-sided")
    out.update({
        "evaluable": True,
        "med1": round(float(np.median(x1)), 1),
        "med2": round(float(np.median(x2)), 1),
        "iqr1": [round(float(np.percentile(x1, 25)), 1), round(float(np.percentile(x1, 75)), 1)],
        "iqr2": [round(float(np.percentile(x2, 25)), 1), round(float(np.percentile(x2, 75)), 1)],
        "mwu_p": float(p),
    })
    return out


def onset_bundle(df, mask1, mask2, outcome_col):
    s1 = df.loc[mask1 & (df[outcome_col] == 1)]
    s2 = df.loc[mask2 & (df[outcome_col] == 1)]
    c1 = s1.loc[s1["has_tto"] == 1, "tto_days"].to_numpy()
    c2 = s2.loc[s2["has_tto"] == 1, "tto_days"].to_numpy()
    miss1 = int((s1["has_tto"] == 0).sum())
    miss2 = int((s2["has_tto"] == 0).sum())
    complete = mwu_block(c1, c2)
    # Bounds use day 7 and day 180, inside the pre-specified 0-3650 day window.
    null_favor = mwu_block(np.r_[c1, np.full(miss1, 7.0)], np.r_[c2, np.full(miss2, 180.0)])
    signal_favor = mwu_block(np.r_[c1, np.full(miss1, 180.0)], np.r_[c2, np.full(miss2, 7.0)])
    return {
        "n1_outcome": int(len(s1)),
        "n2_outcome": int(len(s2)),
        "n1_with_onset": int(len(c1)),
        "n2_with_onset": int(len(c2)),
        "n1_missing_onset": miss1,
        "n2_missing_onset": miss2,
        "completeness_1": round(len(c1) / len(s1), 3) if len(s1) else None,
        "completeness_2": round(len(c2) / len(s2), 3) if len(s2) else None,
        "complete_case": complete,
        "missing_set_to_day7_vs_day180": null_favor,
        "missing_set_to_day180_vs_day7": signal_favor,
        "note": "One case-level event date is applied to every reaction. Day-7 versus day-180 assignment is a missing-onset bound, not an imputed clinical course.",
    }


def mantel_haenszel(df, mask_exp, mask_comp, ycol, extra_mask=None):
    use = mask_exp | mask_comp
    if extra_mask is not None:
        use = use & extra_mask
    sub = df.loc[use, ["ctry", "year", "is_hcp", ycol]].copy()
    sub["exp"] = mask_exp.loc[sub.index].astype(int)
    sub["year_i"] = sub["year"].fillna(-1).astype(int)
    sub["ctry"] = sub["ctry"].fillna("UNK").astype(str)
    sub["is_hcp"] = sub["is_hcp"].fillna(0).astype(int)
    R = S = 0.0
    sum_pr = sum_ps_qr = sum_qs = 0.0
    n_strata = 0
    n_exp = n_comp = events_exp = events_comp = 0
    for _, g in sub.groupby(["ctry", "year_i", "is_hcp"], sort=False):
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
        n_exp += int(len(e))
        n_comp += int(len(c))
        events_exp += int(a)
        events_comp += int(cc)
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
    z = log_or / se
    return {
        "evaluable": True,
        "n_shared_strata": n_strata,
        "n_exp_in_shared_strata": n_exp,
        "n_comp_in_shared_strata": n_comp,
        "events_exp": events_exp,
        "events_comp": events_comp,
        "mh_or": round(math.exp(log_or), 3),
        "ci_lo": round(math.exp(log_or - 1.96 * se), 3),
        "ci_hi": round(math.exp(log_or + 1.96 * se), 3),
        "p_value": float(2.0 * stats.norm.sf(abs(z))),
    }


def fit_pair(df, mask_exp, mask_comp, ycol, include_comeds):
    sub = df.loc[mask_exp | mask_comp].copy()
    sub["_exp"] = mask_exp.loc[sub.index].astype(int)
    return p02.fit_adjusted_logistic(sub, "_exp", ycol, include_comeds=include_comeds)


def crude_ror(df, mask_exp, mask_comp, ycol):
    e = df.loc[mask_exp, ycol]
    c = df.loc[mask_comp, ycol]
    a = int(e.sum())
    cc = int(c.sum())
    st = p02.calc_ror_ic(a, int(len(e) - a), cc, int(len(c) - cc))
    return {
        "a": a, "n_exp": int(len(e)), "rate_exp_pct": st["rate_exp_pct"],
        "c": cc, "n_comp": int(len(c)), "rate_comp_pct": st["rate_comp_pct"],
        "ror": st["ror"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
        "log_ror": st["log_ror"], "se": st["se"], "p_raw": st["p_raw"],
    }


def contrast_block(df, mask_exp, mask_comp, ycol):
    crude = crude_ror(df, mask_exp, mask_comp, ycol)
    base = fit_pair(df, mask_exp, mask_comp, ycol, include_comeds=False)
    comed = fit_pair(df, mask_exp, mask_comp, ycol, include_comeds=True)
    mh = mantel_haenszel(df, mask_exp, mask_comp, ycol)
    mh_ind = mantel_haenszel(df, mask_exp, mask_comp, ycol, extra_mask=(df["ind_confirmed"] == 1))
    base_ind = None
    if int((mask_exp & (df["ind_confirmed"] == 1)).sum()) >= 30 and int((mask_comp & (df["ind_confirmed"] == 1)).sum()) >= 30:
        base_ind = fit_pair(df[df["ind_confirmed"] == 1], mask_exp[df["ind_confirmed"] == 1], mask_comp[df["ind_confirmed"] == 1], ycol, False)
    return {
        "crude": crude,
        "baseline_logit": base,
        "comedication_logit": comed,
        "mantel_haenszel_country_year_reporter": mh,
        "mantel_haenszel_indication_confirmed": mh_ind,
        "baseline_logit_indication_confirmed": base_ind,
    }


def neg_loglik_factory(neg_stats):
    nz = [x for x in neg_stats if (x["a"] + x["c"]) >= 1]
    a_arr = np.array([x["a"] for x in nz], dtype=float)
    m_arr = np.array([x["a"] + x["c"] for x in nz], dtype=float)
    n1 = float(nz[0]["n_exp"])
    n0 = float(nz[0]["n_comp"])
    offset = math.log(max(n1, 1.0) / max(n0, 1.0))
    gh_x, gh_w = np.polynomial.hermite.hermgauss(41)
    log_gh_w = np.log(gh_w) - 0.5 * math.log(math.pi)
    sqrt2_x = math.sqrt(2.0) * gh_x
    log_comb = special.gammaln(m_arr + 1.0) - special.gammaln(a_arr + 1.0) - special.gammaln(m_arr - a_arr + 1.0)

    def neg_loglik(mu, log_sig):
        sig = math.exp(np.clip(log_sig, -8.0, 1.0))
        theta = mu + sig * sqrt2_x[None, :]
        eta = np.clip(offset + theta, -30.0, 30.0)
        log_p = -np.logaddexp(0.0, -eta)
        log_1mp = -np.logaddexp(0.0, eta)
        ll_kq = log_comb[:, None] + a_arr[:, None] * log_p + (m_arr - a_arr)[:, None] * log_1mp + log_gh_w[None, :]
        ll_k = special.logsumexp(ll_kq, axis=1)
        neg_log_prior = 0.5 * (mu / 1.0) ** 2 + 0.5 * (sig / 0.35) ** 2
        return float(-np.sum(ll_k) + neg_log_prior)

    return neg_loglik, len(nz)


def posterior_predictive(neg_stats, log_ror, se):
    nll_fn, n_used = neg_loglik_factory(neg_stats)
    mus = np.linspace(-1.2, 1.2, 49)
    logsigs = np.concatenate([[-8.0], np.linspace(-3.5, 0.0, 36)])
    nll = np.empty((len(mus), len(logsigs)))
    for i, mu in enumerate(mus):
        for j, ls in enumerate(logsigs):
            nll[i, j] = nll_fn(float(mu), float(ls))
    w = np.exp(-(nll - np.min(nll)))
    w /= w.sum()
    pp = 0.0
    sig_mean = 0.0
    mu_mean = 0.0
    for i, mu in enumerate(mus):
        for j, ls in enumerate(logsigs):
            sig = 0.0 if ls <= -7.5 else float(math.exp(ls))
            se_cal = math.sqrt(se ** 2 + sig ** 2)
            z = (log_ror - mu) / se_cal if se_cal > 0 else 0.0
            p = float(2.0 * stats.norm.sf(abs(z)))
            pp += float(w[i, j]) * p
            sig_mean += float(w[i, j]) * sig
            mu_mean += float(w[i, j]) * float(mu)
    # Plug-in at posterior mean of mu with sigma fixed at 0, for comparison
    z0 = (log_ror - mu_mean) / se if se > 0 else 0.0
    return {
        "n_nonzero_negative_controls": n_used,
        "posterior_mean_mu": r4(mu_mean),
        "posterior_mean_sigma": r4(sig_mean),
        "posterior_predictive_two_sided_p": float(pp),
        "plug_in_p_at_posterior_mean_mu_sigma0": float(2.0 * stats.norm.sf(abs(z0))),
        "prior": "mu ~ Normal(0, 1); sigma ~ HalfNormal(0.35); conditional binomial likelihood, 41-point Gauss-Hermite",
    }


def multiverse_audit(master):
    infection_ids = {
        "MM_BCMA_TCE_vs_GPRC5D_TCE__FATAL_INF",
        "MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF",
        "BNHL_CD20_TCE_vs_CD19_CART__FATAL_INF",
    }
    out = {}
    for fid, md in master["multiverse_28specs"].items():
        primary = None
        for sr in md["specs"]:
            if sr["spec"].startswith("S01") and sr.get("or") is not None:
                primary = sr["or"]
                break
        kept = []
        excluded = []
        for sr in md["specs"]:
            reason = None
            if sr["spec"].startswith("S21") and fid not in infection_ids:
                reason = "Non-infection outcome; a non-COVID restriction duplicates the primary specification"
            elif sr.get("note", "").startswith("Not applicable"):
                reason = sr["note"]
            elif sr.get("note", "").startswith("Zero events"):
                reason = sr["note"]
            elif sr.get("a") == 0 and sr.get("c") == 0:
                reason = "Zero events in both arms"
            elif sr.get("or") is None:
                reason = sr.get("note") or "Not evaluable"
            if reason and not (sr.get("or") is not None and reason is None):
                if sr.get("or") is None or reason.startswith("Non-infection") or reason.startswith("Zero") or "duplicates" in reason or "continuity" in reason:
                    # S21 for non-infection may still carry a duplicated OR in an unpatched file
                    if sr["spec"].startswith("S21") and fid not in infection_ids:
                        excluded.append({"spec": sr["spec"], "reason": "Non-infection outcome; non-COVID specification duplicates the primary specification", "or_ignored": sr.get("or")})
                        continue
                    if (sr.get("a") == 0 and sr.get("c") == 0) or (sr.get("note") or "").startswith("Zero events"):
                        excluded.append({"spec": sr["spec"], "reason": "Zero events in both arms; continuity correction discarded", "or_ignored": sr.get("or")})
                        continue
                    if sr.get("or") is None:
                        excluded.append({"spec": sr["spec"], "reason": reason})
                        continue
            kept.append(sr)
        same = 0
        sig = 0
        ors = []
        if primary:
            for sr in kept:
                if sr.get("or") is None:
                    continue
                ors.append(sr["or"])
                if (sr["or"] > 1.0) == (primary > 1.0):
                    same += 1
                    if sr.get("p") is not None and sr["p"] < 0.05:
                        sig += 1
        out[fid] = {
            "label": md["label"],
            "n_evaluable": len(ors),
            "n_same_direction": same,
            "n_sig_p05_same_direction": sig,
            "median_or": r3(float(np.median(ors))) if ors else None,
            "n_excluded": len(excluded),
            "excluded": excluded,
        }
    return out


def _arm_text(g):
    return (str(g.get("title") or "") + " " + str(g.get("description") or "")).lower()


def _is_excluded_arm(text):
    hard = (
        "pre-crossover", "pre crossover", "standard of care", "soc arm",
        "comparator", "control arm", "placebo", "retreatment", "re-treatment",
        "investigator choice", "physician's choice", "physician choice",
    )
    return any(h in text for h in hard)


DRUG_ALIASES = {
    "lisocabtagene maraleucel": ("liso-cel", "lisocel", "jcar017", "jcar-017"),
    "idecabtagene vicleucel": ("ide-cel", "idecel", "bb2121"),
    "tisagenlecleucel": ("tisa-cel", "tisacel", "ctl019"),
    "ciltacabtagene autoleucel": ("cilta-cel", "ciltacel", "jnj-68284528"),
    "axicabtagene ciloleucel": ("axi-cel", "axicel"),
    "brexucabtagene autoleucel": ("brexu-cel", "brexucel", "kte-x19"),
}


def _mentions_drug(text, drug):
    brand = p02.DRUG_INFO[drug]["brand"].lower()
    generic = drug.split()[0].lower()
    aliases = DRUG_ALIASES.get(drug, ())
    return generic in text or brand in text or any(a in text for a in aliases)


def audit_trials(df):
    trials = json.loads((RAW / "validation" / "pivotal_trials_ctgov_full_ae.json").read_text(encoding="utf-8"))
    parsed = []
    for tr in trials:
        if not tr.get("hasResults") or not tr.get("eventGroups"):
            continue
        drug = tr["drug"]
        eg = tr["eventGroups"]
        eligible = []
        excluded = []
        for idx, g in enumerate(eg):
            text = _arm_text(g)
            title = str(g.get("title") or "")
            if "total" in title.lower():
                excluded.append({"title": title, "reason": "Aggregate total row"})
                continue
            if _is_excluded_arm(text):
                excluded.append({"title": title, "reason": "Control, crossover, or retreatment arm"})
                continue
            if not _mentions_drug(text, drug):
                excluded.append({"title": title, "reason": "Drug name absent from arm title and description"})
                continue
            n_risk = int(g.get("seriousNumAtRisk") or g.get("deathsNumAtRisk") or 0)
            eligible.append((n_risk, idx, title))
        if not eligible:
            parsed.append({
                "drug": drug,
                "trial_name": tr.get("trial_name"),
                "nctId": tr.get("nctId"),
                "audited": False,
                "reason": "No eligible experimental arm",
                "excluded_arms": excluded,
            })
            continue
        eligible.sort(reverse=True)
        n_risk, idx, title = eligible[0]
        inf_terms = []
        crs_n = 0
        for se in tr.get("seriousEvents") or []:
            term = str(se.get("term") or "")
            org = str(se.get("organSystem") or "").lower()
            stats_list = se.get("stats") or []
            if idx >= len(stats_list):
                continue
            aff = int(stats_list[idx].get("numAffected") or 0)
            if aff <= 0:
                continue
            if "infections and infestations" in org:
                inf_terms.append((term, aff))
            if "cytokine release syndrome" in term.lower():
                crs_n = max(crs_n, aff)
        inf_sum = int(sum(v for _, v in inf_terms))
        inf_max = int(max((v for _, v in inf_terms), default=0))
        max_term = ""
        if inf_terms:
            max_term = max(inf_terms, key=lambda x: x[1])[0]
        parsed.append({
            "drug": drug,
            "trial_name": tr.get("trial_name"),
            "nctId": tr.get("nctId"),
            "audited": True,
            "arm_title": title,
            "n_at_risk": n_risk,
            "n_other_eligible_arms_not_used": len(eligible) - 1,
            "serious_infection_term_sum": inf_sum,
            "serious_infection_term_sum_per_100": round(100.0 * inf_sum / n_risk, 2) if n_risk else None,
            "max_single_infection_term": max_term,
            "max_single_infection_term_n": inf_max,
            "max_single_infection_term_per_100": round(100.0 * inf_max / n_risk, 2) if n_risk else None,
            "serious_crs_n": crs_n,
            "serious_crs_pct": round(100.0 * crs_n / n_risk, 2) if n_risk else None,
            "excluded_arm_n": len(excluded),
            "excluded_arms": excluded[:12],
        })
    # One audited arm per drug: largest eligible experimental arm across trials
    best = {}
    for row in parsed:
        if not row.get("audited"):
            continue
        d = row["drug"]
        if d not in best or row["n_at_risk"] > best[d]["n_at_risk"]:
            best[d] = row
    corr = []
    for d, tr in sorted(best.items()):
        sub = df[df["drug"] == d]
        if d == "amivantamab":
            sub = df[df["target_axis"] == "SOLID_AMIV_MONO"]
        if len(sub) < 20:
            continue
        corr.append({
            "drug": d,
            "trial_name": tr["trial_name"],
            "nctId": tr["nctId"],
            "arm_title": tr["arm_title"],
            "n_at_risk": tr["n_at_risk"],
            "max_single_infection_term_per_100": tr["max_single_infection_term_per_100"],
            "term_sum_per_100": tr["serious_infection_term_sum_per_100"],
            "faers_inf_pct": round(100.0 * float(sub["SEVERE_INFECTION"].mean()), 2),
            "faers_crs_pct": round(100.0 * float(sub["CRS_HYPERINFLAM"].mean()), 2),
            "trial_crs_pct": tr["serious_crs_pct"],
        })
    cdf = pd.DataFrame(corr)
    stats_out = {"n_drugs": int(len(cdf))}
    if len(cdf) >= 6:
        r_p, p_p = stats.pearsonr(cdf["max_single_infection_term_per_100"], cdf["faers_inf_pct"])
        r_s, p_s = stats.spearmanr(cdf["max_single_infection_term_per_100"], cdf["faers_inf_pct"])
        r_c, p_c = stats.spearmanr(cdf["trial_crs_pct"], cdf["faers_crs_pct"])
        stats_out.update({
            "total_audited_arm_n": int(cdf["n_at_risk"].sum()),
            "pearson_max_term_vs_faers_inf_r": r3(r_p),
            "pearson_max_term_vs_faers_inf_p": float(p_p),
            "spearman_max_term_vs_faers_inf_rho": r3(r_s),
            "spearman_max_term_vs_faers_inf_p": float(p_s),
            "spearman_crs_rho": r3(r_c),
            "spearman_crs_p": float(p_c),
        })
    flagged = []
    for row in parsed:
        name = str(row.get("trial_name") or "")
        if name in ("TRANSFORM", "ZUMA-1") or any(
            "retreatment" in (a.get("title") or "").lower() or "pre-crossover" in (a.get("title") or "").lower()
            for a in row.get("excluded_arms") or []
        ):
            flagged.append({
                "drug": row.get("drug"),
                "trial_name": name,
                "nctId": row.get("nctId"),
                "audited": row.get("audited"),
                "arm_title": row.get("arm_title"),
                "n_at_risk": row.get("n_at_risk"),
                "excluded_arms": row.get("excluded_arms"),
                "reason": row.get("reason"),
            })
    return {
        "rule": "One experimental arm per trial, the largest serious-event denominator that names the product and is not a control, pre-crossover, or retreatment cohort. Infection counts are the largest single Infections and infestations preferred term, not the sum of terms and not a count of unique infected participants.",
        "per_drug_largest_arm": corr,
        "correlation": stats_out,
        "flagged_transform_zuma_retreat": flagged,
    }


def uspi_verbatim_audit(master):
    labels = json.loads((RAW / "validation" / "fda_labels_17_drugs.json").read_text(encoding="utf-8"))
    by = {lb["drug"]: lb for lb in labels}
    rows = []
    for row in master["uspi_17products_benchmark"]:
        drug = row["drug"]
        lb = by.get(drug, {})
        full = " ".join((lb.get("boxed_warning") or []) + (lb.get("warnings_and_cautions") or []) + (lb.get("adverse_reactions") or []))
        # The pre-specified verifier string is recovered by searching the analysis source is unnecessary:
        # a numeric claim is sentence-verified only when both the percentage and an infection word co-occur.
        g3 = row.get("uspi_g34_or_serious_inf_pct")
        token = f"{g3:g}%" if g3 is not None else ""
        # 35.0 -> "35%"; 1.6 -> "1.6%"
        if g3 is not None and float(g3).is_integer():
            token = f"{int(g3)}%"
        has_token = token.lower() in full.lower() if token else False
        # Require the token to sit near an infection word (800-char window)
        near = False
        if has_token:
            low = full.lower()
            start = 0
            while True:
                i = low.find(token.lower(), start)
                if i < 0:
                    break
                window = low[max(0, i - 400): i + 400]
                if "infection" in window:
                    near = True
                    break
                start = i + len(token)
        rows.append({
            "drug": drug,
            "uspi_g34_or_serious_inf_pct": g3,
            "percentage_token_present": has_token,
            "percentage_near_infection_word": near,
        })
    unverified = [r["drug"] for r in rows if not r["percentage_near_infection_word"]]
    # Recompute CRS and infection Spearman without sentence-unverified products
    use = [r for r in master["uspi_17products_benchmark"] if r["drug"] not in unverified]
    def _rho(frame, x, y):
        if len(frame) < 6:
            return None, None
        rho, p = stats.spearmanr(frame[x], frame[y])
        return r3(rho), float(p)
    f_all = pd.DataFrame(master["uspi_17products_benchmark"])
    f_use = pd.DataFrame(use)
    rho_all, p_all = _rho(f_all, "uspi_crs_any_pct", "faers_crs_pct")
    rho_inf, p_inf = _rho(f_use, "uspi_g34_or_serious_inf_pct", "faers_inf_pct")
    rho_crs, p_crs = _rho(f_use, "uspi_crs_any_pct", "faers_crs_pct")
    return {
        "products_lacking_sentence_level_infection_percentage": unverified,
        "n_sentence_verified_infection_percentage": int(len(rows) - len(unverified)),
        "spearman_crs_all_17": {"rho": rho_all, "p": p_all},
        "spearman_crs_sentence_verified_subset": {"rho": rho_crs, "p": p_crs, "n": int(len(f_use))},
        "spearman_g3inf_sentence_verified_subset": {"rho": rho_inf, "p": p_inf, "n": int(len(f_use))},
        "rows": rows,
    }


def triple_combo(df):
    sub = df[df["target_axis"] == "SOLID_AMIV_COMBO"]
    mono = df[df["target_axis"] == "SOLID_AMIV_MONO"]
    chemo = df[df["target_axis"] == "SOLID_AMIV_CHEMO"]
    laz = df[df["target_axis"] == "SOLID_AMIV_LAZ"]
    return {
        "n": int(len(sub)),
        "fatal_n": int(sub["is_death"].sum()),
        "fatal_pct": round(100.0 * float(sub["is_death"].mean()), 2) if len(sub) else None,
        "cytopenia_pct": round(100.0 * float(sub["CYTOPENIA_ICAHT"].mean()), 2) if len(sub) else None,
        "fatal_inf_pct": round(100.0 * float(sub["FATAL_SEVERE_INFECTION"].mean()), 2) if len(sub) else None,
        "mono_n": int(len(mono)),
        "chemo_n": int(len(chemo)),
        "laz_n": int(len(laz)),
        "sum_with_triple_equals_amivantamab": int(len(mono) + len(chemo) + len(laz) + len(sub)),
        "amivantamab_n": int((df["drug"] == "amivantamab").sum()),
    }


def reporting_regime_breakdown(df):
    """Stratified fatal-infection reporting shares across geography x reporter regimes."""
    axes = [
        "MM_BCMA_CD3", "MM_GPRC5D_CD3", "MM_BCMA_CART",
        "BNHL_CD20_CD3", "BNHL_CD19_CART", "BNHL_ALL_CD19_CART",
        "BALL_CD19_CD3", "SOLID_DLL3_CD3", "SOLID_GP100_CD3", "SOLID_AMIV_MONO",
    ]
    out = {}
    for ax in axes:
        s = df[df["target_axis"] == ax]
        n = int(len(s))
        if n == 0:
            continue
        regimes = {}
        for rname, mask in (
            ("US_HCP", (s["is_us"] == 1) & (s["is_hcp"] == 1)),
            ("US_NonHCP", (s["is_us"] == 1) & (s["is_hcp"] == 0)),
            ("NonUS_HCP", (s["is_us"] == 0) & (s["is_hcp"] == 1)),
            ("NonUS_NonHCP", (s["is_us"] == 0) & (s["is_hcp"] == 0)),
        ):
            sub = s[mask]
            rn = int(len(sub))
            regimes[rname] = {
                "n": rn,
                "share_of_axis_pct": round(100.0 * rn / n, 2),
                "legacy_fatal_inf_n": int(sub["FATAL_SEVERE_INFECTION"].sum()),
                "legacy_fatal_inf_pct": round(100.0 * float(sub["FATAL_SEVERE_INFECTION"].mean()), 2) if rn else None,
                "rx_fatal_inf_n": int(sub["rx_fatal_inf"].sum()),
                "rx_fatal_inf_pct": round(100.0 * float(sub["rx_fatal_inf"].mean()), 2) if rn else None,
            }
        out[ax] = {
            "n_total": n,
            "us_pct": round(100.0 * float(s["is_us"].mean()), 2),
            "hcp_pct": round(100.0 * float(s["is_hcp"].mean()), 2),
            "regimes": regimes,
        }
    return out


def slim_logit(fit):
    if not fit:
        return None
    return {
        "aOR": fit["aOR"], "ci_lo": fit["ci_lo"], "ci_hi": fit["ci_hi"],
        "p_value": fit["p_value"], "n": fit["n"], "events": fit["events"],
        "n_covariates": fit["n_covariates"],
    }


def main():
    print("Loading cohort and reaction outcomes...", flush=True)
    df = load_cohort()
    flags = reaction_flags_for_cohort(df["id"].tolist())
    missing = int((~df["id"].isin(set(flags["id"]))).sum()) if len(flags) else len(df)
    if missing:
        raise RuntimeError(f"Reaction outcomes missing for {missing} cohort reports")
    df = df.merge(flags, on="id", how="left")
    master = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))

    audit = classify_legacy_fatal_infection(df)
    print("Legacy fatal infection", audit["legacy_fatal_infection_n"],
          "CRS overlap", audit["co_coded_crs_n"], flush=True)

    bcma_tce = df["target_axis"] == "MM_BCMA_CD3"
    gprc = df["target_axis"] == "MM_GPRC5D_CD3"
    bcma_cart = df["target_axis"] == "MM_BCMA_CART"
    cd20 = df["target_axis"] == "BNHL_CD20_CD3"
    cd19 = (df["modality"] == "CAR_T") & (df["ind_group"] == "BNHL")
    solid = df["target_axis"].isin(["SOLID_DLL3_CD3", "SOLID_GP100_CD3"])
    amiv = df["target_axis"] == "SOLID_AMIV_MONO"
    tce = df["modality"] == "CD3_TCE"
    cart = df["modality"] == "CAR_T"
    cilta = df["drug"] == "ciltacabtagene autoleucel"
    ide = df["drug"] == "idecabtagene vicleucel"
    no_hyper = (df["CRS_HYPERINFLAM"] == 0) & (df["ICANS_ACUTE_NEURO"] == 0)

    timing = {
        "MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection": onset_bundle(df, bcma_tce, bcma_cart, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection_without_crs_icans": onset_bundle(
            df, bcma_tce & no_hyper, bcma_cart & no_hyper, "FATAL_SEVERE_INFECTION"),
        "MM_BCMA_TCE_vs_BCMA_CART_reaction_coded_fatal_infection": onset_bundle(df, bcma_tce, bcma_cart, "rx_fatal_inf"),
        "PAN_TCE_vs_CART_legacy_fatal_infection": onset_bundle(df, tce, cart, "FATAL_SEVERE_INFECTION"),
        "PAN_TCE_vs_CART_legacy_fatal_infection_without_crs_icans": onset_bundle(
            df, tce & no_hyper, cart & no_hyper, "FATAL_SEVERE_INFECTION"),
    }

    contrast_specs = {
        "MM_BCMA_TCE_vs_GPRC5D__FATAL_INF": (bcma_tce, gprc, "FATAL_SEVERE_INFECTION", "MM_BCMA_TCE_vs_GPRC5D_TCE"),
        "MM_BCMA_TCE_vs_GPRC5D__RX_FATAL_INF": (bcma_tce, gprc, "rx_fatal_inf", "MM_BCMA_TCE_vs_GPRC5D_TCE"),
        "MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF": (bcma_tce, bcma_cart, "FATAL_SEVERE_INFECTION", "MM_BCMA_TCE_vs_BCMA_CART"),
        "MM_BCMA_TCE_vs_BCMA_CART__RX_FATAL_INF": (bcma_tce, bcma_cart, "rx_fatal_inf", "MM_BCMA_TCE_vs_BCMA_CART"),
        "MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF_NO_CRS_ICANS": (bcma_tce & no_hyper, bcma_cart & no_hyper, "FATAL_SEVERE_INFECTION", None),
        "BNHL_CD20_vs_CD19_CART__FATAL_INF": (cd20, cd19, "FATAL_SEVERE_INFECTION", "BNHL_CD20_TCE_vs_CD19_CART"),
        "BNHL_CD20_vs_CD19_CART__RX_FATAL_INF": (cd20, cd19, "rx_fatal_inf", "BNHL_CD20_TCE_vs_CD19_CART"),
        "SOLID_CD3_vs_AMIV__FATAL_INF": (solid, amiv, "FATAL_SEVERE_INFECTION", "SOLID_CD3_TCE_vs_AMIV_MONO"),
        "SOLID_CD3_vs_AMIV__CRS": (solid, amiv, "CRS_HYPERINFLAM", "SOLID_CD3_TCE_vs_AMIV_MONO"),
        "PAN_CART_vs_TCE__SPM_HEM": (cart, tce, "SPM_HEM_TCELL", "PAN_CD3_TCE_vs_CAR_T"),
        "CILTA_vs_IDE__DELAYED_NEURO": (cilta, ide, "DELAYED_NEURO_MNT", "MM_CILTACEL_vs_IDECEL"),
    }
    # PAN contrast in the pre-specified file is TCE versus CAR-T, so the ROR is the inverse of CART versus TCE.
    # Keep CART as the exposed arm here and label it explicitly.

    contrasts = {}
    for name, (m1, m2, ycol, _src) in contrast_specs.items():
        print("Contrast", name, flush=True)
        block = contrast_block(df, m1, m2, ycol)
        block["baseline_logit"] = slim_logit(block["baseline_logit"])
        block["comedication_logit"] = slim_logit(block["comedication_logit"])
        block["baseline_logit_indication_confirmed"] = slim_logit(block["baseline_logit_indication_confirmed"])
        contrasts[name] = block

    calibration = {}
    for uname, src in (
        ("MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF", "MM_BCMA_TCE_vs_BCMA_CART"),
        ("MM_BCMA_TCE_vs_GPRC5D__FATAL_INF", "MM_BCMA_TCE_vs_GPRC5D_TCE"),
        ("MM_BCMA_TCE_vs_BCMA_CART__RX_FATAL_INF", "MM_BCMA_TCE_vs_BCMA_CART"),
        ("MM_BCMA_TCE_vs_GPRC5D__RX_FATAL_INF", "MM_BCMA_TCE_vs_GPRC5D_TCE"),
    ):
        src_c = master["active_comparator_contrasts"][src]
        crude = contrasts[uname]["crude"]
        pred = posterior_predictive(src_c["negative_controls_detail"], crude["log_ror"], crude["se"])
        stored = None
        if "RX_" not in uname:
            od = src_c["outcomes"]["FATAL_SEVERE_INFECTION"]
            stored = {
                "stored_p_cal": od["p_cal"],
                "stored_mu_null": src_c["empirical_null_30pt"]["mu_null"],
                "stored_sigma_null": src_c["empirical_null_30pt"]["sigma_null"],
                "stored_ror_cal": od["ror_cal"],
            }
        pred["stored_plug_in"] = stored
        calibration[uname] = pred
        print("  predictive p", round(pred["posterior_predictive_two_sided_p"], 4),
              "sigma", pred["posterior_mean_sigma"], flush=True)

    print("Trial arm audit...", flush=True)
    trials = audit_trials(df)
    uspi = uspi_verbatim_audit(master)
    triple = triple_combo(df)
    mv = multiverse_audit(master)
    regimes = reporting_regime_breakdown(df)

    upgrade = {
        "script": "04_endpoint_validity_upgrade.py",
        "reaction_outcome_audit": audit,
        "timing": timing,
        "contrasts": contrasts,
        "reporting_regime_breakdown": regimes,
        "calibration_uncertainty": calibration,
        "multiverse_specification_audit": mv,
        "amivantamab_triple_combination": triple,
        "trial_arm_audit": trials,
        "uspi_sentence_audit": {k: v for k, v in uspi.items() if k != "rows"},
        "uspi_sentence_rows": uspi["rows"],
    }
    master["endpoint_validity_upgrade"] = upgrade
    (RES / "master_results.json").write_text(json.dumps(master, indent=2, default=str), encoding="utf-8")
    (RES / "endpoint_validity_upgrade.json").write_text(json.dumps(upgrade, indent=2, default=str), encoding="utf-8")
    print("Wrote endpoint_validity_upgrade", flush=True)

    # Compact stdout for the manuscript
    def show(name):
        b = contrasts[name]
        c = b["crude"]
        bl = b["baseline_logit"] or {}
        mh = b["mantel_haenszel_country_year_reporter"]
        print(f"\n{name}")
        print(f"  crude ROR {c['ror']} ({c['ci_lo']}-{c['ci_hi']}) {c['rate_exp_pct']}% vs {c['rate_comp_pct']}%  a={c['a']}/{c['n_exp']} c={c['c']}/{c['n_comp']}")
        print(f"  baseline aOR {bl.get('aOR')} ({bl.get('ci_lo')}-{bl.get('ci_hi')}) p={bl.get('p_value')}")
        print(f"  MH {mh.get('mh_or')} ({mh.get('ci_lo')}-{mh.get('ci_hi')}) strata={mh.get('n_shared_strata')} p={mh.get('p_value')}")

    for n in contrasts:
        show(n)
    t = timing["MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection"]["complete_case"]
    t2 = timing["MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection_without_crs_icans"]["complete_case"]
    print("\nTIMING legacy", t)
    print("TIMING no CRS/ICANS", t2)
    print("completeness", timing["MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection"]["n1_with_onset"],
          timing["MM_BCMA_TCE_vs_BCMA_CART_legacy_fatal_infection"]["n1_outcome"])
    print("TRIPLE", triple)
    print("MV", {k: (v["n_same_direction"], v["n_evaluable"]) for k, v in mv.items()})
    print("TRIAL", trials["correlation"])
    print("USPI unverified", uspi["products_lacking_sentence_level_infection_percentage"])


if __name__ == "__main__":
    main()
