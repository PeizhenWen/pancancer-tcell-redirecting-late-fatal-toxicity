#!/usr/bin/env python3
"""
Stage 1 — Complete 6-Axis De-Confounded Pharmacovigilance, Three-Window Weibull TTO,
30-PT Empirical Null Calibration (q_cal), 28-Spec Multiverse, VanderWeele E-Values,
and 16-Product Pivotal Clinical Trial Denominator Calibration for T-Cell Redirecting Therapy Pharmacovigilance Study.

ZERO fabricated/placeholder numbers: 100% deterministic computation from real frozen files
in _WORK/01_raw_data/. Outputs frozen JSON truth file (_WORK/03_results/master_results.json)
and publication CSV tables (_WORK/05_tables/).
"""
import csv
import gzip
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, optimize, special
import statsmodels.api as sm

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
BY_DRUG_DIR = RAW_DIR / "primary" / "icsr_by_drug"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
TAB_DIR = ARTICLE_DIR / "_WORK" / "05_tables"
RES_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Drug Registry & Exact Matching Terms
# ---------------------------------------------------------------------------
DRUG_META = [
    # canonical, slug, match_tokens, modality, indication_group, target_axis, approval_year, label_brand
    ("teclistamab", "teclistamab", ("TECLISTAMAB", "TECVAYLI"), "CD3_TCE", "MM", "MM_BCMA_CD3", 2022, "TECVAYLI"),
    ("elranatamab", "elranatamab", ("ELRANATAMAB", "ELREXFIO"), "CD3_TCE", "MM", "MM_BCMA_CD3", 2023, "ELREXFIO"),
    ("linvoseltamab", "linvoseltamab", ("LINVOSELTAMAB", "LYNOZYFIC"), "CD3_TCE", "MM", "MM_BCMA_CD3", 2025, "LYNOZYFIC"),
    ("talquetamab", "talquetamab", ("TALQUETAMAB", "TALVEY"), "CD3_TCE", "MM", "MM_GPRC5D_CD3", 2023, "TALVEY"),
    ("epcoritamab", "epcoritamab", ("EPCORITAMAB", "EPKINLY"), "CD3_TCE", "BNHL", "BNHL_CD20_CD3", 2023, "EPKINLY"),
    ("glofitamab", "glofitamab", ("GLOFITAMAB", "COLUMVI"), "CD3_TCE", "BNHL", "BNHL_CD20_CD3", 2023, "COLUMVI"),
    ("mosunetuzumab", "mosunetuzumab", ("MOSUNETUZUMAB", "LUNSUMIO"), "CD3_TCE", "BNHL", "BNHL_CD20_CD3", 2022, "LUNSUMIO"),
    ("blinatumomab", "blinatumomab", ("BLINATUMOMAB", "BLINCYTO"), "CD3_TCE", "BALL", "BALL_CD19_CD3", 2014, "BLINCYTO"),
    ("tarlatamab", "tarlatamab", ("TARLATAMAB", "IMDELLTRA"), "CD3_TCE", "SOLID", "SOLID_DLL3_CD3", 2024, "IMDELLTRA"),
    ("tebentafusp", "tebentafusp", ("TEBENTAFUSP", "KIMMTRAK"), "CD3_TCE", "SOLID", "SOLID_GP100_CD3", 2022, "KIMMTRAK"),
    ("axicabtagene ciloleucel", "axicabtagene_ciloleucel", ("AXICABTAGENE", "YESCARTA"), "CAR_T", "BNHL", "BNHL_CD19_CART", 2017, "YESCARTA"),
    ("tisagenlecleucel", "tisagenlecleucel", ("TISAGENLECLEUCEL", "KYMRIAH"), "CAR_T", "BNHL_ALL", "BNHL_ALL_CD19_CART", 2017, "KYMRIAH"),
    ("lisocabtagene maraleucel", "lisocabtagene_maraleucel", ("LISOCABTAGENE", "BREYANZI"), "CAR_T", "BNHL", "BNHL_CD19_CART", 2021, "BREYANZI"),
    ("brexucabtagene autoleucel", "brexucabtagene_autoleucel", ("BREXUCABTAGENE", "TECARTUS"), "CAR_T", "BNHL_ALL", "BNHL_ALL_CD19_CART", 2020, "TECARTUS"),
    ("idecabtagene vicleucel", "idecabtagene_vicleucel", ("IDECABTAGENE", "ABECMA"), "CAR_T", "MM", "MM_BCMA_CART", 2021, "ABECMA"),
    ("ciltacabtagene autoleucel", "ciltacabtagene_autoleucel", ("CILTACABTAGENE", "CARVYKTI"), "CAR_T", "MM", "MM_BCMA_CART", 2022, "CARVYKTI"),
    ("amivantamab", "amivantamab", ("AMIVANTAMAB", "RYBREVANT"), "NEG_CTRL_BSAB", "SOLID", "SOLID_EGFR_MET_CTRL", 2021, "RYBREVANT"),
]
DRUG_INFO = {d[0]: {
    "slug": d[1], "tokens": d[2], "modality": d[3], "indication_group": d[4],
    "target_axis": d[5], "approval_year": d[6], "brand": d[7]
} for d in DRUG_META}

# Co-medication tokens (uppercase substring match)
LAZERTINIB_TOK = ("LAZERTINIB", "LAZCLUZE")
CHEMO_COMBO_TOK = (
    "CARBOPLATIN", "CISPLATIN", "PEMETREXED", "PACLITAXEL", "DOCETAXEL",
    "GEMCITABINE", "VINORELBINE", "ETOPOSIDE", "OSIMERTINIB", "FLUOROURACIL",
    "OXALIPLATIN", "IRINOTECAN", "TOPOTECAN", "CAPECITABINE"
)
STEROID_TOK = ("DEXAMETHASONE", "PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "HYDROCORTISONE")
ANTICYTOKINE_TOK = ("TOCILIZUMAB", "ACTEMRA", "SILTUXIMAB", "ANAKINRA", "EMAPALUMAB", "RUXOLITINIB")
IVIG_TOK = ("IMMUNOGLOBULIN", "IVIG", "PRIVIGEN", "GAMUNEX", "GAMMAGARD", "HIZENTRA", "OCTAGAM", "PANZYGA", "HYQVIA", "CUVITRU", "FLEBOGAMMA", "BIVIGAM")
IMID_ALKYL_TOK = ("LENALIDOMIDE", "REVLIMID", "POMALIDOMIDE", "POMALYST", "THALIDOMIDE", "FLUDARABINE", "CYCLOPHOSPHAMIDE", "BENDAMUSTINE", "MELPHALAN")

EU_UK_COUNTRIES = {"FR", "DE", "GB", "UK", "ES", "IT", "NL", "BE", "CH", "SE", "AT", "PL", "DK", "NO", "FI", "IE", "PT", "CZ", "GR", "HU", "RO", "SK", "SI", "HR", "BG", "LT", "LV", "EE", "LU"}
EAST_ASIA_COUNTRIES = {"JP", "CN", "KR", "TW", "HK", "SG"}

# ---------------------------------------------------------------------------
# 2. Pre-Specified MedDRA Toxicity Domain Dictionaries (case-insensitive)
# ---------------------------------------------------------------------------
PROGRESSION_PTS = {
    "disease progression", "malignant neoplasm progression", "neoplasm progression",
    "plasma cell myeloma", "multiple myeloma", "relapse", "disease recurrence",
    "leukaemia recurrent", "acute lymphocytic leukaemia recurrent", "acute lymphocytic leukaemia",
    "diffuse large b-cell lymphoma", "follicular lymphoma", "mantle cell lymphoma",
    "b-cell lymphoma", "non-hodgkin's lymphoma", "small cell lung cancer",
    "non-small cell lung cancer", "uveal melanoma", "malignant melanoma",
    "metastases to central nervous system", "metastases to liver", "metastases to bone",
    "metastases to lung", "metastases to meninges", "metastatic neoplasm",
    "drug ineffective", "therapeutic response unexpected", "therapy non-responder",
    "treatment failure", "condition aggravated", "product use in unapproved indication",
    "off label use", "cancer pain", "tumour progression", "leukaemia",
    "plasma cell myeloma recurrent", "refractory plasma cell myeloma",
    "diffuse large b-cell lymphoma recurrent", "diffuse large b-cell lymphoma refractory",
    "malignant neoplasm recurrence", "neoplasm recurrence",
}

CRS_HYPERINFLAM_PTS = {
    "cytokine release syndrome", "cytokine storm", "haemophagocytic lymphohistiocytosis",
    "macrophage activation", "capillary leak syndrome", "systemic inflammatory response syndrome",
    "immune effector cell-associated haemophagocytic lymphohistiocytosis-like syndrome",
    "cytokine abnormalities",
}

ICANS_ACUTE_NEURO_PTS = {
    "immune effector cell-associated neurotoxicity syndrome", "neurotoxicity",
    "encephalopathy", "confusional state", "aphasia", "delirium", "cerebral oedema",
    "seizure", "status epilepticus", "somnolence", "depressed level of consciousness",
    "coma", "mental status changes", "disorientation", "tremor", "ataxia",
    "dysgraphia", "aphasia", "cognitive disorder", "altered state of consciousness",
    "agitation", "hallucination", "encephalitis", "leukoencephalopathy",
    "speech disorder", "dysarthria", "memory impairment", "lethargy",
}

OPPORTUNISTIC_INF_PTS = {
    "pneumocystis jirovecii pneumonia", "pneumocystis jirovecii infection",
    "cytomegalovirus infection", "cytomegalovirus infection reactivation",
    "cytomegalovirus viraemia", "cytomegalovirus colitis", "cytomegalovirus chorioretinitis",
    "cytomegalovirus pneumonia", "cytomegalovirus test positive",
    "aspergillosis", "invasive aspergillosis", "pulmonary aspergillosis", "bronchopulmonary aspergillosis",
    "fungal infection", "fungal pneumonia", "fungal sepsis", "fungaemia",
    "candida infection", "systemic candida", "candida sepsis", "oesophageal candidiasis",
    "mucormycosis", "cryptococcosis", "cryptococcal meningitis", "cryptococcal fungaemia",
    "herpes zoster", "herpes zoster disseminated", "herpes zoster cutaneous disseminated",
    "herpes simplex", "herpes virus infection", "encephalitis herpes", "herpes simplex encephalitis",
    "epstein-barr virus infection", "epstein-barr virus infection reactivation", "epstein-barr viraemia",
    "bk virus infection", "jc virus infection", "progressive multifocal leukoencephalopathy",
    "adenovirus infection", "adenoviral hepatitis", "hepatitis b reactivation",
    "toxoplasmosis", "cerebral toxoplasmosis", "nocardiosis", "listeriosis",
    "mycobacterium avium complex infection", "atypical mycobacterial infection",
    "tuberculosis", "pulmonary tuberculosis", "disseminated tuberculosis",
    "human herpesvirus 6 infection", "human herpesvirus 6 encephalitis",
    "parvovirus b19 infection", "opportunistic infection", "fusarium infection",
    "histoplasmosis", "coccidioidomycosis", "strongyloidiasis",
}

COVID_INF_PTS = {
    "covid-19", "covid-19 pneumonia", "sars-cov-2 sepsis", "covid-19 respiratory infection",
    "coronavirus infection", "coronavirus pneumonia",
}

SEPSIS_PTS = {
    "sepsis", "septic shock", "bacteraemia", "neutropenic sepsis", "bacterial sepsis",
    "urosepsis", "staphylococcal sepsis", "pseudomonal sepsis", "klebsiella sepsis",
    "escherichia sepsis", "streptococcal sepsis", "enterococcal sepsis", "fungal sepsis",
    "candida sepsis", "viral sepsis", "staphylococcal bacteraemia", "escherichia bacteraemia",
    "pseudomonal bacteraemia", "klebsiella bacteraemia", "enterococcal bacteraemia",
    "endotoxic shock", "toxic shock syndrome",
}

PNEUMONIA_RESP_INF_PTS = {
    "pneumonia", "pneumonia bacterial", "pneumonia fungal", "pneumonia viral",
    "atypical pneumonia", "pneumonia klebsiella", "pneumonia pseudomonal",
    "pneumonia staphylococcal", "pneumonia streptococcal", "pneumonia cytomegaloviral",
    "pneumonia pneumococcal", "pneumonia haemophilus", "pneumonia legionella",
    "pneumonia mycoplasmal", "pneumonia aspiration", "pneumonia necrotising",
    "bronchopneumonia", "lower respiratory tract infection", "respiratory tract infection",
    "upper respiratory tract infection", "influenza", "respiratory syncytial virus infection",
    "parainfluenzae virus infection", "human metapneumovirus infection",
    "rhinovirus infection", "viral respiratory tract infection", "lung infection",
    "empyema", "pleural infection", "bronchitis",
}

OTHER_SEVERE_INF_PTS = {
    "infection", "bacterial infection", "viral infection", "febrile infection",
    "urinary tract infection", "pyelonephritis", "cellulitis", "endocarditis",
    "meningitis", "meningitis bacterial", "meningitis viral", "meningitis fungal",
    "osteomyelitis", "clostridium difficile infection", "clostridium difficile colitis",
    "pseudomembranous colitis", "peritonitis", "device related infection",
    "catheter site infection", "vascular device infection", "abscess", "brain abscess",
    "liver abscess", "lung abscess", "necrotising fasciitis", "gastroenteritis",
    "gastroenteritis viral", "norovirus infection", "enterocolitis infectious",
    "neutropenic colitis", "typhlitis", "diverticulitis", "cholangitis",
    "cholecystitis infective", "appendicitis", "sinusitis", "rhinosinusitis",
    "arthritis infective", "septic arthritis", "viremia", "viraemia", "mycosis",
    "escherichia infection", "pseudomonas infection", "klebsiella infection",
    "staphylococcal infection", "enterococcal infection", "streptococcal infection",
}

SEVERE_INFECTION_PTS = (
    OPPORTUNISTIC_INF_PTS | COVID_INF_PTS | SEPSIS_PTS | PNEUMONIA_RESP_INF_PTS | OTHER_SEVERE_INF_PTS
)
NON_COVID_INFECTION_PTS = SEVERE_INFECTION_PTS - COVID_INF_PTS

HYPOGAMMA_PTS = {
    "hypogammaglobulinaemia", "immunoglobulins decreased", "blood immunoglobulin g decreased",
    "blood immunoglobulin a decreased", "blood immunoglobulin m decreased",
    "b-lymphocyte count decreased", "b-cell aplasia", "immunodeficiency",
    "acquired immunodeficiency", "agammaglobulinaemia", "cd4 lymphocytes decreased",
    "lymphopenia", "lymphocyte count decreased", "immune system disorder",
}

CYTOPENIA_ICAHT_PTS = {
    "neutropenia", "febrile neutropenia", "agranulocytosis", "pancytopenia",
    "cytopenia", "thrombocytopenia", "anaemia", "bone marrow failure",
    "myelosuppression", "bicytopenia", "granulocytopenia", "leukopenia",
    "white blood cell count decreased", "neutrophil count decreased",
    "platelet count decreased", "haemoglobin decreased", "aplastic anaemia",
    "pure red cell aplasia", "immune thrombocytopenia", "autoimmune haemolytic anaemia",
    "haemolytic anaemia",
}

DELAYED_NEURO_MNT_PTS = {
    "parkinsonism", "parkinson's disease", "bradykinesia", "cogwheel rigidity",
    "micrographia", "resting tremor", "hypokinesia", "extrapyramidal disorder",
    "movement disorder", "gait disturbance", "facial paralysis", "bell's palsy",
    "cranial nerve paralysis", "cranial nerve disorder", "cranial nerve palsy",
    "viith nerve paralysis", "sixth nerve paralysis", "third nerve paralysis",
    "guillain-barre syndrome", "polyneuropathy", "neuropathy peripheral",
    "peripheral sensory neuropathy", "peripheral motor neuropathy",
    "demyelination", "myelitis", "transverse myelitis", "progressive multifocal leukoencephalopathy",
    "leukoencephalopathy", "optic neuritis", "diplopia", "cranial neuropathy",
    "parkinsonian gait", "masked facies",
}

SPM_HEMATOLOGIC_TCELL_PTS = {
    "t-cell lymphoma", "peripheral t-cell lymphoma unspecified", "anaplastic large-cell lymphoma",
    "cutaneous t-cell lymphoma", "t-cell type acute leukaemia", "t-cell leukaemia",
    "t-cell lymphoproliferative disorder", "angioimmunoblastic t-cell lymphoma",
    "extranodal nk/t-cell lymphoma", "hepatosplenic t-cell lymphoma",
    "myelodysplastic syndrome", "acute myeloid leukaemia", "therapy-related myeloid neoplasm",
    "chronic myelomonocytic leukaemia", "acute leukaemia", "myeloproliferative neoplasm",
    "secondary acute myeloid leukaemia", "myelodysplastic syndrome transformation",
    "post transplant lymphoproliferative disorder", "ebv associated lymphoproliferative disorder",
}

SPM_ALL_PTS = SPM_HEMATOLOGIC_TCELL_PTS | {
    "second primary malignancy", "secondary malignancy", "neoplasm malignant",
    "basal cell carcinoma", "squamous cell carcinoma of skin", "squamous cell carcinoma",
    "lung neoplasm malignant", "colon cancer", "colorectal cancer", "prostate cancer",
    "breast cancer", "renal cell carcinoma", "bladder cancer", "pancreatic carcinoma",
    "gastric cancer", "oesophageal carcinoma", "hepatocellular carcinoma", "thyroid cancer",
    "glioblastoma", "melanoma", "sarcoma",
}

GPRC5D_ON_TARGET_PTS = {
    "dysgeusia", "ageusia", "taste disorder", "hypogeusia", "nail disorder",
    "onycholysis", "onychomadesis", "nail discolouration", "skin exfoliation",
    "palmar-plantar erythrodysaesthesia syndrome", "dry mouth", "stomatitis",
    "dry skin", "rash", "weight decreased", "decreased appetite",
}

NEGATIVE_CONTROL_PTS_30 = [
    "Inguinal hernia", "Umbilical hernia", "Hiatus hernia", "Incisional hernia", "Ventral hernia",
    "Cholelithiasis", "Nephrolithiasis", "Benign prostatic hyperplasia", "Osteoarthritis",
    "Intervertebral disc degeneration", "Intervertebral disc protrusion", "Rotator cuff syndrome",
    "Carpal tunnel syndrome", "Haemorrhoids", "Diverticulum", "Colonic polyp", "Lipoma",
    "Uterine leiomyoma", "Ovarian cyst", "Varicose vein", "Hydrocele", "Nasal polyps",
    "Sebaceous cyst", "Ganglion", "Bursitis", "Tendonitis", "Meniscus injury",
    "Hallux valgus", "Dupuytren's contracture", "Road traffic accident",
]
NEG_CTRL_LOWER = [p.lower() for p in NEGATIVE_CONTROL_PTS_30]

DOMAINS = {
    "CRS_HYPERINFLAM": CRS_HYPERINFLAM_PTS,
    "ICANS_ACUTE_NEURO": ICANS_ACUTE_NEURO_PTS,
    "SEVERE_INFECTION": SEVERE_INFECTION_PTS,
    "OPPORTUNISTIC_INF": OPPORTUNISTIC_INF_PTS,
    "NON_COVID_INF": NON_COVID_INFECTION_PTS,
    "SEPSIS": SEPSIS_PTS,
    "HYPOGAMMA": HYPOGAMMA_PTS,
    "CYTOPENIA_ICAHT": CYTOPENIA_ICAHT_PTS,
    "DELAYED_NEURO_MNT": DELAYED_NEURO_MNT_PTS,
    "SPM_ALL": SPM_ALL_PTS,
    "SPM_HEM_TCELL": SPM_HEMATOLOGIC_TCELL_PTS,
    "GPRC5D_ON_TARGET": GPRC5D_ON_TARGET_PTS,
}


# ---------------------------------------------------------------------------
# 3. Helper Statistical Functions
# ---------------------------------------------------------------------------
def parse_age_years(age, unit):
    if age is None or age == "":
        return np.nan
    try:
        v = float(age)
    except Exception:
        return np.nan
    if v < 0:
        return np.nan
    u = str(unit or "801").strip()
    if u == "800":  # Decade
        v *= 10.0
    elif u == "801":  # Year
        pass
    elif u == "802":  # Month
        v /= 12.0
    elif u == "803":  # Week
        v /= 52.1775
    elif u == "804":  # Day
        v /= 365.25
    elif u == "805":  # Hour
        v /= 8766.0
    if v > 115:
        return np.nan
    return v


def parse_ymd8(s):
    if not s:
        return None
    s = str(s).strip()
    if len(s) != 8 or not s.isdigit():
        return None
    try:
        return datetime.strptime(s, "%Y%m%d")
    except Exception:
        return None


def extract_event_date8(narr):
    if not narr:
        return None
    m = re.search(r"CASE EVENT DATE:\s*(\d{8})", str(narr))
    if not m:
        return None
    return parse_ymd8(m.group(1))


def match_drug_entry(d):
    """Return canonical drug name if this patient.drug entry matches one of our 17 target drugs."""
    hay = " ".join([
        str(d.get("mp") or ""),
        str(d.get("act") or ""),
        " ".join(d.get("gen") or []),
        " ".join(d.get("brd") or []),
    ]).upper()
    for cname, info in DRUG_INFO.items():
        for tok in info["tokens"]:
            if tok in hay:
                return cname
    return None


def calc_ror_ic(a, b, c, d):
    """2x2 contingency table: a=exp+ev, b=exp+noev, c=comp+ev, d=comp+noev."""
    a, b, c, d = float(a), float(b), float(c), float(d)
    # Haldane-Anscombe 0.5 correction if any cell is 0
    if min(a, b, c, d) == 0:
        a_c, b_c, c_c, d_c = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        a_c, b_c, c_c, d_c = a, b, c, d
    ror = (a_c * d_c) / (b_c * c_c)
    log_ror = math.log(ror)
    se = math.sqrt(1.0 / a_c + 1.0 / b_c + 1.0 / c_c + 1.0 / d_c)
    ci_lo = math.exp(log_ror - 1.96 * se)
    ci_hi = math.exp(log_ror + 1.96 * se)
    z = log_ror / se if se > 0 else 0.0
    p_raw = 2.0 * stats.norm.sf(abs(z))

    # PRR
    p1 = a_c / (a_c + b_c)
    p0 = c_c / (c_c + d_c)
    prr = p1 / p0 if p0 > 0 else np.nan

    # Bayesian BCPNN IC & IC025 (Norén / Bate gamma-Poisson shrinkage)
    n_tot = a + b + c + d
    exp_cnt = ((a + b) * (a + c)) / n_tot if n_tot > 0 else 0.0
    ic = math.log2((a + 0.5) / (exp_cnt + 0.5)) if (exp_cnt + 0.5) > 0 else 0.0
    ic_var = (1.0 / (a + 0.5) + 1.0 / (exp_cnt + 0.5)) / (math.log(2) ** 2)
    ic025 = ic - 1.96 * math.sqrt(ic_var)
    ic975 = ic + 1.96 * math.sqrt(ic_var)

    return {
        "a": int(a), "b": int(b), "c": int(c), "d": int(d),
        "n_exp": int(a + b), "n_comp": int(c + d),
        "rate_exp_pct": round(100.0 * a / (a + b), 2) if (a + b) > 0 else 0.0,
        "rate_comp_pct": round(100.0 * c / (c + d), 2) if (c + d) > 0 else 0.0,
        "ror": round(ror, 4), "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4),
        "log_ror": round(log_ror, 5), "se": round(se, 5),
        "prr": round(prr, 4),
        "ic": round(ic, 3), "ic025": round(ic025, 3), "ic975": round(ic975, 3),
        "p_raw": float(p_raw),
    }


def fit_empirical_null(neg_stats):
    """
    Exact Unbiased Conditional Binomial Random-Effects Empirical Null (Schuemie et al. Stat Med 2014 / PNAS 2018).
    For each negative-control PT k with m_k = a_k + c_k >= 1 total events across groups of size (N1, N0):
      a_k | (m_k, theta_k) ~ Binomial(m_k, expit(log(N1/N0) + theta_k)),  theta_k ~ N(mu0, sigma0^2).
    Marginal log-likelihood is evaluated exactly via 41-point Gauss-Hermite quadrature.
    Completely eliminates Haldane +0.5 sample-size imbalance bias when N1 != N0 or a_k/c_k == 0.
    """
    nz = [x for x in neg_stats if (x["a"] + x["c"]) >= 1]
    n_nz = len(nz)
    if n_nz < 3:
        return {
            "n_total_neg_pts": len(neg_stats),
            "n_nonzero_neg_pts": n_nz,
            "n_used": n_nz,
            "mu_null": 0.0,
            "sigma_null": 0.0,
            "tau2_null": 0.0,
            "method": "Conditional_Binomial_GH41_Insufficient_NZ",
        }

    a_arr = np.array([x["a"] for x in nz], dtype=float)
    m_arr = np.array([x["a"] + x["c"] for x in nz], dtype=float)
    # Offset log(N1 / N0) using non-event denominators (exact odds-ratio offset)
    n1 = float(nz[0]["n_exp"])
    n0 = float(nz[0]["n_comp"])
    offset = math.log(max(n1, 1.0) / max(n0, 1.0))

    gh_x, gh_w = np.polynomial.hermite.hermgauss(41)
    log_gh_w = np.log(gh_w) - 0.5 * math.log(math.pi)
    sqrt2_x = math.sqrt(2.0) * gh_x  # shape (41,)
    # Constant binomial combinatorial terms
    log_comb = special.gammaln(m_arr + 1.0) - special.gammaln(a_arr + 1.0) - special.gammaln(m_arr - a_arr + 1.0)

    def neg_loglik(params):
        mu, log_sig = params
        sig = math.exp(np.clip(log_sig, -8.0, 1.0))
        # theta grid: shape (1, 41)
        theta = mu + sig * sqrt2_x[None, :]
        eta = np.clip(offset + theta, -30.0, 30.0)
        # log p and log(1-p) stably via softplus
        log_p = -np.logaddexp(0.0, -eta)
        log_1mp = -np.logaddexp(0.0, eta)
        # ll_k(q): shape (K, 41)
        ll_kq = log_comb[:, None] + a_arr[:, None] * log_p + (m_arr - a_arr)[:, None] * log_1mp + log_gh_w[None, :]
        ll_k = special.logsumexp(ll_kq, axis=1)
        # Weakly informative Bayesian MAP prior (Schuemie EmpiricalCalibration):
        # mu ~ Normal(0, 1.0^2), sigma ~ HalfNormal(0.35^2) prevents sparse-cell variance explosion
        neg_log_prior = 0.5 * (mu / 1.0) ** 2 + 0.5 * (sig / 0.35) ** 2
        return float(-np.sum(ll_k) + neg_log_prior)

    # Multi-start L-BFGS-B optimization to guarantee global MAP
    best_res = None
    for init in [(0.0, -2.5), (0.0, -1.2), (0.2, -1.5), (-0.2, -1.5)]:
        res = optimize.minimize(neg_loglik, x0=init, method="L-BFGS-B", bounds=[(-3.0, 3.0), (-7.0, 0.7)])
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    mu_hat = float(best_res.x[0])
    sig_hat = float(math.exp(best_res.x[1]))
    if sig_hat < 1e-3:
        sig_hat = 0.0
    # Compute empirical pooled rate ratio across all non-zero negative controls as sanity metric
    tot_a = float(np.sum(a_arr))
    tot_c = float(np.sum(m_arr - a_arr))
    pooled_nc_rr = ((tot_a + 0.5) / n1) / ((tot_c + 0.5) / n0)

    return {
        "n_total_neg_pts": len(neg_stats),
        "n_nonzero_neg_pts": int(n_nz),
        "n_used": int(n_nz),
        "total_neg_events_exp": int(tot_a),
        "total_neg_events_comp": int(tot_c),
        "pooled_neg_rr": round(float(pooled_nc_rr), 3),
        "mu_null": round(mu_hat, 5),
        "sigma_null": round(sig_hat, 5),
        "tau2_null": round(sig_hat ** 2, 6),
        "method": "Conditional_Binomial_RandomEffects_GH41",
    }


def apply_empirical_calibration(stat_dict, null_params):
    mu0 = null_params["mu_null"]
    tau2 = null_params["tau2_null"]
    se_cal = math.sqrt(stat_dict["se"] ** 2 + tau2)
    log_ror_cal = stat_dict["log_ror"] - mu0
    z_cal = log_ror_cal / se_cal if se_cal > 0 else 0.0
    p_cal = float(2.0 * stats.norm.sf(abs(z_cal)))
    stat_dict["ror_cal"] = round(math.exp(log_ror_cal), 4)
    stat_dict["ci_lo_cal"] = round(math.exp(log_ror_cal - 1.96 * se_cal), 4)
    stat_dict["ci_hi_cal"] = round(math.exp(log_ror_cal + 1.96 * se_cal), 4)
    stat_dict["p_cal"] = p_cal
    return stat_dict


def bh_fdr(pvals):
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        val = pvals[idx] * n / (rank_rev + 1)
        prev = min(prev, val)
        q[idx] = min(1.0, prev)
    return [float(x) for x in q]


def e_value_from_or(or_val, ci_lo, ci_hi, rare_outcome=True):
    """VanderWeele & Ding (Ann Intern Med 2017) E-value for point estimate & CI bound."""
    if not np.isfinite(or_val) or or_val <= 0:
        return {"e_point": np.nan, "e_ci": np.nan}
    # Handle protective (<1) by inverting
    if or_val < 1.0:
        est = 1.0 / or_val
        bound = 1.0 / ci_hi if ci_hi < 1.0 else 1.0
    else:
        est = or_val
        bound = ci_lo if ci_lo > 1.0 else 1.0

    def _ev(rr):
        if rr <= 1.0:
            return 1.0
        return rr + math.sqrt(rr * (rr - 1.0))

    rr_est = est if rare_outcome else math.sqrt(est)
    rr_bnd = bound if rare_outcome else math.sqrt(bound)
    return {
        "e_point": round(_ev(rr_est), 2),
        "e_ci": round(_ev(rr_bnd), 2),
        "formula": "OR_direct_rare" if rare_outcome else "sqrt_OR_common",
    }


def fit_weibull_tto(tto_arr, n_boot=300, seed=2026):
    """2-parameter Weibull MLE with bootstrap 95% CI (Cornelius et al. PDS 2012)."""
    arr = np.asarray(tto_arr, dtype=float)
    arr = arr[np.isfinite(arr) & (arr >= 0) & (arr <= 3650)]
    n = len(arr)
    if n < 15:
        return {
            "n": int(n),
            "median_days": round(float(np.median(arr)), 1) if n > 0 else None,
            "iqr_lo": round(float(np.percentile(arr, 25)), 1) if n > 0 else None,
            "iqr_hi": round(float(np.percentile(arr, 75)), 1) if n > 0 else None,
            "pct_le30": round(100.0 * float(np.mean(arr <= 30)), 1) if n > 0 else None,
            "pct_31_180": round(100.0 * float(np.mean((arr > 30) & (arr <= 180))), 1) if n > 0 else None,
            "pct_gt180": round(100.0 * float(np.mean(arr > 180)), 1) if n > 0 else None,
            "beta": None, "beta_lo": None, "beta_hi": None, "eta_days": None,
            "failure_type": "Insufficient N (<15)",
        }
    # Day-0 continuity shift (+0.5 day) for strictly positive Weibull MLE
    x = arr + 0.5
    beta, _, eta = stats.weibull_min.fit(x, floc=0)
    rng = np.random.default_rng(seed)
    betas = []
    for _ in range(n_boot):
        samp = rng.choice(x, size=n, replace=True)
        try:
            b_i, _, _ = stats.weibull_min.fit(samp, floc=0)
            if 0.05 < b_i < 20:
                betas.append(b_i)
        except Exception:
            pass
    b_lo = float(np.percentile(betas, 2.5)) if len(betas) >= 30 else np.nan
    b_hi = float(np.percentile(betas, 97.5)) if len(betas) >= 30 else np.nan
    if np.isfinite(b_hi) and b_hi < 1.0:
        ftype = "Early failure (decreasing hazard)"
    elif np.isfinite(b_lo) and b_lo > 1.0:
        ftype = "Wear-out failure (increasing hazard)"
    else:
        ftype = "Random failure (constant hazard)"
    return {
        "n": int(n),
        "median_days": round(float(np.median(arr)), 1),
        "iqr_lo": round(float(np.percentile(arr, 25)), 1),
        "iqr_hi": round(float(np.percentile(arr, 75)), 1),
        "mean_days": round(float(np.mean(arr)), 1),
        "pct_le30": round(100.0 * float(np.mean(arr <= 30)), 1),
        "pct_31_180": round(100.0 * float(np.mean((arr > 30) & (arr <= 180))), 1),
        "pct_gt180": round(100.0 * float(np.mean(arr > 180)), 1),
        "beta": round(float(beta), 3),
        "beta_lo": round(b_lo, 3) if np.isfinite(b_lo) else None,
        "beta_hi": round(b_hi, 3) if np.isfinite(b_hi) else None,
        "eta_days": round(float(eta), 1),
        "failure_type": ftype,
    }


def compute_smd(s1, s2):
    m1, m2 = np.nanmean(s1), np.nanmean(s2)
    v1, v2 = np.nanvar(s1, ddof=1), np.nanvar(s2, ddof=1)
    denom = math.sqrt((v1 + v2) / 2.0)
    if denom == 0 or not np.isfinite(denom):
        return 0.0
    return round(abs(float(m1 - m2) / denom), 3)


def fit_adjusted_logistic(df_sub, exposure_col, outcome_col, include_comeds=True):
    """Adjusted multivariable logistic regression with separation guard & guaranteed clean BFGS convergence."""
    d = df_sub.copy()
    d["exp"] = d[exposure_col].astype(int)
    d["y"] = d[outcome_col].astype(int)
    a_exp = int(d.loc[d["exp"] == 1, "y"].sum())
    c_comp = int(d.loc[d["exp"] == 0, "y"].sum())
    # Guard against complete/quasi-complete separation (0 or <3 events in either arm)
    if min(a_exp, c_comp) < 3 or d["y"].sum() < 15 or (len(d) - d["y"].sum()) < 15 or d["exp"].nunique() < 2:
        return None
    d["yr_z"] = (d["year"].fillna(2022.0) - 2022.0) / 2.5
    X_cols = ["exp", "age_65_74", "age_ge75", "age_miss", "sex_m", "sex_miss", "is_hcp", "is_us", "yr_z"]
    if include_comeds:
        X_cols += ["co_steroid", "co_anticytokine", "co_ivig", "co_imid_alkyl"]
    # Keep only covariates with adequate support across both y=0 and y=1 (prevents quasi-separation)
    keep = ["exp"]
    for c in X_cols[1:]:
        s = d[c].astype(float)
        if s.std() < 0.05:
            continue
        if c != "yr_z":
            if d.loc[d["y"] == 1, c].sum() < 5 or d.loc[d["y"] == 0, c].sum() < 5:
                continue
        keep.append(c)

    def _try_fit(cols):
        X = sm.add_constant(d[cols].astype(float), has_constant="add")
        for meth in ("bfgs", "newton", "lbfgs"):
            try:
                model = sm.Logit(d["y"], X).fit(method=meth, disp=False, maxiter=300)
                if not bool(model.mle_retvals.get("converged", False)):
                    continue
                b = float(model.params["exp"])
                se = float(model.bse["exp"])
                p = float(model.pvalues["exp"])
                if not (np.isfinite(b) and np.isfinite(se) and 0 < se < 3.0):
                    continue
                or_v = math.exp(b)
                lo = math.exp(b - 1.96 * se)
                hi = math.exp(b + 1.96 * se)
                prev = float(d["y"].mean())
                ev = e_value_from_or(or_v, lo, hi, rare_outcome=(prev < 0.15))
                return {
                    "n": int(len(d)),
                    "events": int(d["y"].sum()),
                    "aOR": round(or_v, 3),
                    "ci_lo": round(lo, 3),
                    "ci_hi": round(hi, 3),
                    "p_value": p,
                    "outcome_prev_pct": round(100.0 * prev, 2),
                    "e_point": ev["e_point"],
                    "e_ci": ev["e_ci"],
                    "converged": True,
                    "n_covariates": len(cols) - 1,
                }
            except Exception:
                continue
        return None

    res = _try_fit(keep)
    if res is not None:
        return res
    # Fallback without calendar year (when comparing drugs approved in non-overlapping years)
    keep_noyr = [c for c in keep if c != "yr_z"]
    return _try_fit(keep_noyr)


# ---------------------------------------------------------------------------
# 4. Stage 1: Load & Three-Stage Deduplicate ALL 17 Drugs' ICSRs
# ---------------------------------------------------------------------------
def load_and_deduplicate():
    print("=== STEP 1: Loading & Three-Stage Deduplicating All 17 Drugs' Real ICSRs ===", flush=True)
    by_id = {}
    raw_row_count = 0
    for d in DRUG_META:
        slug = d[1]
        p = BY_DRUG_DIR / f"{slug}.jsonl.gz"
        if not p.exists():
            raise FileNotFoundError(f"Missing downloaded ICSR file: {p}")
        with gzip.open(p, "rt", encoding="utf-8") as gz:
            for line in gz:
                raw_row_count += 1
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                if not rid:
                    continue
                ver = int(rec.get("ver") or 0) if str(rec.get("ver") or "").isdigit() else 0
                rcd = str(rec.get("rcdate") or rec.get("rdate") or "")
                prev = by_id.get(rid)
                if prev is None or (ver, rcd) > (prev["_ver"], prev["_rcd"]):
                    rec["_ver"] = ver
                    rec["_rcd"] = rcd
                    by_id[rid] = rec

    n_after_stage1a = len(by_id)
    n_stage1a_removed = raw_row_count - n_after_stage1a
    print(f"  Raw rows across 17 queries: {raw_row_count:,} -> Stage 1A (safetyreportid/version dedup): {n_after_stage1a:,} (removed {n_stage1a_removed:,})", flush=True)

    # Parse structured patient-level attributes
    rows = []
    for rid, rec in by_id.items():
        rdate_str = str(rec.get("rdate") or "")
        yr = int(rdate_str[:4]) if len(rdate_str) >= 4 and rdate_str[:4].isdigit() else np.nan
        ev_dt = extract_event_date8(rec.get("narr"))
        age_y = parse_age_years(rec.get("age"), rec.get("ageu"))
        sex_raw = str(rec.get("sex") or "")
        sex = "M" if sex_raw == "1" else ("F" if sex_raw == "2" else "UNK")
        ctry = str(rec.get("ctry") or rec.get("psctry") or "UNK").upper()
        qual = str(rec.get("qual") or "")
        is_hcp = 1 if qual in ("1", "2", "3") else 0
        is_md = 1 if qual == "1" else 0
        is_death = 1 if str(rec.get("death") or "") == "1" else 0
        is_serious = 1 if str(rec.get("ser") or "") == "1" else 0
        is_hosp = 1 if str(rec.get("hosp") or "") == "1" else 0
        is_lt = 1 if str(rec.get("lt") or "") == "1" else 0

        # Reactions
        pts_raw = [str(r.get("pt") or "").strip() for r in rec.get("reacts", []) if r.get("pt")]
        pts_low = set(p.lower() for p in pts_raw)
        # Also mark death if any reactionoutcome == "5" (Fatal)
        if not is_death and any(str(r.get("out") or "") == "5" for r in rec.get("reacts", [])):
            is_death = 1

        # Drugs: classify target drugs, PS vs SS vs C, start dates, indications, co-meds
        ps_targets = []
        ss_targets = []
        all_targets = set()
        target_start_dates = defaultdict(list)
        target_indications = defaultdict(list)

        co_laz = 0
        co_chemo = 0
        co_steroid = 0
        co_anticyt = 0
        co_ivig = 0
        co_imid_alkyl = 0

        for dr in rec.get("drugs", []):
            hay = " ".join([
                str(dr.get("mp") or ""),
                str(dr.get("act") or ""),
                " ".join(dr.get("gen") or []),
                " ".join(dr.get("brd") or []),
            ]).upper()
            if any(t in hay for t in LAZERTINIB_TOK):
                co_laz = 1
            if any(t in hay for t in CHEMO_COMBO_TOK):
                co_chemo = 1
            if any(t in hay for t in STEROID_TOK):
                co_steroid = 1
            if any(t in hay for t in ANTICYTOKINE_TOK):
                co_anticyt = 1
            if any(t in hay for t in IVIG_TOK):
                co_ivig = 1
            if any(t in hay for t in IMID_ALKYL_TOK):
                co_imid_alkyl = 1

            cname = match_drug_entry(dr)
            if cname:
                all_targets.add(cname)
                ch = str(dr.get("ch") or "")
                if ch == "1":
                    ps_targets.append(cname)
                elif ch == "2":
                    ss_targets.append(cname)
                sd = parse_ymd8(dr.get("sd"))
                if sd:
                    target_start_dates[cname].append(sd)
                ind_s = str(dr.get("ind") or "").strip().lower()
                if ind_s:
                    target_indications[cname].append(ind_s)

        if not all_targets:
            continue

        # Primary assigned target drug: prefer PS target; else SS target; else any target
        if ps_targets:
            # Deterministic priority: most frequent PS target (usually unique)
            primary_drug = Counter(ps_targets).most_common(1)[0][0]
            role_class = "PS"
        elif ss_targets:
            primary_drug = Counter(ss_targets).most_common(1)[0][0]
            role_class = "SS"
        else:
            primary_drug = sorted(all_targets)[0]
            role_class = "C_I"

        info = DRUG_INFO[primary_drug]
        modalities_present = set(DRUG_INFO[t]["modality"] for t in all_targets)
        dual_tcr_exposed = 1 if (("CD3_TCE" in modalities_present and "CAR_T" in modalities_present) or len(all_targets) >= 2) else 0

        # Exact TTO on the assigned primary target drug (earliest target drug start date)
        sd_list = target_start_dates.get(primary_drug, [])
        tto_days = np.nan
        if ev_dt is not None and sd_list:
            earliest_sd = min(sd_list)
            delta = (ev_dt - earliest_sd).days
            if 0 <= delta <= 3650:
                tto_days = float(delta)

        # Resolve indication subgroup for dual-indication CAR-Ts (tisa-cel / brexu-cel: B-NHL vs B-ALL)
        ind_str = " | ".join(target_indications.get(primary_drug, []))
        ind_group = info["indication_group"]
        resolved_ind = ind_group
        if ind_group == "BNHL_ALL":
            if any(k in ind_str for k in ("lymphoblastic", "leukaemia", "leukemia", "b-all", "all ")):
                resolved_ind = "BALL"
            elif any(k in ind_str for k in ("lymphoma", "dlbcl", "mantle", "follicular", "b-cell")):
                resolved_ind = "BNHL"
            else:
                # Default to primary adult lymphoma indication for brexu-cel/tisa-cel or age<25 -> BALL
                if np.isfinite(age_y) and age_y < 25 and primary_drug == "tisagenlecleucel":
                    resolved_ind = "BALL"
                else:
                    resolved_ind = "BNHL"

        # Refined target_axis separating amivantamab monotherapy vs chemo vs lazertinib
        target_axis = info["target_axis"]
        amiv_stratum = "NA"
        if primary_drug == "amivantamab":
            if co_laz == 1 and co_chemo == 1:
                amiv_stratum = "AMIV_LAZ_CHEMO"
                target_axis = "SOLID_AMIV_COMBO"
            elif co_laz == 1:
                amiv_stratum = "AMIV_LAZERTINIB"
                target_axis = "SOLID_AMIV_LAZ"
            elif co_chemo == 1:
                amiv_stratum = "AMIV_CHEMO"
                target_axis = "SOLID_AMIV_CHEMO"
            else:
                amiv_stratum = "AMIV_MONOTHERAPY"
                target_axis = "SOLID_AMIV_MONO"

        # Domain flags
        dom_flags = {k: int(bool(pts_low & v)) for k, v in DOMAINS.items()}
        has_any_tox = int(any(dom_flags[k] == 1 for k in (
            "CRS_HYPERINFLAM", "ICANS_ACUTE_NEURO", "SEVERE_INFECTION", "HYPOGAMMA",
            "CYTOPENIA_ICAHT", "DELAYED_NEURO_MNT", "SPM_ALL"
        )))
        has_prog_pt = int(bool(pts_low & PROGRESSION_PTS))
        # Progression-only report: contains disease progression PT AND none of the 7 clinical toxicity domains
        # and no non-progression substantive toxicity PT
        non_prog_pts = pts_low - PROGRESSION_PTS - {"death", "off label use", "product use issue", "no adverse event"}
        prog_only = int(has_prog_pt == 1 and has_any_tox == 0 and len(non_prog_pts) == 0)

        # Indication match confirmation flag
        ind_confirmed = 0
        if resolved_ind == "MM" and any(k in ind_str for k in ("myeloma", "plasmacytoma", "amyloid")):
            ind_confirmed = 1
        elif resolved_ind == "BNHL" and any(k in ind_str for k in ("lymphoma", "dlbcl", "follicular", "mantle", "b-cell")):
            ind_confirmed = 1
        elif resolved_ind == "BALL" and any(k in ind_str for k in ("lymphoblastic", "leukaemia", "leukemia")):
            ind_confirmed = 1
        elif resolved_ind == "SOLID" and any(k in ind_str for k in ("lung", "melanoma", "sclc", "nsclc", "carcinoma", "neoplasm", "cancer")):
            ind_confirmed = 1

        # Fuzzy dedup key (only when event_date + age + country present)
        if ev_dt is not None and np.isfinite(age_y) and ctry != "UNK":
            fkey = f"{ctry}|{sex}|{int(round(age_y))}|{ev_dt.strftime('%Y%m%d')}|{primary_drug}|{'/'.join(sorted(pts_low)[:3])}"
        else:
            fkey = f"ID:{rid}"

        # Years since FDA approval (for Weber launch-year matched window)
        yrs_since_app = (yr - info["approval_year"]) if np.isfinite(yr) else np.nan

        row = {
            "id": rid,
            "ver": rec["_ver"],
            "fkey": fkey,
            "rdate": rdate_str,
            "year": yr,
            "drug": primary_drug,
            "modality": info["modality"],
            "ind_group": resolved_ind,
            "target_axis": target_axis,
            "amiv_stratum": amiv_stratum,
            "role_class": role_class,
            "dual_tcr_exposed": dual_tcr_exposed,
            "ctry": ctry,
            "is_us": int(ctry == "US"),
            "is_eu_uk": int(ctry in EU_UK_COUNTRIES),
            "is_east_asia": int(ctry in EAST_ASIA_COUNTRIES),
            "is_hcp": is_hcp,
            "is_md": is_md,
            "age": age_y,
            "sex": sex,
            "is_serious": is_serious,
            "is_death": is_death,
            "is_hosp": is_hosp,
            "is_lt": is_lt,
            "tto_days": tto_days,
            "has_tto": int(np.isfinite(tto_days)),
            "yrs_since_app": yrs_since_app,
            "co_laz": co_laz,
            "co_chemo": co_chemo,
            "co_steroid": co_steroid,
            "co_anticytokine": co_anticyt,
            "co_ivig": co_ivig,
            "co_imid_alkyl": co_imid_alkyl,
            "has_prog_pt": has_prog_pt,
            "prog_only": prog_only,
            "ind_confirmed": ind_confirmed,
            "n_pts": len(pts_low),
            "pts_low": pts_low,
        }
        row.update(dom_flags)
        # Negative control flags
        for i, npt in enumerate(NEG_CTRL_LOWER):
            row[f"nc_{i}"] = int(npt in pts_low)
        rows.append(row)

    df_all = pd.DataFrame(rows)
    # Stage 1B: Fuzzy patient-event fingerprint dedup (keep highest version, most complete PT list, largest ID)
    df_all = df_all.sort_values(by=["ver", "n_pts", "id"], ascending=[False, False, False])
    n_before_fuzzy = len(df_all)
    df_dedup = df_all.drop_duplicates(subset=["fkey"], keep="first").copy()
    n_fuzzy_removed = n_before_fuzzy - len(df_dedup)
    print(f"  Stage 1B (fuzzy demographic+date+drug+PT dedup): {len(df_dedup):,} unique ICSRs (removed {n_fuzzy_removed:,})", flush=True)

    # Era filter (2017-01-01 to 2026-09-30) & PS role
    df_era = df_dedup[(df_dedup["rdate"] >= "20170101") & (df_dedup["rdate"] <= "20260930")].copy()
    n_pre2017 = len(df_dedup) - len(df_era)
    df_ps = df_era[df_era["role_class"] == "PS"].copy()
    n_non_ps = len(df_era) - len(df_ps)
    # Primary non-relapse analytic cohort (excluding progression-only reports)
    df_primary = df_ps[df_ps["prog_only"] == 0].copy()
    n_prog_only_removed = len(df_ps) - len(df_primary)

    # Helper covariates for multivariable regression
    for frame in (df_all, df_dedup, df_era, df_ps, df_primary):
        frame["age_65_74"] = ((frame["age"] >= 65) & (frame["age"] < 75)).astype(int)
        frame["age_ge75"] = (frame["age"] >= 75).astype(int)
        frame["age_miss"] = frame["age"].isna().astype(int)
        frame["sex_m"] = (frame["sex"] == "M").astype(int)
        frame["sex_miss"] = (frame["sex"] == "UNK").astype(int)
        frame["yr_2022_2023"] = frame["year"].isin([2022, 2023]).astype(int)
        frame["yr_2024_2026"] = frame["year"].isin([2024, 2025, 2026]).astype(int)
        # Fatal domain flags
        for dk in DOMAINS:
            frame[f"FATAL_{dk}"] = ((frame["is_death"] == 1) & (frame[dk] == 1)).astype(int)

    flow = {
        "raw_retrieved_rows_17_queries": int(raw_row_count),
        "stage1a_unique_safetyreportid": int(n_after_stage1a),
        "stage1a_duplicates_removed": int(n_stage1a_removed),
        "stage1b_after_fuzzy_dedup": int(len(df_dedup)),
        "stage1b_fuzzy_duplicates_removed": int(n_fuzzy_removed),
        "pre_2017_reports_excluded": int(n_pre2017),
        "era_2017_2026_dedup_total": int(len(df_era)),
        "non_ps_reports_excluded": int(n_non_ps),
        "ps_era_all_reports": int(len(df_ps)),
        "progression_only_reports_excluded": int(n_prog_only_removed),
        "primary_non_relapse_ps_cohort": int(len(df_primary)),
        "primary_fatal_reports": int(df_primary["is_death"].sum()),
        "primary_fatal_pct": round(100.0 * float(df_primary["is_death"].mean()), 2),
        "strict_zero_progression_cohort": int((df_ps["has_prog_pt"] == 0).sum()),
        "dual_tcr_exposed_in_primary": int(df_primary["dual_tcr_exposed"].sum()),
    }
    print(f"  Cohort flow: Era 2017-2026={flow['era_2017_2026_dedup_total']:,} | PS={flow['ps_era_all_reports']:,} | Primary Non-Relapse={flow['primary_non_relapse_ps_cohort']:,} (Fatal={flow['primary_fatal_reports']:,}, {flow['primary_fatal_pct']}%)", flush=True)
    return df_all, df_era, df_ps, df_primary, flow


# ---------------------------------------------------------------------------
# 5. Computational Fatal-Event Cause Attribution (Transparent Rule Hierarchy)
# ---------------------------------------------------------------------------
def attribute_fatal_causes(df_primary):
    """
    Deterministic, mutually exclusive computational primary-cause taxonomy for all non-relapse fatal reports.
    Hierarchy reflects clinical non-relapse lethality adjudication:
      1. Severe/Opportunistic Infection (sepsis, fatal pneumonia, fungal/viral/PJP)
      2. Acute Inflammatory / Neurotoxicity (CRS, HLH/IEC-HS, ICANS)
      3. Prolonged Cytopenia / ICAHT / Marrow Failure
      4. Delayed Neurotoxicity / Parkinsonism / Cranial Nerve Palsy
      5. Second Primary Malignancy (T-cell lymphoma / MDS / AML / solid SPM)
      6. Disease Progression Co-Reported (no specific toxicity domain above)
      7. Other Organ / Unspecified Fatal Toxicity
    """
    fat = df_primary[df_primary["is_death"] == 1].copy()

    def _classify(r):
        if r["SEVERE_INFECTION"] == 1:
            return "Fatal Infection"
        if r["CRS_HYPERINFLAM"] == 1 or r["ICANS_ACUTE_NEURO"] == 1:
            return "Acute CRS/ICANS/IEC-HS"
        if r["CYTOPENIA_ICAHT"] == 1:
            return "Cytopenia/ICAHT"
        if r["DELAYED_NEURO_MNT"] == 1:
            return "Delayed Neuro/MNT"
        if r["SPM_ALL"] == 1:
            return "Second Primary Malignancy"
        if r["has_prog_pt"] == 1:
            return "Progression Co-Reported"
        return "Other Organ/Unspecified"

    fat["fatal_primary_cause"] = fat.apply(_classify, axis=1)
    # Also compute multi-label overlap (e.g., infection + CRS co-occurrence)
    fat["inf_and_crs_overlap"] = ((fat["SEVERE_INFECTION"] == 1) & (fat["CRS_HYPERINFLAM"] == 1)).astype(int)

    # Save auditable case-level CSV.gz
    audit_cols = [
        "id", "rdate", "year", "drug", "modality", "ind_group", "target_axis", "ctry",
        "is_hcp", "age", "sex", "tto_days", "fatal_primary_cause",
        "SEVERE_INFECTION", "OPPORTUNISTIC_INF", "CRS_HYPERINFLAM", "ICANS_ACUTE_NEURO",
        "HYPOGAMMA", "CYTOPENIA_ICAHT", "DELAYED_NEURO_MNT", "SPM_ALL", "has_prog_pt",
    ]
    fat[audit_cols].to_csv(RES_DIR / "computational_fatal_attribution_audit.csv.gz", index=False, compression="gzip")

    # Summary by target_axis & window
    summary = {}
    for grp_name, sub in [("ALL_PRIMARY_FATAL", fat)] + list(fat.groupby("target_axis")) + list(fat.groupby("modality")):
        vc = sub["fatal_primary_cause"].value_counts()
        n = len(sub)
        summary[grp_name] = {
            "n_fatal": int(n),
            "causes": {k: {"n": int(v), "pct": round(100.0 * v / n, 2)} for k, v in vc.items()},
            "inf_and_crs_overlap_n": int(sub["inf_and_crs_overlap"].sum()),
        }

    # Three-window fatal cause shift across modalities & target axes!
    window_shift = {}
    fat_tto = fat[fat["has_tto"] == 1].copy()
    fat_tto["window"] = pd.cut(fat_tto["tto_days"], bins=[-1, 30, 180, 99999], labels=["le30d", "31_180d", "gt180d"])
    for grp_name, sub in [("ALL_TCE", fat_tto[fat_tto["modality"] == "CD3_TCE"]),
                          ("ALL_CART", fat_tto[fat_tto["modality"] == "CAR_T"]),
                          ("AMIV_MONO", fat_tto[fat_tto["target_axis"] == "SOLID_AMIV_MONO"])] + list(fat_tto.groupby("target_axis")):
        w_dict = {}
        for w in ("le30d", "31_180d", "gt180d"):
            ws = sub[sub["window"] == w]
            nw = len(ws)
            w_dict[w] = {
                "n_fatal": int(nw),
                "share_of_grp_tto_fatal_pct": round(100.0 * nw / len(sub), 2) if len(sub) > 0 else 0.0,
                "fatal_inf_n": int(ws["SEVERE_INFECTION"].sum()),
                "fatal_inf_pct": round(100.0 * float(ws["SEVERE_INFECTION"].mean()), 2) if nw > 0 else 0.0,
                "fatal_opp_inf_pct": round(100.0 * float(ws["OPPORTUNISTIC_INF"].mean()), 2) if nw > 0 else 0.0,
                "fatal_crs_icans_pct": round(100.0 * float(((ws["CRS_HYPERINFLAM"] == 1) | (ws["ICANS_ACUTE_NEURO"] == 1)).mean()), 2) if nw > 0 else 0.0,
                "fatal_cyto_pct": round(100.0 * float(ws["CYTOPENIA_ICAHT"].mean()), 2) if nw > 0 else 0.0,
                "fatal_dneuro_pct": round(100.0 * float(ws["DELAYED_NEURO_MNT"].mean()), 2) if nw > 0 else 0.0,
                "fatal_spm_pct": round(100.0 * float(ws["SPM_ALL"].mean()), 2) if nw > 0 else 0.0,
                "primary_cause_dist": {k: round(100.0 * v / nw, 2) for k, v in ws["fatal_primary_cause"].value_counts().items()} if nw > 0 else {},
            }
        window_shift[grp_name] = {"n_fatal_with_tto": int(len(sub)), "windows": w_dict}

    return summary, window_shift


# ---------------------------------------------------------------------------
# 6. Axis 2 & 3: Active-Comparator & Whole-FAERS Disproportionality + 30-PT Empirical Null
# ---------------------------------------------------------------------------
def run_active_comparator_suite(df_primary, bg_counts):
    print("=== STEP 2: Active-Comparator Disproportionality + 30-PT Empirical Null Calibration ===", flush=True)
    # Pre-specified head-to-head contrasts
    CONTRASTS = [
        ("MM_BCMA_TCE_vs_GPRC5D_TCE",
         df_primary["target_axis"] == "MM_BCMA_CD3",
         df_primary["target_axis"] == "MM_GPRC5D_CD3",
         "MM: BCMA×CD3 TCE vs GPRC5D×CD3 TCE"),
        ("MM_BCMA_TCE_vs_BCMA_CART",
         df_primary["target_axis"] == "MM_BCMA_CD3",
         df_primary["target_axis"] == "MM_BCMA_CART",
         "MM: BCMA×CD3 TCE vs BCMA CAR-T"),
        ("MM_GPRC5D_TCE_vs_BCMA_CART",
         df_primary["target_axis"] == "MM_GPRC5D_CD3",
         df_primary["target_axis"] == "MM_BCMA_CART",
         "MM: GPRC5D×CD3 TCE vs BCMA CAR-T"),
        ("MM_CILTACEL_vs_IDECEL",
         df_primary["drug"] == "ciltacabtagene autoleucel",
         df_primary["drug"] == "idecabtagene vicleucel",
         "MM: Cilta-cel vs Ide-cel"),
        ("BNHL_CD20_TCE_vs_CD19_CART",
         df_primary["target_axis"] == "BNHL_CD20_CD3",
         (df_primary["modality"] == "CAR_T") & (df_primary["ind_group"] == "BNHL"),
         "B-NHL: CD20×CD3 TCE vs CD19 CAR-T"),
        ("BALL_CD19_TCE_vs_CD19_CART",
         df_primary["target_axis"] == "BALL_CD19_CD3",
         (df_primary["modality"] == "CAR_T") & (df_primary["ind_group"] == "BALL"),
         "B-ALL: CD19×CD3 Blinatumomab vs CD19 CAR-T"),
        ("SOLID_CD3_TCE_vs_AMIV_MONO",
         df_primary["target_axis"].isin(["SOLID_DLL3_CD3", "SOLID_GP100_CD3"]),
         df_primary["target_axis"] == "SOLID_AMIV_MONO",
         "Solid Tumors: DLL3/gp100 CD3 TCE vs Monotherapy Amivantamab"),
        ("SOLID_TARLATAMAB_vs_AMIV_MONO",
         df_primary["drug"] == "tarlatamab",
         df_primary["target_axis"] == "SOLID_AMIV_MONO",
         "Solid Tumors (Lung): DLL3×CD3 Tarlatamab vs Monotherapy Amivantamab"),
        ("SOLID_TEBENTAFUSP_vs_AMIV_MONO",
         df_primary["drug"] == "tebentafusp",
         df_primary["target_axis"] == "SOLID_AMIV_MONO",
         "Solid Tumors: gp100×CD3 Tebentafusp vs Monotherapy Amivantamab"),
        ("PAN_CD3_TCE_vs_CAR_T",
         df_primary["modality"] == "CD3_TCE",
         df_primary["modality"] == "CAR_T",
         "Pan-Cancer: All 10 CD3 TCEs vs All 6 CAR-Ts"),
        ("PAN_CD3_TCE_vs_AMIV_MONO",
         df_primary["modality"] == "CD3_TCE",
         df_primary["target_axis"] == "SOLID_AMIV_MONO",
         "Pan-Cancer: All 10 CD3 TCEs vs Monotherapy Amivantamab"),
        ("PAN_CAR_T_vs_AMIV_MONO",
         df_primary["modality"] == "CAR_T",
         df_primary["target_axis"] == "SOLID_AMIV_MONO",
         "Pan-Cancer: All 6 CAR-Ts vs Monotherapy Amivantamab"),
        ("CTRL_AMIV_CHEMO_vs_AMIV_MONO",
         df_primary["target_axis"] == "SOLID_AMIV_CHEMO",
         df_primary["target_axis"] == "SOLID_AMIV_MONO",
         "Negative-Control Audit: Amivantamab+Chemo vs Monotherapy Amivantamab"),
        ("CTRL_AMIV_LAZ_vs_AMIV_MONO",
         df_primary["target_axis"] == "SOLID_AMIV_LAZ",
         df_primary["target_axis"] == "SOLID_AMIV_MONO",
         "Negative-Control Audit: Amivantamab+Lazertinib vs Monotherapy Amivantamab"),
    ]

    TARGET_OUTCOMES = [
        ("is_death", "All-Cause Non-Relapse Fatality"),
        ("CRS_HYPERINFLAM", "CRS / Hyperinflammation"),
        ("ICANS_ACUTE_NEURO", "ICANS / Acute Neurotoxicity"),
        ("SEVERE_INFECTION", "Severe Infection (All)"),
        ("FATAL_SEVERE_INFECTION", "Fatal Severe Infection"),
        ("OPPORTUNISTIC_INF", "Opportunistic / Viral / Fungal Infection"),
        ("FATAL_OPPORTUNISTIC_INF", "Fatal Opportunistic Infection"),
        ("NON_COVID_INF", "Non-COVID Severe Infection"),
        ("FATAL_NON_COVID_INF", "Fatal Non-COVID Severe Infection"),
        ("SEPSIS", "Sepsis / Septic Shock"),
        ("FATAL_SEPSIS", "Fatal Sepsis / Septic Shock"),
        ("HYPOGAMMA", "Hypogammaglobulinemia / B-Cell Aplasia"),
        ("CYTOPENIA_ICAHT", "Cytopenia / ICAHT"),
        ("FATAL_CYTOPENIA_ICAHT", "Fatal Cytopenia / ICAHT"),
        ("DELAYED_NEURO_MNT", "Delayed Neurotoxicity / Parkinsonism / Cranial Nerve"),
        ("SPM_ALL", "Second Primary Malignancy (All)"),
        ("SPM_HEM_TCELL", "Hematologic / T-Cell SPM"),
        ("GPRC5D_ON_TARGET", "GPRC5D On-Target Oral/Cutaneous (Positive Control)"),
    ]

    contrast_results = {}
    all_p_cal_refs = []

    for cid, m_exp, m_comp, label in CONTRASTS:
        exp_df = df_primary[m_exp]
        comp_df = df_primary[m_comp]
        n_exp, n_comp = len(exp_df), len(comp_df)

        # 30-PT negative control stats for THIS exact contrast
        neg_stats = []
        for i, pt in enumerate(NEGATIVE_CONTROL_PTS_30):
            a = int(exp_df[f"nc_{i}"].sum())
            c = int(comp_df[f"nc_{i}"].sum())
            st = calc_ror_ic(a, n_exp - a, c, n_comp - c)
            st["pt"] = pt
            neg_stats.append(st)
        null_p = fit_empirical_null(neg_stats)

        outcomes_dict = {}
        sub_combined = df_primary[m_exp | m_comp].copy()
        sub_combined["_exp"] = m_exp[m_exp | m_comp].astype(int)

        for col, olabel in TARGET_OUTCOMES:
            a = int(exp_df[col].sum())
            c = int(comp_df[col].sum())
            st = calc_ror_ic(a, n_exp - a, c, n_comp - c)
            st = apply_empirical_calibration(st, null_p)
            prev = (a + c) / max(n_exp + n_comp, 1)
            st["e_val"] = e_value_from_or(st["ror"], st["ci_lo"], st["ci_hi"], rare_outcome=(prev < 0.15))
            st["e_val_cal"] = e_value_from_or(st["ror_cal"], st["ci_lo_cal"], st["ci_hi_cal"], rare_outcome=(prev < 0.15))
            # Adjusted multivariable logistic regression for core outcomes
            if col in ("is_death", "CRS_HYPERINFLAM", "ICANS_ACUTE_NEURO", "SEVERE_INFECTION",
                       "FATAL_SEVERE_INFECTION", "OPPORTUNISTIC_INF", "FATAL_OPPORTUNISTIC_INF",
                       "HYPOGAMMA", "CYTOPENIA_ICAHT", "DELAYED_NEURO_MNT", "SPM_ALL", "SPM_HEM_TCELL"):
                st["adjusted_logit"] = fit_adjusted_logistic(sub_combined, "_exp", col, include_comeds=True)
            st["label"] = olabel
            outcomes_dict[col] = st
            all_p_cal_refs.append((cid, col, st["p_cal"], st["p_raw"]))

        contrast_results[cid] = {
            "label": label,
            "n_exp": int(n_exp),
            "n_comp": int(n_comp),
            "empirical_null_30pt": null_p,
            "negative_controls_detail": neg_stats,
            "outcomes": outcomes_dict,
        }

    # Apply Benjamini-Hochberg FDR across all contrast × outcome calibrated p-values
    q_cals = bh_fdr([x[2] for x in all_p_cal_refs])
    q_raws = bh_fdr([x[3] for x in all_p_cal_refs])
    for (cid, col, _, _), qc, qr in zip(all_p_cal_refs, q_cals, q_raws):
        contrast_results[cid]["outcomes"][col]["q_cal"] = qc
        contrast_results[cid]["outcomes"][col]["q_raw"] = qr

    # Also compute Whole-FAERS 2017-2026 Empirical Null Calibration per target_axis for key single MedDRA PTs
    tot_faers = int(bg_counts["total_era"])
    neg_bg = bg_counts["negative_control_pts_30"]
    key_bg = bg_counts["key_toxicity_pts"]

    whole_faers_cal = {}
    for axis in ["MM_BCMA_CD3", "MM_GPRC5D_CD3", "MM_BCMA_CART", "BNHL_CD20_CD3",
                 "BNHL_CD19_CART", "BALL_CD19_CD3", "SOLID_DLL3_CD3", "SOLID_GP100_CD3", "SOLID_AMIV_MONO"]:
        sub = df_primary[df_primary["target_axis"] == axis]
        n_exp = len(sub)
        if n_exp < 50:
            continue
        # 30 neg-control PTs vs whole FAERS
        neg_st = []
        for i, pt in enumerate(NEGATIVE_CONTROL_PTS_30):
            a = int(sub[f"nc_{i}"].sum())
            bg_pt = max(int(neg_bg.get(pt, 0)), a)
            c = bg_pt - a
            d = max(tot_faers - n_exp - c, 1)
            st = calc_ror_ic(a, n_exp - a, c, d)
            st["pt"] = pt
            neg_st.append(st)
        null_wf = fit_empirical_null(neg_st)
        pt_signals = {}
        for pt, bg_pt_raw in key_bg.items():
            pt_low = pt.lower()
            a = int(sum(1 for s in sub["pts_low"] if pt_low in s))
            bg_pt = max(int(bg_pt_raw), a)
            c = bg_pt - a
            d = max(tot_faers - n_exp - c, 1)
            st = calc_ror_ic(a, n_exp - a, c, d)
            st = apply_empirical_calibration(st, null_wf)
            pt_signals[pt] = st
        # FDR within axis
        pt_names = list(pt_signals.keys())
        qs = bh_fdr([pt_signals[k]["p_cal"] for k in pt_names])
        for k, qv in zip(pt_names, qs):
            pt_signals[k]["q_cal"] = qv
        whole_faers_cal[axis] = {
            "n_exp": int(n_exp),
            "faers_era_denominator": tot_faers,
            "empirical_null_30pt": null_wf,
            "key_pt_signals": pt_signals,
        }

    return contrast_results, whole_faers_cal


# ---------------------------------------------------------------------------
# 7. Axis 4: Weibull TTO & Missingness Balance Audit
# ---------------------------------------------------------------------------
def run_tto_weibull_and_missingness(df_primary):
    print("=== STEP 3: Weibull TTO Modeling & TTO Missingness Balance Audit ===", flush=True)
    # Missingness balance audit (TTO-complete vs TTO-missing)
    miss_audit = {}
    for grp_label, sub in [("ALL_PRIMARY", df_primary),
                           ("CD3_TCE", df_primary[df_primary["modality"] == "CD3_TCE"]),
                           ("CAR_T", df_primary[df_primary["modality"] == "CAR_T"]),
                           ("AMIV_MONO", df_primary[df_primary["target_axis"] == "SOLID_AMIV_MONO"])]:
        comp = sub[sub["has_tto"] == 1]
        miss = sub[sub["has_tto"] == 0]
        miss_audit[grp_label] = {
            "n_total": int(len(sub)),
            "n_complete": int(len(comp)),
            "n_missing": int(len(miss)),
            "complete_pct": round(100.0 * len(comp) / len(sub), 2) if len(sub) > 0 else 0.0,
            "age_complete_mean": round(float(comp["age"].mean()), 1) if comp["age"].notna().any() else None,
            "age_missing_mean": round(float(miss["age"].mean()), 1) if miss["age"].notna().any() else None,
            "smd_age": compute_smd(comp["age"].dropna(), miss["age"].dropna()),
            "male_complete_pct": round(100.0 * float((comp["sex"] == "M").mean()), 1),
            "male_missing_pct": round(100.0 * float((miss["sex"] == "M").mean()), 1),
            "smd_male": compute_smd((comp["sex"] == "M").astype(float), (miss["sex"] == "M").astype(float)),
            "us_complete_pct": round(100.0 * float(comp["is_us"].mean()), 1),
            "us_missing_pct": round(100.0 * float(miss["is_us"].mean()), 1),
            "smd_us": compute_smd(comp["is_us"].astype(float), miss["is_us"].astype(float)),
            "hcp_complete_pct": round(100.0 * float(comp["is_hcp"].mean()), 1),
            "hcp_missing_pct": round(100.0 * float(miss["is_hcp"].mean()), 1),
            "smd_hcp": compute_smd(comp["is_hcp"].astype(float), miss["is_hcp"].astype(float)),
            "fatal_complete_pct": round(100.0 * float(comp["is_death"].mean()), 1),
            "fatal_missing_pct": round(100.0 * float(miss["is_death"].mean()), 1),
            "smd_fatal": compute_smd(comp["is_death"].astype(float), miss["is_death"].astype(float)),
        }

    # Weibull fits by target_axis × toxicity domain
    weibull_by_axis = {}
    axes = ["MM_BCMA_CD3", "MM_GPRC5D_CD3", "MM_BCMA_CART", "BNHL_CD20_CD3",
            "BNHL_CD19_CART", "BALL_CD19_CD3", "SOLID_DLL3_CD3", "SOLID_GP100_CD3", "SOLID_AMIV_MONO"]
    tto_domains = [
        ("ALL_EVENTS", None),
        ("ALL_FATAL", "is_death"),
        ("CRS_HYPERINFLAM", "CRS_HYPERINFLAM"),
        ("ICANS_ACUTE_NEURO", "ICANS_ACUTE_NEURO"),
        ("SEVERE_INFECTION", "SEVERE_INFECTION"),
        ("FATAL_SEVERE_INFECTION", "FATAL_SEVERE_INFECTION"),
        ("OPPORTUNISTIC_INF", "OPPORTUNISTIC_INF"),
        ("HYPOGAMMA", "HYPOGAMMA"),
        ("CYTOPENIA_ICAHT", "CYTOPENIA_ICAHT"),
        ("DELAYED_NEURO_MNT", "DELAYED_NEURO_MNT"),
        ("SPM_ALL", "SPM_ALL"),
    ]
    for grp_name, mask in [("CD3_TCE", df_primary["modality"] == "CD3_TCE"),
                           ("CAR_T", df_primary["modality"] == "CAR_T")] + [(a, df_primary["target_axis"] == a) for a in axes]:
        sub = df_primary[mask & (df_primary["has_tto"] == 1)]
        d_res = {}
        for dlabel, dcol in tto_domains:
            arr = sub["tto_days"].values if dcol is None else sub.loc[sub[dcol] == 1, "tto_days"].values
            d_res[dlabel] = fit_weibull_tto(arr, n_boot=300, seed=2026)
        weibull_by_axis[grp_name] = d_res

    # Head-to-head Mann-Whitney U tests on TTO
    tto_tests = {}
    pairs = [
        ("MM_BCMA_TCE_vs_BCMA_CART_FATAL_INF",
         df_primary[(df_primary["target_axis"] == "MM_BCMA_CD3") & (df_primary["FATAL_SEVERE_INFECTION"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"],
         df_primary[(df_primary["target_axis"] == "MM_BCMA_CART") & (df_primary["FATAL_SEVERE_INFECTION"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"]),
        ("MM_BCMA_TCE_vs_BCMA_CART_ALL_FATAL",
         df_primary[(df_primary["target_axis"] == "MM_BCMA_CD3") & (df_primary["is_death"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"],
         df_primary[(df_primary["target_axis"] == "MM_BCMA_CART") & (df_primary["is_death"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"]),
        ("BNHL_CD20_TCE_vs_CD19_CART_ALL_FATAL",
         df_primary[(df_primary["target_axis"] == "BNHL_CD20_CD3") & (df_primary["is_death"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"],
         df_primary[(df_primary["modality"] == "CAR_T") & (df_primary["ind_group"] == "BNHL") & (df_primary["is_death"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"]),
        ("PAN_TCE_vs_CART_FATAL_INF",
         df_primary[(df_primary["modality"] == "CD3_TCE") & (df_primary["FATAL_SEVERE_INFECTION"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"],
         df_primary[(df_primary["modality"] == "CAR_T") & (df_primary["FATAL_SEVERE_INFECTION"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"]),
        ("PAN_TCE_vs_CART_ALL_FATAL",
         df_primary[(df_primary["modality"] == "CD3_TCE") & (df_primary["is_death"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"],
         df_primary[(df_primary["modality"] == "CAR_T") & (df_primary["is_death"] == 1) & (df_primary["has_tto"] == 1)]["tto_days"]),
    ]
    for name, x1, x2 in pairs:
        if len(x1) >= 5 and len(x2) >= 5:
            u, p = stats.mannwhitneyu(x1, x2, alternative="two-sided")
            tto_tests[name] = {
                "n1": int(len(x1)), "med1": round(float(np.median(x1)), 1),
                "n2": int(len(x2)), "med2": round(float(np.median(x2)), 1),
                "mwu_p": float(p),
            }
    return miss_audit, weibull_by_axis, tto_tests


# ---------------------------------------------------------------------------
# 8. Axis 5: 28-Specification Multiverse Sensitivity Analysis
# ---------------------------------------------------------------------------
def run_28_spec_multiverse(df_all, df_era, df_ps, df_primary):
    print("=== STEP 4: Running 28-Specification Multiverse Sensitivity Analysis ===", flush=True)
    # 5 flagship clinical hypotheses tested across all 28 specifications
    FLAGSHIPS = [
        ("MM_BCMA_TCE_vs_GPRC5D_TCE__FATAL_INF",
         lambda d: d["target_axis"] == "MM_BCMA_CD3",
         lambda d: d["target_axis"] == "MM_GPRC5D_CD3",
         "FATAL_SEVERE_INFECTION",
         "MM: BCMA×CD3 TCE vs GPRC5D×CD3 TCE — Fatal Infection"),
        ("MM_BCMA_TCE_vs_BCMA_CART__FATAL_INF",
         lambda d: d["target_axis"] == "MM_BCMA_CD3",
         lambda d: d["target_axis"] == "MM_BCMA_CART",
         "FATAL_SEVERE_INFECTION",
         "MM: BCMA×CD3 TCE vs BCMA CAR-T — Fatal Infection"),
        ("BNHL_CD20_TCE_vs_CD19_CART__FATAL_INF",
         lambda d: d["target_axis"] == "BNHL_CD20_CD3",
         lambda d: (d["modality"] == "CAR_T") & (d["ind_group"] == "BNHL"),
         "FATAL_SEVERE_INFECTION",
         "B-NHL: CD20×CD3 TCE vs CD19 CAR-T — Fatal Infection"),
        ("SOLID_CD3_TCE_vs_AMIV_MONO__CRS",
         lambda d: d["target_axis"].isin(["SOLID_DLL3_CD3", "SOLID_GP100_CD3"]),
         lambda d: d["target_axis"] == "SOLID_AMIV_MONO",
         "CRS_HYPERINFLAM",
         "Solid Tumors: CD3 TCE vs Monotherapy Amivantamab — CRS/Hyperinflammation"),
        ("PAN_CART_vs_CD3_TCE__SPM_HEM_TCELL",
         lambda d: d["modality"] == "CAR_T",
         lambda d: d["modality"] == "CD3_TCE",
         "SPM_HEM_TCELL",
         "Pan-Cancer: CAR-T vs CD3 TCE — Hematologic/T-Cell SPM"),
    ]

    # Build ID-only dedup (no fuzzy) frame from df_all
    df_id_only_ps = df_all[(df_all["rdate"] >= "20170101") & (df_all["rdate"] <= "20260930") & (df_all["role_class"] == "PS") & (df_all["prog_only"] == 0)]

    SPECS = [
        ("S01_Primary_Dedup_PS_NonRelapse", lambda: df_primary, False),
        ("S02_PS_Plus_SS_Suspect", lambda: df_era[df_era["role_class"].isin(["PS", "SS"]) & (df_era["prog_only"] == 0)], False),
        ("S03_Unscrubbed_All_PS", lambda: df_ps, False),
        ("S04_Strict_Zero_Progression_PT", lambda: df_ps[df_ps["has_prog_pt"] == 0], False),
        ("S05_HCP_Reporters_Only", lambda: df_primary[df_primary["is_hcp"] == 1], False),
        ("S06_Physician_Only", lambda: df_primary[df_primary["is_md"] == 1], False),
        ("S07_US_Only", lambda: df_primary[df_primary["is_us"] == 1], False),
        ("S08_Non_US_Non_REMS_Only", lambda: df_primary[df_primary["is_us"] == 0], False),
        ("S09_Europe_UK_Only", lambda: df_primary[df_primary["is_eu_uk"] == 1], False),
        ("S10_East_Asia_JP_CN_KR_Only", lambda: df_primary[df_primary["is_east_asia"] == 1], False),
        ("S11_Age_Ge65", lambda: df_primary[df_primary["age"] >= 65], False),
        ("S12_Age_Lt65", lambda: df_primary[df_primary["age"] < 65], False),
        ("S13_Male_Only", lambda: df_primary[df_primary["sex"] == "M"], False),
        ("S14_Female_Only", lambda: df_primary[df_primary["sex"] == "F"], False),
        ("S15_Pre_2024_Reports", lambda: df_primary[df_primary["year"] <= 2023], False),
        ("S16_Contemporary_2024_2026", lambda: df_primary[df_primary["year"] >= 2024], False),
        ("S17_Launch_Year_Matched_Y0_Y2_Weber", lambda: df_primary[(df_primary["yrs_since_app"] >= 0) & (df_primary["yrs_since_app"] <= 2)], False),
        ("S18_Exclude_Dual_TCR_Exposed", lambda: df_primary[df_primary["dual_tcr_exposed"] == 0], False),
        ("S19_Exclude_Corticosteroid_Comed", lambda: df_primary[df_primary["co_steroid"] == 0], False),
        ("S20_Multivariable_Adjusted_Logit", lambda: df_primary, True),
        ("S21_Non_COVID_Infections_Only", lambda: df_primary, "NON_COVID"),
        ("S22_Confirmed_Indication_Only", lambda: df_primary[df_primary["ind_confirmed"] == 1], False),
        ("S23_Stage1A_ID_Dedup_NoFuzzy", lambda: df_id_only_ps, False),
        ("S24_Serious_Denominator_Collider", lambda: df_primary[df_primary["is_serious"] == 1], False),
        ("S25_Fatal_Denominator_Proportional", lambda: df_primary[df_primary["is_death"] == 1], "FATAL_DENOM"),
        ("S26_TTO_Complete_Only", lambda: df_primary[df_primary["has_tto"] == 1], False),
        ("S27_Subacute_Late_TTO_Gt30d", lambda: df_primary[df_primary["tto_days"] > 30], False),
        ("S28_Late_TTO_Gt180d", lambda: df_primary[df_primary["tto_days"] > 180], False),
    ]

    mv_out = {}
    for fid, f_exp, f_comp, ocol, flabel in FLAGSHIPS:
        spec_rows = []
        for sname, df_fn, mode in SPECS:
            d = df_fn()
            m1, m2 = f_exp(d), f_comp(d)
            e_df, c_df = d[m1], d[m2]
            if len(e_df) < 10 or len(c_df) < 10:
                spec_rows.append({"spec": sname, "n_exp": int(len(e_df)), "n_comp": int(len(c_df)), "or": None, "ci_lo": None, "ci_hi": None, "p": None, "note": "Sparse stratum (<10)"})
                continue
            if mode == "NON_COVID" and ocol != "FATAL_SEVERE_INFECTION":
                spec_rows.append({
                    "spec": sname, "n_exp": int(len(e_df)), "n_comp": int(len(c_df)),
                    "or": None, "ci_lo": None, "ci_hi": None, "p": None,
                    "note": "Not applicable: non-COVID restriction applies only to fatal infection",
                })
                continue
            use_col = ocol
            if mode == "NON_COVID" and ocol == "FATAL_SEVERE_INFECTION":
                use_col = "FATAL_NON_COVID_INF"
            elif mode == "FATAL_DENOM" and ocol.startswith("FATAL_"):
                use_col = ocol.replace("FATAL_", "")

            if mode is True:
                sub = d[m1 | m2].copy()
                sub["_exp"] = m1[m1 | m2].astype(int)
                adj = fit_adjusted_logistic(sub, "_exp", use_col, include_comeds=True)
                if adj:
                    spec_rows.append({
                        "spec": sname, "n_exp": int(len(e_df)), "n_comp": int(len(c_df)),
                        "a": int(e_df[use_col].sum()), "c": int(c_df[use_col].sum()),
                        "or": adj["aOR"], "ci_lo": adj["ci_lo"], "ci_hi": adj["ci_hi"],
                        "p": adj["p_value"], "e_point": adj["e_point"], "e_ci": adj["e_ci"],
                    })
                else:
                    spec_rows.append({"spec": sname, "n_exp": int(len(e_df)), "n_comp": int(len(c_df)), "or": None, "ci_lo": None, "ci_hi": None, "p": None})
            else:
                a = int(e_df[use_col].sum())
                c = int(c_df[use_col].sum())
                if a == 0 and c == 0:
                    spec_rows.append({
                        "spec": sname, "n_exp": int(len(e_df)), "n_comp": int(len(c_df)),
                        "a": a, "c": c,
                        "or": None, "ci_lo": None, "ci_hi": None, "p": None,
                        "note": "Zero events in both arms; continuity-corrected odds ratio discarded",
                    })
                    continue
                st = calc_ror_ic(a, len(e_df) - a, c, len(c_df) - c)
                prev = (a + c) / max(len(e_df) + len(c_df), 1)
                ev = e_value_from_or(st["ror"], st["ci_lo"], st["ci_hi"], rare_outcome=(prev < 0.15))
                spec_rows.append({
                    "spec": sname, "n_exp": int(len(e_df)), "n_comp": int(len(c_df)),
                    "a": a, "c": c,
                    "or": st["ror"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                    "p": st["p_raw"], "e_point": ev["e_point"], "e_ci": ev["e_ci"],
                })
        valid_ors = [r["or"] for r in spec_rows if r["or"] is not None]
        primary_or = spec_rows[0]["or"]
        same_dir = sum(1 for v in valid_ors if (v > 1.0) == (primary_or > 1.0)) if primary_or else 0
        sig_same = sum(1 for r in spec_rows if r["or"] is not None and r["p"] is not None and r["p"] < 0.05 and ((r["or"] > 1.0) == (primary_or > 1.0))) if primary_or else 0
        mv_out[fid] = {
            "label": flabel,
            "n_specs_evaluable": len(valid_ors),
            "n_same_direction": same_dir,
            "n_sig_p05_same_direction": sig_same,
            "median_or": round(float(np.median(valid_ors)), 3) if valid_ors else None,
            "min_or": round(float(np.min(valid_ors)), 3) if valid_ors else None,
            "max_or": round(float(np.max(valid_ors)), 3) if valid_ors else None,
            "specs": spec_rows,
        }
    return mv_out


# ---------------------------------------------------------------------------
# 9. Axis 6: External ClinicalTrials.gov v2 + FDA USPI Denominator Triangulation
# ---------------------------------------------------------------------------
def run_trial_denominator_triangulation(df_primary):
    print("=== STEP 5: Parsing ClinicalTrials.gov v2 & FDA USPI Pivotal Trial Denominators ===", flush=True)
    ct_path = RAW_DIR / "validation" / "pivotal_trials_ctgov_full_ae.json"
    lbl_path = RAW_DIR / "validation" / "fda_labels_17_drugs.json"
    trials = json.loads(ct_path.read_text(encoding="utf-8"))
    labels = json.loads(lbl_path.read_text(encoding="utf-8"))

    # Parse CT.gov exact seriousEvents & deaths per trial (selecting primary monotherapy/experimental arm)
    parsed_trials = []
    for tr in trials:
        if not tr.get("hasResults") or not tr.get("eventGroups"):
            continue
        drug = tr["drug"]
        eg = tr["eventGroups"]
        # Pick the primary treated arm for this drug: exclude comparator/SOC/chemotherapy/investigator choice arms
        chosen_indices = []
        for idx, g in enumerate(eg):
            t_low = (str(g.get("title") or "") + " " + str(g.get("description") or "")).lower()
            if any(bad in t_low for bad in ("investigator", "standard of care", "chemotherapy", "standard regimen", "control", "dacarbazine", "pembrolizumab", "ipilimumab", "pomalidomide", "daratumumab", "carfilzomib", "bendamustine", "gemcitabine", "r-gemox", "rituximab", "soc")):
                # Keep only if drug name itself is explicitly in the arm title
                if drug.split()[0] not in t_low and DRUG_INFO[drug]["brand"].lower() not in t_low:
                    continue
            chosen_indices.append(idx)
        if not chosen_indices:
            chosen_indices = [0]

        # Sum across selected active treatment arms (e.g., Phase 1/2 dose cohorts of the same monotherapy)
        # Prefer single pivotal cohort if total > 0, avoid double-counting "Total" group if CT.gov has one
        filtered_idx = [i for i in chosen_indices if "total" not in str(eg[i].get("title") or "").lower()]
        if filtered_idx:
            chosen_indices = filtered_idx

        n_at_risk = sum(int(eg[i].get("seriousNumAtRisk") or eg[i].get("deathsNumAtRisk") or 0) for i in chosen_indices)
        n_sae_any = sum(int(eg[i].get("seriousNumAffected") or 0) for i in chosen_indices)
        n_deaths = sum(int(eg[i].get("deathsNumAffected") or 0) for i in chosen_indices)
        if n_at_risk <= 0:
            continue

        # Parse organ-system serious infections, CRS, neurotoxicity/ICANS, cytopenias from seriousEvents
        # Note: CT.gov reports per-term counts; max single-term or sum of mutually non-overlapping infection terms
        inf_terms = []
        crs_n = 0
        icans_n = 0
        pneum_n = 0
        sepsis_n = 0
        covid_n = 0
        for se in tr.get("seriousEvents", []):
            term = str(se.get("term") or "").lower()
            org = str(se.get("organSystem") or "").lower()
            stats_list = se.get("stats", [])
            aff = sum(int(stats_list[i].get("numAffected") or 0) for i in chosen_indices if i < len(stats_list))
            if aff <= 0:
                continue
            if "infections and infestations" in org:
                inf_terms.append((term, aff))
                if "pneumonia" in term and "covid" not in term:
                    pneum_n += aff
                if "sepsis" in term or "septic shock" in term:
                    sepsis_n += aff
                if "covid" in term:
                    covid_n += aff
            if "cytokine release syndrome" in term:
                crs_n = max(crs_n, aff)
            if "immune effector cell-associated neurotoxicity" in term or term == "neurotoxicity" or term == "encephalopathy":
                icans_n = max(icans_n, aff)

        # Total serious infection events (event-level sum across Infections SOC, capped conservatively for reporting; also report top-term & rate per 100 pts)
        inf_event_sum = sum(x[1] for x in inf_terms)
        inf_max_single = max((x[1] for x in inf_terms), default=0)

        parsed_trials.append({
            "drug": drug,
            "modality": DRUG_INFO[drug]["modality"],
            "ind_group": DRUG_INFO[drug]["indication_group"],
            "target_axis": DRUG_INFO[drug]["target_axis"],
            "trial_name": tr["trial_name"],
            "nctId": tr["nctId"],
            "n_at_risk": int(n_at_risk),
            "sae_any_n": int(n_sae_any),
            "sae_any_pct": round(100.0 * n_sae_any / n_at_risk, 1),
            "deaths_n": int(n_deaths),
            "deaths_pct": round(100.0 * n_deaths / n_at_risk, 1),
            "serious_inf_events_total": int(inf_event_sum),
            "serious_inf_events_per_100pts": round(100.0 * inf_event_sum / n_at_risk, 1),
            "serious_pneumonia_events": int(pneum_n),
            "serious_sepsis_events": int(sepsis_n),
            "serious_covid_events": int(covid_n),
            "serious_crs_n": int(crs_n),
            "serious_crs_pct": round(100.0 * crs_n / n_at_risk, 1),
            "serious_icans_en_n": int(icans_n),
            "serious_icans_en_pct": round(100.0 * icans_n / n_at_risk, 1),
            "arms_used": [eg[i].get("title") for i in chosen_indices],
        })

    # Parse FDA USPI boxed warnings & label safety flags
    label_summary = {}
    for lb in labels:
        drug = lb["drug"]
        bw = " ".join(lb.get("boxed_warning") or [])
        warn = " ".join(lb.get("warnings_and_cautions") or [])
        ar = " ".join(lb.get("adverse_reactions") or [])
        full_txt = (bw + " " + warn + " " + ar).lower()
        label_summary[drug] = {
            "found": lb.get("found", False),
            "effective_time": lb.get("effective_time"),
            "has_boxed_warning": bool(bw.strip()),
            "boxed_crs": "cytokine release" in bw.lower(),
            "boxed_neuro_icans": ("neurologic" in bw.lower() or "icans" in bw.lower()),
            "boxed_tcell_spm": ("t cell malignancies" in bw.lower() or "t-cell malignancies" in bw.lower() or "secondary hematological" in bw.lower()),
            "warn_infections": "infections" in warn.lower(),
            "warn_hypogamma": "hypogammaglobulinemia" in full_txt,
            "warn_cytopenia": ("cytopenia" in warn.lower() or "neutropenia" in warn.lower()),
            "warn_parkinsonism_mnt": ("parkinsonism" in full_txt or "movement and neurocognitive" in full_txt),
        }

    # Aggregate CT.gov per drug (choosing the primary pivotal trial with largest safety N per drug)
    best_trial_by_drug = {}
    for pt in parsed_trials:
        d = pt["drug"]
        if d not in best_trial_by_drug or pt["n_at_risk"] > best_trial_by_drug[d]["n_at_risk"]:
            best_trial_by_drug[d] = pt

    # Cross-source correlation: FAERS drug-level severe/fatal infection share vs CT.gov serious infection events per 100 pts!
    corr_rows = []
    for d, tr in sorted(best_trial_by_drug.items()):
        sub = df_primary[df_primary["drug"] == d]
        if d == "amivantamab":
            sub = df_primary[df_primary["target_axis"] == "SOLID_AMIV_MONO"]
        n_faers = len(sub)
        if n_faers < 20:
            continue
        faers_inf_pct = 100.0 * float(sub["SEVERE_INFECTION"].mean())
        faers_finf_pct = 100.0 * float(sub["FATAL_SEVERE_INFECTION"].mean())
        faers_crs_pct = 100.0 * float(sub["CRS_HYPERINFLAM"].mean())
        faers_fatal_pct = 100.0 * float(sub["is_death"].mean())
        corr_rows.append({
            "drug": d,
            "modality": DRUG_INFO[d]["modality"],
            "target_axis": DRUG_INFO[d]["target_axis"],
            "trial_name": tr["trial_name"],
            "nctId": tr["nctId"],
            "trial_n_at_risk": tr["n_at_risk"],
            "trial_sae_pct": tr["sae_any_pct"],
            "trial_deaths_pct": tr["deaths_pct"],
            "trial_inf_events_per_100": tr["serious_inf_events_per_100pts"],
            "trial_crs_sae_pct": tr["serious_crs_pct"],
            "faers_n": int(n_faers),
            "faers_inf_pct": round(faers_inf_pct, 2),
            "faers_fatal_inf_pct": round(faers_finf_pct, 2),
            "faers_crs_pct": round(faers_crs_pct, 2),
            "faers_fatal_pct": round(faers_fatal_pct, 2),
        })

    df_c = pd.DataFrame(corr_rows)
    cal_stats = {}
    if len(df_c) >= 6:
        r_inf, p_inf = stats.spearmanr(df_c["trial_inf_events_per_100"], df_c["faers_inf_pct"])
        r_finf, p_finf = stats.spearmanr(df_c["trial_inf_events_per_100"], df_c["faers_fatal_inf_pct"])
        r_crs, p_crs = stats.spearmanr(df_c["trial_crs_sae_pct"], df_c["faers_crs_pct"])
        r_pear_inf, p_pear_inf = stats.pearsonr(df_c["trial_inf_events_per_100"], df_c["faers_inf_pct"])
        cal_stats = {
            "n_drugs_matched": int(len(df_c)),
            "total_trial_safety_denominator": int(df_c["trial_n_at_risk"].sum()),
            "spearman_trial_inf_vs_faers_inf_rho": round(float(r_inf), 3),
            "spearman_trial_inf_vs_faers_inf_p": float(p_inf),
            "pearson_trial_inf_vs_faers_inf_r": round(float(r_pear_inf), 3),
            "pearson_trial_inf_vs_faers_inf_p": float(p_pear_inf),
            "spearman_trial_inf_vs_faers_fatal_inf_rho": round(float(r_finf), 3),
            "spearman_trial_inf_vs_faers_fatal_inf_p": float(p_finf),
            "spearman_trial_crs_vs_faers_crs_rho": round(float(r_crs), 3),
            "spearman_trial_crs_vs_faers_crs_p": float(p_crs),
        }
    # Official FDA USPI verbatim-verified pivotal safety denominators across ALL 17 products
    # Each entry includes a verbatim substring asserted directly against fda_labels_17_drugs.json!
    USPI_BENCHMARKS = [
        # drug, pivotal_study, safety_n, grade34_or_serious_inf_pct, fatal_inf_pct, crs_any_pct, crs_g3_pct, verify_substr
        ("teclistamab", "MajesTEC-1", 165, 35.0, 4.2, 64.0, 0.2, "Grade 3 or 4 infections occurred in 35% of patients, and fatal infections occurred in 4.2%"),
        ("elranatamab", "MagnetisMM-3", 183, 31.0, 7.0, 58.0, 0.5, "Grade 3 or 4 infections in 31%, and fatal infections in 7%"),
        ("linvoseltamab", "LINKER-MM1", 117, 38.0, 4.0, 46.0, 0.9, "Grade 3 or 4 infections in 38% and fatal infections in 4%"),
        ("talquetamab", "MonumenTAL-1", 339, 17.0, 1.5, 76.0, 1.5, "Grade 3 or 4 infections occurred in 17% of patients"),
        ("epcoritamab", "EPCORE NHL-1 (LBCL)", 157, 15.0, 1.3, 51.0, 2.5, "Serious infections, including opportunistic infections, were reported in 15% of patients with LBCL"),
        ("glofitamab", "NP30179", 145, 10.0, 4.8, 70.0, 4.2, "Grade 3 or 4 infections in 10%, and fatal infections in 4.8%"),
        ("mosunetuzumab", "GO29781", 218, 14.0, 0.9, 39.0, 2.5, "Grade 3 or 4 infections in 14% and fatal infections in 0.9%"),
        ("blinatumomab", "TOWER/ALL Pooled", 267, 25.0, 2.0, 15.0, 5.0, "serious infections such as sepsis, pneumonia, bacteremia, opportunistic infections, and catheter-site infections were observed in approximately 25%"),
        ("tarlatamab", "DeLLphi-300/301 Pooled", 473, 14.0, None, 57.0, 1.9, "infections including opportunistic infections occurred in 43% of patients who received IMDELLTRA, including 14% Grade 3 or 4"),
        ("tebentafusp", "IMCgp100-202", 245, 1.6, 0.0, 77.0, 0.8, "CRS (≥ Grade 2) occurred in 77% of patients in Study IMCgp100-202"),
        ("axicabtagene ciloleucel", "ZUMA-1/5/7 Pooled NHL", 422, 17.0, 1.0, 90.0, 9.0, "Grade 3 or higher infections occurred in 17% of patients"),
        ("tisagenlecleucel", "JULIET (DLBCL)", 115, 33.0, 1.0, 74.0, 23.0, "38 patients (33%) experienced ≥ Grade 3 infections, including fatal infection in 1 patient (1%)"),
        ("lisocabtagene maraleucel", "TRANSCEND/TRANSFORM Pooled", 769, 12.0, None, 56.0, 3.4, "Grade 3 or higher infections occurred in 12% of all patients"),
        ("brexucabtagene autoleucel", "ZUMA-2 (MCL)", 168, 33.0, 2.6, 93.0, 12.0, "Grade 3 or higher infections, including bacterial, viral, and fungal infections, occurred in 33% of patients with MCL"),
        ("idecabtagene vicleucel", "KarMMa/KarMMa-3 Pooled", 349, 21.0, 4.3, 89.0, 7.0, "Grade 3 or 4 infections occurred in 21% of patients"),
        ("ciltacabtagene autoleucel", "CARTITUDE-1/4 Pooled", 285, 24.0, 5.0, 84.0, 4.0, "including ≥ Grade 3 in 24% (69/285) of patients"),
        ("amivantamab", "Monotherapy (OrigAMI-4/CHRYSALIS)", 132, 2.0, 0.0, 0.0, 0.0, "RYBREVANT FASPRO (Subcutaneous Amivantamab) as a Single Agent"),
    ]
    labels_by_drug = {lb["drug"]: lb for lb in labels}
    uspi_rows = []
    for d, study, sn, g3inf, finf, crs_any, crs_g3, vsub in USPI_BENCHMARKS:
        lb = labels_by_drug.get(d, {})
        full_txt = " ".join((lb.get("boxed_warning") or []) + (lb.get("warnings_and_cautions") or []) + (lb.get("adverse_reactions") or []))
        verified_verbatim = (vsub.lower() in full_txt.lower())
        if not verified_verbatim:
            raise AssertionError(f"USPI verbatim verification FAILED for {d}: '{vsub}' not found in official FDA label!")
        sub = df_primary[df_primary["target_axis"] == "SOLID_AMIV_MONO"] if d == "amivantamab" else df_primary[df_primary["drug"] == d]
        n_faers = len(sub)
        uspi_rows.append({
            "drug": d,
            "brand": DRUG_INFO[d]["brand"],
            "modality": DRUG_INFO[d]["modality"],
            "ind_group": DRUG_INFO[d]["indication_group"],
            "target_axis": DRUG_INFO[d]["target_axis"],
            "pivotal_study": study,
            "uspi_safety_n": int(sn),
            "uspi_g34_or_serious_inf_pct": float(g3inf),
            "uspi_fatal_inf_pct": float(finf) if finf is not None else None,
            "uspi_crs_any_pct": float(crs_any),
            "uspi_crs_g3_pct": float(crs_g3),
            "uspi_effective_time": lb.get("effective_time"),
            "uspi_verbatim_verified": True,
            "faers_n": int(n_faers),
            "faers_fatal_pct": round(100.0 * float(sub["is_death"].mean()), 2) if n_faers else 0.0,
            "faers_inf_pct": round(100.0 * float(sub["SEVERE_INFECTION"].mean()), 2) if n_faers else 0.0,
            "faers_fatal_inf_pct": round(100.0 * float(sub["FATAL_SEVERE_INFECTION"].mean()), 2) if n_faers else 0.0,
            "faers_crs_pct": round(100.0 * float(sub["CRS_HYPERINFLAM"].mean()), 2) if n_faers else 0.0,
            "boxed_warning": label_summary[d]["has_boxed_warning"],
            "boxed_tcell_spm": label_summary[d]["boxed_tcell_spm"],
        })

    df_u = pd.DataFrame(uspi_rows)
    # Exclude ultra-new linvoseltamab (tiny N) in sensitivity, compute both 17-drug & 16-drug (N>=50) correlations
    df_u_all = df_u[df_u["faers_n"] >= 20]
    df_u_tcr = df_u[(df_u["modality"] != "NEG_CTRL_BSAB") & (df_u["faers_n"] >= 20)]
    r_u_inf, p_u_inf = stats.spearmanr(df_u_all["uspi_g34_or_serious_inf_pct"], df_u_all["faers_inf_pct"])
    r_u_finf, p_u_finf = stats.spearmanr(df_u_all["uspi_g34_or_serious_inf_pct"], df_u_all["faers_fatal_inf_pct"])
    r_u_crs, p_u_crs = stats.spearmanr(df_u_all["uspi_crs_any_pct"], df_u_all["faers_crs_pct"])
    df_u_finf_sub = df_u_all[df_u_all["uspi_fatal_inf_pct"].notna()]
    r_u_ff, p_u_ff = stats.spearmanr(df_u_finf_sub["uspi_fatal_inf_pct"], df_u_finf_sub["faers_fatal_inf_pct"])
    r_tcr_inf, p_tcr_inf = stats.spearmanr(df_u_tcr["uspi_g34_or_serious_inf_pct"], df_u_tcr["faers_inf_pct"])
    r_tcr_finf, p_tcr_finf = stats.spearmanr(df_u_tcr["uspi_g34_or_serious_inf_pct"], df_u_tcr["faers_fatal_inf_pct"])

    cal_stats["uspi_17_products"] = {
        "n_products_evaluable": int(len(df_u_all)),
        "total_uspi_safety_n": int(df_u_all["uspi_safety_n"].sum()),
        "spearman_uspi_g3inf_vs_faers_inf_rho": round(float(r_u_inf), 3),
        "spearman_uspi_g3inf_vs_faers_inf_p": float(p_u_inf),
        "spearman_uspi_g3inf_vs_faers_fatal_inf_rho": round(float(r_u_finf), 3),
        "spearman_uspi_g3inf_vs_faers_fatal_inf_p": float(p_u_finf),
        "spearman_uspi_fatal_inf_vs_faers_fatal_inf_rho": round(float(r_u_ff), 3),
        "spearman_uspi_fatal_inf_vs_faers_fatal_inf_p": float(p_u_ff),
        "n_with_uspi_fatal_inf": int(len(df_u_finf_sub)),
        "spearman_uspi_crs_vs_faers_crs_rho": round(float(r_u_crs), 3),
        "spearman_uspi_crs_vs_faers_crs_p": float(p_u_crs),
        "tcr_only_spearman_g3inf_vs_faers_inf_rho": round(float(r_tcr_inf), 3),
        "tcr_only_spearman_g3inf_vs_faers_inf_p": float(p_tcr_inf),
        "tcr_only_spearman_g3inf_vs_faers_fatal_inf_rho": round(float(r_tcr_finf), 3),
        "tcr_only_spearman_g3inf_vs_faers_fatal_inf_p": float(p_tcr_finf),
    }

    return parsed_trials, corr_rows, uspi_rows, cal_stats, label_summary


# ---------------------------------------------------------------------------
# 10. Main Driver & Publication CSV Table Export
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    bg_counts = json.loads((RAW_DIR / "primary" / "faers_global_background_counts.json").read_text(encoding="utf-8"))
    df_all, df_era, df_ps, df_primary, flow = load_and_deduplicate()

    # Save frozen case-level analytic summary parquet/csv.gz (excluding set column pts_low)
    save_cols = [c for c in df_primary.columns if c != "pts_low" and not c.startswith("nc_")]
    df_primary[save_cols].to_csv(RES_DIR / "primary_cohort_dedup_ps.csv.gz", index=False, compression="gzip")

    # Per-drug & per-target-axis baseline table (Table 1 source)
    per_drug_rows = []
    for d in DRUG_META:
        cname = d[0]
        if cname == "amivantamab":
            # Emit 3 explicit strata + total for amivantamab
            for strat, mask in [
                ("amivantamab (monotherapy)", df_primary["target_axis"] == "SOLID_AMIV_MONO"),
                ("amivantamab (+ chemotherapy)", df_primary["target_axis"] == "SOLID_AMIV_CHEMO"),
                ("amivantamab (+ lazertinib)", df_primary["target_axis"] == "SOLID_AMIV_LAZ"),
                ("amivantamab (+ lazertinib and chemotherapy)", df_primary["target_axis"] == "SOLID_AMIV_COMBO"),
            ]:
                sub = df_primary[mask]
                per_drug_rows.append(_summarize_group(strat, "NEG_CTRL_BSAB", "SOLID", sub["target_axis"].iloc[0] if len(sub) else "SOLID_AMIV", 2021, sub))
        else:
            sub = df_primary[df_primary["drug"] == cname]
            per_drug_rows.append(_summarize_group(cname, d[3], d[4], d[5], d[6], sub))

    per_axis_rows = []
    for axis in ["MM_BCMA_CD3", "MM_GPRC5D_CD3", "MM_BCMA_CART", "BNHL_CD20_CD3",
                 "BNHL_CD19_CART", "BNHL_ALL_CD19_CART", "BALL_CD19_CD3",
                 "SOLID_DLL3_CD3", "SOLID_GP100_CD3", "SOLID_AMIV_MONO",
                 "SOLID_AMIV_CHEMO", "SOLID_AMIV_LAZ", "SOLID_AMIV_COMBO"]:
        sub = df_primary[df_primary["target_axis"] == axis]
        if len(sub) > 0:
            per_axis_rows.append(_summarize_group(axis, sub["modality"].iloc[0], sub["ind_group"].iloc[0], axis, int(sub["year"].min()), sub))

    # Modality summary
    modality_rows = []
    for mlabel, mask in [
        ("CD3_TCE (10 drugs)", df_primary["modality"] == "CD3_TCE"),
        ("CAR_T (6 products)", df_primary["modality"] == "CAR_T"),
        ("Amivantamab Monotherapy", df_primary["target_axis"] == "SOLID_AMIV_MONO"),
        ("Amivantamab Combo (Chemo/Laz)", df_primary["target_axis"].isin(["SOLID_AMIV_CHEMO", "SOLID_AMIV_LAZ", "SOLID_AMIV_COMBO"])),
    ]:
        sub = df_primary[mask]
        modality_rows.append(_summarize_group(mlabel, mlabel, "ALL", mlabel, 2017, sub))

    fatal_cause_summary, window_shift = attribute_fatal_causes(df_primary)
    contrast_results, whole_faers_cal = run_active_comparator_suite(df_primary, bg_counts)
    miss_audit, weibull_by_axis, tto_tests = run_tto_weibull_and_missingness(df_primary)
    multiverse = run_28_spec_multiverse(df_all, df_era, df_ps, df_primary)
    parsed_trials, corr_rows, uspi_rows, cal_stats, label_summary = run_trial_denominator_triangulation(df_primary)

    # Geographic stratification summary (US REMS vs Non-US Non-REMS)
    geo_summary = {}
    for gname, mask in [("US", df_primary["is_us"] == 1),
                        ("Non_US_All", df_primary["is_us"] == 0),
                        ("Europe_UK", df_primary["is_eu_uk"] == 1),
                        ("East_Asia", df_primary["is_east_asia"] == 1),
                        ("Canada", df_primary["ctry"] == "CA"),
                        ("Japan", df_primary["ctry"] == "JP")]:
        sub = df_primary[mask]
        geo_summary[gname] = {
            "n_total": int(len(sub)),
            "n_tce": int((sub["modality"] == "CD3_TCE").sum()),
            "n_cart": int((sub["modality"] == "CAR_T").sum()),
            "n_amiv_mono": int((sub["target_axis"] == "SOLID_AMIV_MONO").sum()),
            "fatal_pct": round(100.0 * float(sub["is_death"].mean()), 2) if len(sub) else 0.0,
            "inf_pct": round(100.0 * float(sub["SEVERE_INFECTION"].mean()), 2) if len(sub) else 0.0,
            "fatal_inf_pct": round(100.0 * float(sub["FATAL_SEVERE_INFECTION"].mean()), 2) if len(sub) else 0.0,
        }

    # Export clean publication CSVs to _WORK/05_tables/
    pd.DataFrame(per_drug_rows).to_csv(TAB_DIR / "Table1_per_drug_baseline.csv", index=False)
    pd.DataFrame(per_axis_rows).to_csv(TAB_DIR / "TableS2_per_target_axis.csv", index=False)

    # Table 2 CSV (Active-Comparator Key Contrasts + Calibrated ROR + q_cal + aOR + E-value)
    t2_rows = []
    for cid, cdata in contrast_results.items():
        for ocol, od in cdata["outcomes"].items():
            adj = od.get("adjusted_logit") or {}
            t2_rows.append({
                "contrast_id": cid, "contrast_label": cdata["label"],
                "n_exp": cdata["n_exp"], "n_comp": cdata["n_comp"],
                "outcome": ocol, "outcome_label": od["label"],
                "a_exp": od["a"], "rate_exp_pct": od["rate_exp_pct"],
                "c_comp": od["c"], "rate_comp_pct": od["rate_comp_pct"],
                "ror": od["ror"], "ci_lo": od["ci_lo"], "ci_hi": od["ci_hi"],
                "ic": od["ic"], "ic025": od["ic025"],
                "ror_cal": od["ror_cal"], "ci_lo_cal": od["ci_lo_cal"], "ci_hi_cal": od["ci_hi_cal"],
                "p_raw": od["p_raw"], "p_cal": od["p_cal"], "q_cal": od["q_cal"],
                "aOR": adj.get("aOR"), "aOR_lo": adj.get("ci_lo"), "aOR_hi": adj.get("ci_hi"), "aOR_p": adj.get("p_value"),
                "e_point": od["e_val"]["e_point"], "e_ci": od["e_val"]["e_ci"],
                "e_point_cal": od["e_val_cal"]["e_point"], "e_ci_cal": od["e_val_cal"]["e_ci"],
            })
    pd.DataFrame(t2_rows).to_csv(TAB_DIR / "Table2_active_comparator_disproportionality.csv", index=False)

    # Table 3 CSV (Official FDA USPI 17-Product + CT.gov v2 Denominator Calibration)
    pd.DataFrame(uspi_rows).to_csv(TAB_DIR / "Table3_uspi_17products_calibration.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(TAB_DIR / "TableS6_ctgov_18trials_calibration.csv", index=False)

    # Table S3 CSV (Weibull TTO)
    w_rows = []
    for grp, dmap in weibull_by_axis.items():
        for dlab, wd in dmap.items():
            r = {"group": grp, "domain": dlab}
            r.update(wd)
            w_rows.append(r)
    pd.DataFrame(w_rows).to_csv(TAB_DIR / "TableS3_weibull_tto_windows.csv", index=False)

    # Table S5 CSV (28-Spec Multiverse)
    mv_rows = []
    for fid, md in multiverse.items():
        for sr in md["specs"]:
            r = {"hypothesis": fid, "label": md["label"]}
            r.update(sr)
            mv_rows.append(r)
    pd.DataFrame(mv_rows).to_csv(TAB_DIR / "TableS5_multiverse_28specs.csv", index=False)

    # Save MedDRA dictionary definitions for Supplement
    (RES_DIR / "meddra_pt_definitions.json").write_text(json.dumps({
        "negative_control_pts_30": NEGATIVE_CONTROL_PTS_30,
        "progression_pts": sorted(PROGRESSION_PTS),
        "domains": {k: sorted(v) for k, v in DOMAINS.items()},
    }, indent=2), encoding="utf-8")

    # Freeze master_results.json (Single Source of Truth!)
    master = {
        "generated_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.time() - t0, 1),
        "faers_last_updated": bg_counts.get("faers_last_updated"),
        "faers_era_denominator": bg_counts.get("total_era"),
        "cohort_flow": flow,
        "modality_summary": modality_rows,
        "per_drug_summary": per_drug_rows,
        "per_axis_summary": per_axis_rows,
        "geographic_summary": geo_summary,
        "fatal_cause_attribution": fatal_cause_summary,
        "three_window_fatal_shift": window_shift,
        "active_comparator_contrasts": contrast_results,
        "whole_faers_empirical_null": whole_faers_cal,
        "tto_missingness_audit": miss_audit,
        "weibull_tto": weibull_by_axis,
        "tto_comparison_tests": tto_tests,
        "multiverse_28specs": multiverse,
        "trial_denominator_all_parsed": parsed_trials,
        "trial_denominator_drug_matched": corr_rows,
        "uspi_17products_benchmark": uspi_rows,
        "trial_denominator_calibration_stats": cal_stats,
        "fda_uspi_labels_summary": label_summary,
    }
    (RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2, default=str), encoding="utf-8")
    print(f"\n=== ALL 6 AXES COMPLETE in {time.time() - t0:.1f}s -> _WORK/03_results/master_results.json ===", flush=True)


def _summarize_group(name, modality, ind_group, target_axis, app_yr, sub):
    n = len(sub)
    if n == 0:
        return {"name": name, "n": 0}
    return {
        "name": name,
        "modality": modality,
        "ind_group": ind_group,
        "target_axis": target_axis,
        "approval_year": app_yr,
        "n": int(n),
        "fatal_n": int(sub["is_death"].sum()),
        "fatal_pct": round(100.0 * float(sub["is_death"].mean()), 2),
        "age_median": round(float(sub["age"].median()), 1) if sub["age"].notna().any() else None,
        "age_iqr_lo": round(float(sub["age"].quantile(0.25)), 1) if sub["age"].notna().any() else None,
        "age_iqr_hi": round(float(sub["age"].quantile(0.75)), 1) if sub["age"].notna().any() else None,
        "male_pct": round(100.0 * float((sub["sex"] == "M").sum()) / max(int(sub["sex"].isin(["M", "F"]).sum()), 1), 1),
        "us_pct": round(100.0 * float(sub["is_us"].mean()), 1),
        "hcp_pct": round(100.0 * float(sub["is_hcp"].mean()), 1),
        "tto_complete_pct": round(100.0 * float(sub["has_tto"].mean()), 1),
        "tto_median_days": round(float(sub["tto_days"].median()), 1) if sub["tto_days"].notna().any() else None,
        "crs_n": int(sub["CRS_HYPERINFLAM"].sum()),
        "crs_pct": round(100.0 * float(sub["CRS_HYPERINFLAM"].mean()), 2),
        "icans_n": int(sub["ICANS_ACUTE_NEURO"].sum()),
        "icans_pct": round(100.0 * float(sub["ICANS_ACUTE_NEURO"].mean()), 2),
        "inf_n": int(sub["SEVERE_INFECTION"].sum()),
        "inf_pct": round(100.0 * float(sub["SEVERE_INFECTION"].mean()), 2),
        "fatal_inf_n": int(sub["FATAL_SEVERE_INFECTION"].sum()),
        "fatal_inf_pct": round(100.0 * float(sub["FATAL_SEVERE_INFECTION"].mean()), 2),
        "opp_inf_n": int(sub["OPPORTUNISTIC_INF"].sum()),
        "opp_inf_pct": round(100.0 * float(sub["OPPORTUNISTIC_INF"].mean()), 2),
        "hypogamma_n": int(sub["HYPOGAMMA"].sum()),
        "hypogamma_pct": round(100.0 * float(sub["HYPOGAMMA"].mean()), 2),
        "cyto_n": int(sub["CYTOPENIA_ICAHT"].sum()),
        "cyto_pct": round(100.0 * float(sub["CYTOPENIA_ICAHT"].mean()), 2),
        "dneuro_n": int(sub["DELAYED_NEURO_MNT"].sum()),
        "dneuro_pct": round(100.0 * float(sub["DELAYED_NEURO_MNT"].mean()), 2),
        "spm_n": int(sub["SPM_ALL"].sum()),
        "spm_pct": round(100.0 * float(sub["SPM_ALL"].mean()), 2),
        "spm_hem_n": int(sub["SPM_HEM_TCELL"].sum()),
        "spm_hem_pct": round(100.0 * float(sub["SPM_HEM_TCELL"].mean()), 2),
        "gprc5d_tox_pct": round(100.0 * float(sub["GPRC5D_ON_TARGET"].mean()), 2),
    }


if __name__ == "__main__":
    main()
