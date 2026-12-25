#!/usr/bin/env python3
"""
Stage 1 — Complete Real Public Data Download for T-Cell Redirecting Therapy Pharmacovigilance Study (v2: gzip + limit=500 + search_after)
100% Real Instant-Open Public APIs (ZERO WAF/CAPTCHA bypass, ZERO fabricated data):
  1. Global FAERS background counts (2017-01-01 to 2026-09-30) for 30 pre-specified negative-control PTs & key PTs
  2. ClinicalTrials.gov API v2 full AE/mortality/participant-flow JSONs across 32 pivotal trials of all 16 T-cell therapies + amivantamab
  3. openFDA official Drug Labeling (USPI) for all 17 products
  4. 100% Complete case-level openFDA FAERS ICSRs for all 10 CD3 TCEs + 6 CAR-Ts + amivantamab (~60,959 records) via Link/search_after
"""
import concurrent.futures
import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
BY_DRUG_DIR = PRI_DIR / "icsr_by_drug"
VAL_DIR = RAW_DIR / "validation"
for d in (PRI_DIR, BY_DRUG_DIR, VAL_DIR):
    d.mkdir(parents=True, exist_ok=True)

HDR = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AcademicPVPipeline/2.0",
    "Accept-Encoding": "gzip",
}
SAFE = ':+[]"()'

DRUG_SPECS = [
    # (canonical_name, slug, brand_terms, modality, indication_group, target_axis, approval_year)
    ("teclistamab", "teclistamab", ["TECLISTAMAB", "TECVAYLI"], "CD3_TCE", "MM", "MM_BCMA_CD3", 2022),
    ("elranatamab", "elranatamab", ["ELRANATAMAB", "ELREXFIO"], "CD3_TCE", "MM", "MM_BCMA_CD3", 2023),
    ("linvoseltamab", "linvoseltamab", ["LINVOSELTAMAB", "LYNOZYFIC"], "CD3_TCE", "MM", "MM_BCMA_CD3", 2025),
    ("talquetamab", "talquetamab", ["TALQUETAMAB", "TALVEY"], "CD3_TCE", "MM", "MM_GPRC5D_CD3", 2023),
    ("epcoritamab", "epcoritamab", ["EPCORITAMAB", "EPKINLY"], "CD3_TCE", "BNHL", "BNHL_CD20_CD3", 2023),
    ("glofitamab", "glofitamab", ["GLOFITAMAB", "COLUMVI"], "CD3_TCE", "BNHL", "BNHL_CD20_CD3", 2023),
    ("mosunetuzumab", "mosunetuzumab", ["MOSUNETUZUMAB", "LUNSUMIO"], "CD3_TCE", "BNHL", "BNHL_CD20_CD3", 2022),
    ("blinatumomab", "blinatumomab", ["BLINATUMOMAB", "BLINCYTO"], "CD3_TCE", "BALL", "BALL_CD19_CD3", 2014),
    ("tarlatamab", "tarlatamab", ["TARLATAMAB", "IMDELLTRA"], "CD3_TCE", "SOLID", "SOLID_DLL3_CD3", 2024),
    ("tebentafusp", "tebentafusp", ["TEBENTAFUSP", "KIMMTRAK"], "CD3_TCE", "SOLID", "SOLID_GP100_CD3", 2022),
    ("axicabtagene ciloleucel", "axicabtagene_ciloleucel", ["AXICABTAGENE", "YESCARTA"], "CAR_T", "BNHL", "BNHL_CD19_CART", 2017),
    ("tisagenlecleucel", "tisagenlecleucel", ["TISAGENLECLEUCEL", "KYMRIAH"], "CAR_T", "BNHL_ALL", "BNHL_ALL_CD19_CART", 2017),
    ("lisocabtagene maraleucel", "lisocabtagene_maraleucel", ["LISOCABTAGENE", "BREYANZI"], "CAR_T", "BNHL", "BNHL_CD19_CART", 2021),
    ("brexucabtagene autoleucel", "brexucabtagene_autoleucel", ["BREXUCABTAGENE", "TECARTUS"], "CAR_T", "BNHL_ALL", "BNHL_ALL_CD19_CART", 2020),
    ("idecabtagene vicleucel", "idecabtagene_vicleucel", ["IDECABTAGENE", "ABECMA"], "CAR_T", "MM", "MM_BCMA_CART", 2021),
    ("ciltacabtagene autoleucel", "ciltacabtagene_autoleucel", ["CILTACABTAGENE", "CARVYKTI"], "CAR_T", "MM", "MM_BCMA_CART", 2022),
    ("amivantamab", "amivantamab", ["AMIVANTAMAB", "RYBREVANT"], "NEG_CTRL_BSAB", "SOLID", "SOLID_EGFR_MET_CTRL", 2021),
]

NEGATIVE_CONTROL_PTS_30 = [
    "Inguinal hernia",
    "Umbilical hernia",
    "Hiatus hernia",
    "Incisional hernia",
    "Ventral hernia",
    "Cholelithiasis",
    "Nephrolithiasis",
    "Benign prostatic hyperplasia",
    "Osteoarthritis",
    "Intervertebral disc degeneration",
    "Intervertebral disc protrusion",
    "Rotator cuff syndrome",
    "Carpal tunnel syndrome",
    "Haemorrhoids",
    "Diverticulum",
    "Colonic polyp",
    "Lipoma",
    "Uterine leiomyoma",
    "Ovarian cyst",
    "Varicose vein",
    "Hydrocele",
    "Nasal polyps",
    "Sebaceous cyst",
    "Ganglion",
    "Bursitis",
    "Tendonitis",
    "Meniscus injury",
    "Hallux valgus",
    "Dupuytren's contracture",
    "Road traffic accident",
]

PIVOTAL_TRIALS = [
    ("teclistamab", "MajesTEC-1", "NCT04557098"),
    ("teclistamab", "MajesTEC-1_Ph1", "NCT03145181"),
    ("elranatamab", "MagnetisMM-3", "NCT04649359"),
    ("linvoseltamab", "LINKER-MM1", "NCT03761108"),
    ("talquetamab", "MonumenTAL-1", "NCT04634552"),
    ("talquetamab", "MonumenTAL-1_Ph1", "NCT03399799"),
    ("epcoritamab", "EPCORE_NHL-1", "NCT03625037"),
    ("epcoritamab", "EPCORE_DLBCL-1", "NCT04628494"),
    ("glofitamab", "NP30179", "NCT03075696"),
    ("glofitamab", "STARGLO", "NCT04408638"),
    ("mosunetuzumab", "GO29781", "NCT02500407"),
    ("blinatumomab", "TOWER", "NCT02013167"),
    ("blinatumomab", "BLAST", "NCT01207388"),
    ("blinatumomab", "MT103-211", "NCT01466179"),
    ("tarlatamab", "DeLLphi-301", "NCT05060016"),
    ("tarlatamab", "DeLLphi-300", "NCT03319940"),
    ("tebentafusp", "IMCgp100-202", "NCT03070392"),
    ("axicabtagene ciloleucel", "ZUMA-1", "NCT02348216"),
    ("axicabtagene ciloleucel", "ZUMA-7", "NCT03391466"),
    ("axicabtagene ciloleucel", "ZUMA-5", "NCT03105336"),
    ("tisagenlecleucel", "JULIET", "NCT02445248"),
    ("tisagenlecleucel", "ELIANA", "NCT02435849"),
    ("tisagenlecleucel", "ELARA", "NCT03568461"),
    ("lisocabtagene maraleucel", "TRANSCEND_NHL_001", "NCT02631044"),
    ("lisocabtagene maraleucel", "TRANSFORM", "NCT03575351"),
    ("brexucabtagene autoleucel", "ZUMA-2", "NCT02601313"),
    ("brexucabtagene autoleucel", "ZUMA-3", "NCT02614066"),
    ("idecabtagene vicleucel", "KarMMa", "NCT03361748"),
    ("idecabtagene vicleucel", "KarMMa-3", "NCT03651128"),
    ("ciltacabtagene autoleucel", "CARTITUDE-1", "NCT03548207"),
    ("ciltacabtagene autoleucel", "CARTITUDE-4", "NCT04181827"),
    ("amivantamab", "CHRYSALIS", "NCT02609776"),
]


def fetch_json_with_headers(url: str, timeout: int = 90, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8")), dict(r.headers.items())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, {}
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(3.0 * (attempt + 1))
                continue
            if attempt == max_retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(2.5 * (attempt + 1))
    return None, {}


def build_drug_query(terms):
    parts = []
    for t in terms:
        parts.append(f'patient.drug.medicinalproduct:"{t}"')
        parts.append(f'patient.drug.openfda.generic_name:"{t}"')
        parts.append(f'patient.drug.activesubstance.activesubstancename:"{t}"')
    return "(" + "+OR+".join(parts) + ")"


def slim_case(rec: dict, query_drug: str) -> dict:
    pat = rec.get("patient", {})
    slim_drugs = []
    for d in pat.get("drug", []):
        ofda = d.get("openfda", {}) or {}
        slim_drugs.append({
            "mp": d.get("medicinalproduct"),
            "ch": d.get("drugcharacterization"),
            "sd": d.get("drugstartdate"),
            "sdf": d.get("drugstartdateformat"),
            "ed": d.get("drugenddate"),
            "edf": d.get("drugenddateformat"),
            "ind": d.get("drugindication"),
            "act": (d.get("activesubstance") or {}).get("activesubstancename"),
            "gen": ofda.get("generic_name", [])[:4],
            "brd": ofda.get("brand_name", [])[:4],
            "dur": d.get("drugtreatmentduration"),
            "duru": d.get("drugtreatmentdurationunit"),
            "actd": d.get("actiondrug"),
        })
    slim_reacts = [
        {"pt": r.get("reactionmeddrapt"), "out": r.get("reactionoutcome")}
        for r in pat.get("reaction", [])
    ]
    ps = rec.get("primarysource") or {}
    return {
        "qdrug": query_drug,
        "id": rec.get("safetyreportid"),
        "ver": rec.get("safetyreportversion"),
        "rdate": rec.get("receivedate"),
        "rcdate": rec.get("receiptdate"),
        "tdate": rec.get("transmissiondate"),
        "ctry": rec.get("occurcountry"),
        "psctry": rec.get("primarysourcecountry"),
        "qual": ps.get("qualification"),
        "rpttype": rec.get("reporttype"),
        "dup": rec.get("duplicate"),
        "comp": rec.get("companynumb"),
        "ser": rec.get("serious"),
        "death": rec.get("seriousnessdeath"),
        "hosp": rec.get("seriousnesshospitalization"),
        "lt": rec.get("seriousnesslifethreatening"),
        "dis": rec.get("seriousnessdisabling"),
        "oth": rec.get("seriousnessother"),
        "age": pat.get("patientonsetage"),
        "ageu": pat.get("patientonsetageunit"),
        "sex": pat.get("patientsex"),
        "wt": pat.get("patientweight"),
        "narr": (pat.get("summary") or {}).get("narrativeincludeclinical"),
        "drugs": slim_drugs,
        "reacts": slim_reacts,
    }


def faers_count(search: str):
    u = "https://api.fda.gov/drug/event.json?search=" + urllib.parse.quote(search, safe=SAFE) + "&limit=1"
    r, _ = fetch_json_with_headers(u, timeout=45)
    if not r:
        return 0
    return int(r.get("meta", {}).get("results", {}).get("total", 0))


def download_global_background():
    out_path = PRI_DIR / "faers_global_background_counts.json"
    if out_path.exists():
        print("[SKIP] Global FAERS background counts already exist", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("=== PILLAR 2: Querying Global FAERS Background & 30 Negative-Control PT Counts ===", flush=True)
    era = "receivedate:[20170101+TO+20260930]"
    r0, _ = fetch_json_with_headers("https://api.fda.gov/drug/event.json?limit=1")
    meta = r0["meta"]
    tot_all_time = int(meta["results"]["total"])
    tot_era = faers_count(era)
    tot_era_fatal = faers_count(f"{era}+AND+seriousnessdeath:1")

    neg_ctrl_counts = {}
    for pt in NEGATIVE_CONTROL_PTS_30:
        pt_q = f'{era}+AND+patient.reaction.reactionmeddrapt.exact:"{pt}"'
        neg_ctrl_counts[pt] = faers_count(pt_q)
        time.sleep(0.18)

    key_pts = [
        "Cytokine release syndrome",
        "Immune effector cell-associated neurotoxicity syndrome",
        "Neurotoxicity",
        "Haemophagocytic lymphohistiocytosis",
        "Sepsis",
        "Septic shock",
        "Pneumonia",
        "COVID-19",
        "COVID-19 pneumonia",
        "Pneumocystis jirovecii pneumonia",
        "Cytomegalovirus infection",
        "Cytomegalovirus infection reactivation",
        "Hypogammaglobulinaemia",
        "Neutropenia",
        "Febrile neutropenia",
        "Pancytopenia",
        "Cytopenia",
        "Parkinsonism",
        "Cranial nerve paralysis",
        "Myelodysplastic syndrome",
        "Acute myeloid leukaemia",
        "T-cell lymphoma",
        "Second primary malignancy",
        "Progressive multifocal leukoencephalopathy",
    ]
    key_pt_counts = {}
    for pt in key_pts:
        pt_q = f'{era}+AND+patient.reaction.reactionmeddrapt.exact:"{pt}"'
        key_pt_counts[pt] = faers_count(pt_q)
        time.sleep(0.18)

    bg = {
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "faers_last_updated": meta.get("last_updated"),
        "era_filter": "2017-01-01 to 2026-09-30",
        "total_all_time": tot_all_time,
        "total_era": tot_era,
        "total_era_fatal": tot_era_fatal,
        "negative_control_pts_30": neg_ctrl_counts,
        "key_toxicity_pts": key_pt_counts,
    }
    out_path.write_text(json.dumps(bg, indent=2), encoding="utf-8")
    print(f"PILLAR 2 COMPLETE: Global FAERS era N={tot_era:,}, fatal={tot_era_fatal:,}", flush=True)
    return bg


def download_pivotal_trials():
    out_path = VAL_DIR / "pivotal_trials_ctgov_full_ae.json"
    if out_path.exists():
        print("[SKIP] Pivotal CT.gov full AE data already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("=== PILLAR 3: Downloading ClinicalTrials.gov v2 Full AE/Mortality Modules ===", flush=True)
    records = []
    for drug, trial_name, nct in PIVOTAL_TRIALS:
        st, _ = fetch_json_with_headers(f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=45)
        if not st:
            print(f"  WARN: {nct} ({trial_name}) 404", flush=True)
            continue
        ps = st.get("protocolSection", {})
        rs = st.get("resultsSection", {})
        id_m = ps.get("identificationModule", {})
        des = ps.get("designModule", {})
        stat = ps.get("statusModule", {})
        ae = rs.get("adverseEventsModule", {})
        pf = rs.get("participantFlowModule", {})

        records.append({
            "drug": drug,
            "trial_name": trial_name,
            "nctId": nct,
            "briefTitle": id_m.get("briefTitle"),
            "officialTitle": id_m.get("officialTitle"),
            "phases": des.get("phases", []),
            "enrollment": (des.get("enrollmentInfo") or {}).get("count"),
            "overallStatus": stat.get("overallStatus"),
            "startDate": (stat.get("startDateStruct") or {}).get("date"),
            "primaryCompletionDate": (stat.get("primaryCompletionDateStruct") or {}).get("date"),
            "hasResults": bool(st.get("hasResults")),
            "eventGroups": ae.get("eventGroups", []),
            "seriousEvents": ae.get("seriousEvents", []),
            "otherEvents": ae.get("otherEvents", []),
            "participantFlowGroups": pf.get("groups", []),
            "participantFlowPeriods": pf.get("periods", []),
        })
        print(f"  CT.gov {drug:26s} | {trial_name:18s} ({nct}): hasResults={st.get('hasResults')} | groups={len(ae.get('eventGroups', []))} | SAE={len(ae.get('seriousEvents', []))}", flush=True)
        time.sleep(0.1)

    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"PILLAR 3 COMPLETE: {len(records)} trials saved ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return records


def download_fda_labels():
    out_path = VAL_DIR / "fda_labels_17_drugs.json"
    if out_path.exists():
        print("[SKIP] FDA USPI labels already exist", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("=== PILLAR 4: Downloading Official FDA USPI Labels via openFDA label.json ===", flush=True)
    labels = []
    for cname, slug, terms, mod, ind, axis, app_yr in DRUG_SPECS:
        brand = terms[1]
        generic = terms[0]
        rec = None
        for q in [
            f'openfda.brand_name:"{brand}"',
            f'openfda.generic_name:"{generic}"',
            f'spl_product_data_elements:"{brand}"',
        ]:
            u = "https://api.fda.gov/drug/label.json?search=" + urllib.parse.quote(q, safe=SAFE) + "&limit=3"
            res, _ = fetch_json_with_headers(u, timeout=45)
            if res and res.get("results"):
                cands = sorted(res["results"], key=lambda x: x.get("effective_time", ""), reverse=True)
                rec = cands[0]
                break
            time.sleep(0.18)
        if not rec:
            print(f"  WARN: No openFDA label found for {cname} ({brand})", flush=True)
            labels.append({"drug": cname, "brand": brand, "found": False})
            continue
        ofda = rec.get("openfda", {})
        labels.append({
            "drug": cname,
            "brand": brand,
            "found": True,
            "effective_time": rec.get("effective_time"),
            "application_number": ofda.get("application_number", []),
            "manufacturer_name": ofda.get("manufacturer_name", []),
            "boxed_warning": rec.get("boxed_warning", []),
            "indications_and_usage": rec.get("indications_and_usage", []),
            "warnings_and_cautions": rec.get("warnings_and_cautions", []) or rec.get("warnings_and_precautions", []),
            "adverse_reactions": rec.get("adverse_reactions", []),
            "clinical_studies": rec.get("clinical_studies", []),
        })
        print(f"  USPI {cname:28s} ({brand:10s}): effective={rec.get('effective_time')} | boxed={bool(rec.get('boxed_warning'))}", flush=True)
        time.sleep(0.18)

    out_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"PILLAR 4 COMPLETE: {sum(1 for x in labels if x['found'])}/{len(labels)} labels saved", flush=True)
    return labels


def download_one_drug_icsrs(spec):
    cname, slug, terms, mod, ind, axis, app_yr = spec
    dest = BY_DRUG_DIR / f"{slug}.jsonl.gz"
    meta_dest = BY_DRUG_DIR / f"{slug}.meta.json"
    if dest.exists() and meta_dest.exists():
        m = json.loads(meta_dest.read_text(encoding="utf-8"))
        if m.get("complete"):
            print(f"  [CACHED] {cname:28s}: {m['downloaded']:,} / {m['api_total']:,}", flush=True)
            return m

    q = build_drug_query(terms)
    q_enc = urllib.parse.quote(q, safe=SAFE)
    next_url = f"https://api.fda.gov/drug/event.json?search={q_enc}&limit=500&skip=0"
    tmp = BY_DRUG_DIR / f"{slug}.jsonl.gz.tmp"

    api_total = 0
    got = 0
    pages = 0
    last_updated = None
    t0 = time.time()

    with gzip.open(tmp, "wt", encoding="utf-8") as gz:
        while next_url:
            res, hdrs = fetch_json_with_headers(next_url, timeout=120)
            if not res:
                break
            if pages == 0:
                api_total = int(res["meta"]["results"]["total"])
                last_updated = res["meta"].get("last_updated")
            batch = res.get("results", [])
            if not batch:
                break
            for rec in batch:
                gz.write(json.dumps(slim_case(rec, cname), separators=(",", ":")) + "\n")
                got += 1
            pages += 1
            # Extract next Link header (case-insensitive)
            link_val = ""
            for k, v in hdrs.items():
                if k.lower() == "link":
                    link_val = v
                    break
            m_next = re.search(r'<([^>]+)>;\s*rel="next"', link_val)
            next_url = m_next.group(1) if (m_next and got < api_total) else None
            if next_url:
                time.sleep(0.25)

    tmp.rename(dest)
    info = {
        "drug": cname,
        "slug": slug,
        "modality": mod,
        "indication_group": ind,
        "target_axis": axis,
        "approval_year": app_yr,
        "api_total": api_total,
        "downloaded": got,
        "pages": pages,
        "complete": (got == api_total and api_total > 0),
        "faers_last_updated": last_updated,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_dest.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  [DONE]   {cname:28s}: {got:6,d} / {api_total:6,d} ({pages:2d} pages, {info['elapsed_sec']}s)", flush=True)
    return info


def download_all_icsrs_parallel():
    print("=== PILLAR 1: Downloading 100% of ICSRs across all 17 drugs (4 polite workers, limit=500 + search_after) ===", flush=True)
    results = []
    # Sort largest drugs first for optimal parallel load balancing
    order = sorted(DRUG_SPECS, key=lambda x: x[0] not in ("blinatumomab", "axicabtagene ciloleucel", "ciltacabtagene autoleucel", "amivantamab", "tisagenlecleucel"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(download_one_drug_icsrs, sp) for sp in order]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda x: [s[0] for s in DRUG_SPECS].index(x["drug"]))
    tot_api = sum(r["api_total"] for r in results)
    tot_got = sum(r["downloaded"] for r in results)
    audit = {
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "faers_last_updated": results[0].get("faers_last_updated") if results else None,
        "total_api": tot_api,
        "total_downloaded": tot_got,
        "all_complete": all(r["complete"] for r in results),
        "per_drug": results,
    }
    (PRI_DIR / "icsr_download_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"PILLAR 1 COMPLETE: {tot_got:,} / {tot_api:,} ICSRs across 17 drugs (all_complete={audit['all_complete']})", flush=True)
    return audit


def update_manifest():
    files = []
    for p in sorted(RAW_DIR.rglob("*")):
        if p.is_file() and p.name not in ("DATA_MANIFEST.json", "SHA256SUMS.txt") and not p.name.endswith(".tmp"):
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            files.append({
                "rel_path": str(p.relative_to(RAW_DIR)),
                "bytes": p.stat().st_size,
                "sha256": sha,
            })
    total_bytes = sum(f["bytes"] for f in files)
    (RAW_DIR / "DATA_MANIFEST.json").write_text(json.dumps({
        "study_slug": "pancancer-tcell-redirecting-late-fatal-toxicity",
        "article_folder": ARTICLE_DIR.name,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 2),
        "files": files,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    (RAW_DIR / "SHA256SUMS.txt").write_text(
        "\n".join(f"{f['sha256']}  {f['rel_path']}" for f in files) + "\n", encoding="utf-8"
    )
    print(f"MANIFEST UPDATED: {len(files)} files, {total_bytes / 1e6:.2f} MB", flush=True)


def main():
    t0 = time.time()
    download_global_background()
    download_pivotal_trials()
    download_fda_labels()
    download_all_icsrs_parallel()
    update_manifest()
    print(f"ALL STAGE-1 DATA DOWNLOADS COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
