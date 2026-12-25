# Fatal infection reporting after CD3-directed T-cell engagers and CAR T-cell therapies: reaction-level attribution, reporting-stratum confounding, and product-specific divergence

Reproducible Python (3.10) and R (4.5.3) pharmacovigilance pipeline, independent full-precision R cross-verification (`148/148` checks passing with `jsonlite::write_json(..., digits = NA)` and maximum relative discrepancy `2.10e-6`), vector figure-generation routines, and frozen aggregate summary outputs evaluating reaction-level fatal infection attribution, reporting-stratum confounding, Weibull time-to-onset dynamics, product-specific BCMA CAR-T divergence (`cilta-cel` vs `ide-cel`), and FDA USPI / ClinicalTrials.gov denominator calibration across 51,468 deduplicated FAERS reports.

> **Versioning note:** The immutable `v1.0-submitted` tag preserves the initial submission snapshot, while the `main` branch provides the updated reproducible analysis pipeline, R 4.5.3 dual-engine verification (`digits = NA`), and frozen aggregate results.

## Contents

### `code/`
- `code/01_download_full_datasets.py`
- `code/02_analyze_full.py`
- `code/04_endpoint_validity_upgrade.py`
- `code/08_v3_full_recompute.py`
- `code/08_v3_verify_r.R`
- `code/09_v3_generate_figures.py`

### `results/`
- `results/endpoint_validity_upgrade.json`
- `results/master_results.json`
- `results/meddra_pt_definitions.json`
- `results/v3_r_verification.json`
- `results/v3_recompute_results.json`

### `environment/`
- `environment/MANIFEST.sha256`
- `environment/r_packages.txt`
- `environment/requirements.txt`

## Reproduction

1. Install Python 3.10 dependencies (`pip install -r environment/requirements.txt`) and R 4.5.3 packages listed in `environment/r_packages.txt`.
2. Acquire public openFDA FAERS, FDA USPI label, and ClinicalTrials.gov datasets via `code/01_download_full_datasets.py`.
3. Execute `code/02_analyze_full.py`, `code/04_endpoint_validity_upgrade.py`, and `code/08_v3_full_recompute.py` to generate full-precision pharmacovigilance outputs.
4. Run independent R 4.5.3 verification (`Rscript code/08_v3_verify_r.R`) to verify `148/148` double-precision checks (`digits = NA`) in `results/v3_r_verification.json`.
5. Run `code/09_v3_generate_figures.py` to reproduce publication vector figures.

Verify file integrity of all analytical scripts and frozen aggregate results via:

```bash
shasum -a 256 -c environment/MANIFEST.sha256
```

## Data Availability & Ethics

All inputs derive exclusively from publicly available, de-identified regulatory, clinical trial registry, pharmacovigilance, and published benchmark datasets. No individual-level private health information is stored in this repository.

## License

Released under the MIT License (see `LICENSE`).
