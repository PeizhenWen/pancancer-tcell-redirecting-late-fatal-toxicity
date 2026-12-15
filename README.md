# Fatal infection reporting after CD3-directed T-cell engagers and CAR T-cell therapies in hematologic and solid cancers

Code and aggregate summary outputs for the analyses and figures reported in the study above. All source data are obtained from public repositories.

## Contents

### `code/`
- `code/01_download_full_datasets.py`
- `code/02_analyze_full.py`
- `code/03_generate_figures.py`
- `code/04_endpoint_validity_upgrade.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/endpoint_validity_upgrade.json`
- `results/master_results.json`
- `results/meddra_pt_definitions.json`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
