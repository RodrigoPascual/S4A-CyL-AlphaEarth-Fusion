# S4A-CyL-AlphaEarth-Fusion

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24567791.svg)](https://doi.org/10.5281/zenodo.24567791)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](environment.yml)
[![PyTorch 2.7](https://img.shields.io/badge/PyTorch-2.7-EE4C2C.svg)](environment.yml)

Code and result tables for the article

> **When do Earth embeddings help crop mapping? Controlled evidence from fusing AlphaEarth with Sentinel-2 parcel time series**
> R. Pascual-García, G. Camps-Valls, P. Latorre-Carmona, J. F. Díez-Pastor, J. M. Aroca-Fernández.

The study fuses an expert on frozen annual AlphaEarth Foundations embeddings with a phenological Sentinel-2 expert
over 4.65–5.06 million parcel-years from Castilla y León (Spain), under Regional, Spatial-transfer and
Temporal-transfer protocols. It compares three decision-level fusion mechanisms (global late fusion, stacking and a
dynamic router) and tests four alternative explanations of the gain: parcel leakage, recalibration of the
Sentinel-2 expert, location and parcel-history priors, and confidence or class priors.

## Repository layout

```
notebooks/
  01_AlphaEarth_GEE_export.ipynb                         AlphaEarth parcel statistics from Earth Engine
  02_Data_Curation_Reconstruction_clean_taxonomy.ipynb   data curation, fragment reconstruction, splits
  03_E01 … 05_E12, 03_E13, 03_E14, 03_E16 *.ipynb          the canonical experiment campaign (E01–E16)
  controls/1_parcel_disjoint_leakage_control/            three-arm leakage control (arms A, B, C)
  controls/2_attribution_controls/                       recalibration and null-expert controls
scripts/                                                 experiment code imported by the notebooks and
                                                         campaign orchestrator
output/experiments/<experiment>/<protocol>/reports/      result tables of the campaign used in the article
tests/                                                   unit tests (pytest)
```

| Experiment | Content |
|---|---|
| E01–E04 | Late-fusion baselines and the SD-gated experts |
| E05 | Contextual meta-learner benchmark (stacking) and global late fusion |
| E06 | AlphaEarth niche diagnostics |
| E07 | Regularized dynamic router |
| E08, E09 | Sentinel-2 input and class-imbalance ablations |
| E10, E11 | Reliability analysis and AlphaEarth counterfactual audit |
| E12 | Temporal-window sensitivity |
| E13 | AlphaEarth balancing ablation |
| E14 | Intermediate fusion (concatenation, FiLM) |
| E16 | Expert-supervision sensitivity (label efficiency) |

## Data

* **S4A-CyL** (Sentinel-2 parcel time series and crop labels, Castilla y León, 2020–2024):
  RIUBU, [doi:10.71486/Q4YZ-P373](https://doi.org/10.71486/Q4YZ-P373), CC BY 4.0. Generation code:
  [github.com/RodrigoPascual/S4A-CyL](https://github.com/RodrigoPascual/S4A-CyL).
* **AlphaEarth Foundations Satellite Embedding** (Google and Google DeepMind), Earth Engine collection
  `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, CC BY 4.0. Parcel means and standard deviations of the 64 dimensions are
  extracted per parcel and year.

The curation notebook expects the fused parcel records in `data/01_raw_samples_combined/` and writes the three
protocols to `data/02_processed_v3_clean_taxonomy/` (`Escenario_1_Regional`, `Escenario_2_Spatial`,
`Escenario_3_Temporal`). The `data/` folder is not part of this repository.

## Installation

```bash
conda env create -f environment.yml
conda activate s4a-alphaearth-fusion
```

The experiments were run on one NVIDIA RTX A6000 (48 GB) with CUDA 11.8.

## Reproducing the article

1. **AlphaEarth extraction.** Run `notebooks/01_AlphaEarth_GEE_export.ipynb` with your Earth Engine project and the
   per-year parcel-ID and label rasters of S4A-CyL uploaded as assets.
2. **Curation.** Run `notebooks/02_Data_Curation_Reconstruction_clean_taxonomy.ipynb`.
3. **Campaign (E01–E16).** From the repository root:
   ```bash
   python scripts/run_canonical_campaign.py --dry-run        # show the plan
   python scripts/run_canonical_campaign.py --new-campaign   # run every step, with resume support
   ```
   Each notebook can also be run on its own; the scenario is chosen with the `E0x_SCENARIO_KEY` environment variable
   described in its first cell.
4. **Leakage control.** In `notebooks/controls/1_parcel_disjoint_leakage_control/`, run the notebooks `00_` to `03_`
   in order, then
   ```bash
   python report_arm.py --arm original
   python extras_arm.py --arm parcel_disjoint --out artifacts/p1_extras
   python verify_arms.py
   ```
5. **Attribution controls.** In `notebooks/controls/2_attribution_controls/`:
   ```bash
   python single_expert_controls.py
   python null_expert_controls.py
   ```

## Included results

`output/experiments/` holds the report tables of the campaign behind the article (metrics, bootstrap summaries,
selected configurations, gate diagnostics and per-class scores). `notebooks/controls/*/artifacts/` holds the
tables of the controls. Model weights and per-parcel predictions are not included because of their size.

## Tests

```bash
python -m pytest tests notebooks/controls
```

## Citation

Please cite the article above. GitHub's "Cite this repository" button uses `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). Result tables (`output/`, `notebooks/controls/*/artifacts/`): CC BY 4.0.
