# Extreme Power Ramps Follow Power-Curve Sensitivity, Not Wind Severity

Code for the paper

> E. E. Ogar and S. Chaitusaney, "Extreme Power Ramps Follow Power-Curve Sensitivity, Not Wind Severity: Physics-Guided Probabilistic Forecasting, Conformal Calibration, and the Limits of Causal Discovery at Four Renewable Sites," submitted to *NEXT Energy* (manuscript NXENER-D-26-02823).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24780177.svg)](https://doi.org/10.5281/zenodo.24780177)

Every number in the paper is produced by a command-line script in this repository from the public archives listed below. No data are redistributed here; the scripts download nothing and read the archives from a local folder.

## What the pipeline does

1. **Quality control.** A flag-based layer assigns each observation a 16-bit mask and never changes the data (`qc/`).
2. **Physics-guided features.** Air density, turbulence-corrected aerodynamic power and a power curve fitted on each training fold at the wind sites; clear-sky irradiance, transposition and cell temperature at the photovoltaic site (`features/`).
3. **Ramp target, event attribution and regimes.** The normalized ramp R(t, H), rule-based attribution of each extreme ramp to a meteorological or operational cause, and wind-level and power-curve regimes (`features/`).
4. **Forecasting.** A three-head model (point, quantile, ramp class) evaluated under rolling-origin splits against the strongest reference forecast, with Diebold-Mariano and Clark-West tests and conformal calibration (`models/`, `run_model.py`, `revision/`).
5. **Causal discovery.** PCMCI+ with an assumption audit, thinning to the decorrelation scale and block-bootstrap stability, plus a power analysis of what the protocol could detect (`run_causal.py`, `revision/pcmci_power.py`).

## Installation

Tested with Python 3.14.6 on Windows. The exact package versions used for the paper are pinned in `requirements.txt`.

```powershell
git clone https://github.com/Leo-6xz/extreme-ramps-power-curve.git
cd extreme-ramps-power-curve
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q tests
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

## Data

Download each archive and unpack it under `Dataset/`. Set the paths in `config/paths.json` relative to the repository root, and run every command from the repository root.

| Site | Use in the paper | Source | License |
|---|---|---|---|
| Hill of Towie wind farm (21 × 2.3 MW) | All wind analyses | Clerc and Lingkan, Zenodo, v2.1.0, [doi:10.5281/zenodo.22662930](https://doi.org/10.5281/zenodo.22662930) | CC BY 4.0 |
| HKUST rooftop photovoltaic array (44 channels) | Photovoltaic forecasting | Chen et al., *Renewable Energy* 268 (2026) 125805, [doi:10.1016/j.renene.2026.125805](https://doi.org/10.1016/j.renene.2026.125805); data on [Kaggle](https://www.kaggle.com/datasets/ipcheng1845620444/hk-rooftop-microclimate-pv) | ODbL v1.0 |
| Kelmarsh wind farm (6 × 2.05 MW) | Regime replication | Plumley and Takeuchi, Zenodo, v4, [doi:10.5281/zenodo.16807551](https://doi.org/10.5281/zenodo.16807551) | CC BY 4.0 |
| Penmanshiel wind farm (14 × 2.05 MW) | Regime replication | Plumley and Takeuchi, Zenodo, v3, [doi:10.5281/zenodo.16807304](https://doi.org/10.5281/zenodo.16807304) | CC BY 4.0 |

## Reproducing the paper

Run the commands from the repository root. Each writes its results to the folder named by `--out`.

### Revision analyses (skill, statistical tests, detection, physics features)

```powershell
python run_revision.py --site hot   --folds 5 --out rev_hot --a3
python run_revision.py --site hkust --folds 3 --channels 2 --out rev_hkust
python run_revision.py --site hot   --folds 5 --horizons 1h --out rev_hot_curves
```

`rev_hot` and `rev_hkust` hold `skill_summary.csv` (Tables 11 and 12), `detection.csv` and `rules.csv` (Table 14), `ablation_physics.csv` (Table 16b) and `predictions.csv`, which holds every per-row forecast so that each number can be recomputed without refitting. `rev_hot_curves` holds the detection curves for Figs. 2 and 13.

### Regime analysis and replication (Tables 5, 6a and 6b, Fig. 6)

```powershell
python run_regimes.py --site hot --events ramps_hot_all/ramp_events.csv --out regimes_hot
python run_cubico.py --farm Kelmarsh    --data Dataset/Kelmarsh    --static Kelmarsh_WT_static.csv    --out a6_kelmarsh
python run_cubico.py --farm Penmanshiel --data Dataset/Penmanshiel --static Penmanshiel_WT_static.csv --meter <grid-meter CSV files> --out a6_penmanshiel
```

### Causal discovery power analysis (Section 9.4, Fig. 8b)

```powershell
python -c "from revision import pcmci_power as P; P.simulate(T=748, tau_max=6, pc_alpha=0.01, save='causal_power/pcmci_simulation.csv')"
```

### Figures

```powershell
python make_figures.py --out figures
```

The script reads only the CSV files written above, writes each figure as PDF and 600 dpi PNG, and skips any figure whose input is missing rather than drawing it from placeholder data. Run it with `--only <name>` to redraw one figure.

### Other runners

### run_ablation.py

Component ablation (PART XXVII, addressing the marginal-contribution gap).

```powershell
python run_ablation.py --site hot --folds 5 --horizon 1h
python run_ablation.py --site hkust --folds 3 --channels 1
```

Run `python run_ablation.py --help` for all options.

### run_baselines.py

The baseline table (STEP 8, PART XIX).

```powershell
python run_baselines.py --site hot --years 2016 2017 2018
python run_baselines.py --site hkust --channels 4
```

Run `python run_baselines.py --help` for all options.

### run_capacity.py

Capacity comparison: how much model does this data support? (STEP 11)

```powershell
python run_capacity.py --site hot --folds 3 --horizon 1h
python run_capacity.py --site hot --folds 3 --with-tft
```

Run `python run_capacity.py --help` for all options.

### run_causal.py

First causal run (STEP 9, PART IX).

```powershell
python run_causal.py --site hot
python run_causal.py --site hkust --tau-max 4
```

Run `python run_causal.py --help` for all options.

### run_features_hkust.py

Run the PV physics chain on real HKUST data and score its three claims.

```powershell
python run_features_hkust.py
python run_features_hkust.py --grid 1h --channels 8
```

Run `python run_features_hkust.py --help` for all options.

### run_features_hot.py

Build wind physics features on real Hill of Towie data and check them.

```powershell
python run_features_hot.py --years 2016
python run_features_hot.py --years 2016 2017 --out features_hot
```

Run `python run_features_hot.py --help` for all options.

### run_model.py

Train and evaluate the three-head model (STEP 10, PART XV / XIX / XXI).

```powershell
python run_model.py --site hot --folds 5 --horizon 1h
python run_model.py --site hkust --folds 3 --horizon 1h --channels 2
```

Run `python run_model.py --help` for all options.

### run_qc.py

Run the QC layer over one CSV and write the audit artifacts.

```powershell
python run_qc.py --input <csv> --config config/hkust_qc.json --out qc_out
```

Run `python run_qc.py --help` for all options.

### run_qc_hot.py

Run QC over a Hill of Towie table family.

```powershell
python run_qc_hot.py --family tblGrid --years 2016 --out qc_out_hot_grid
python run_qc_hot.py --family tblSCTurGrid --years 2016 2017         --values wtc_ActPower_mean wtc_PrWindSp_mean --out qc_out_hot_turbines
```

Run `python run_qc_hot.py --help` for all options.

### run_ramps.py

Ramp targets on real data, with the threshold sensitivity PART VII requires.

```powershell
python run_ramps.py --site hot
python run_ramps.py --site hot --years 2016 2017 2018
python run_ramps.py --site hkust --out ramps_hkust
```

Run `python run_ramps.py --help` for all options.

### run_transfer.py

Cross-unit transfer (PART XXIV, addressing the generalization gap).

```powershell
python run_transfer.py --channels 8 --folds 3
```

Run `python run_transfer.py --help` for all options.


## Repository layout

```
.zenodo.json
BACKPORT_CHANGES.md
CITATION.cff
CLOSE_STEP15.md
DATASET_AUDIT.md
GIT_STEP15.md
HANDOFF.md
HOT_AUDIT.md
LICENSE
MANUSCRIPT.md
MANUSCRIPT_GAP_AUDIT.md
METHODOLOGY.md
README.md
RESULTS.md
REVIEWER_ATTACK.md
STEP3_TEMPORAL_ALIGNMENT.md
audit_manuscript.py
audits/                     1 Python files
config/                     
diagnostics/                30 Python files
features/                   6 Python files
make_figures.py
make_results.py
models/                     12 Python files
prepare_release.py
qc/                         7 Python files
requirements.txt
revision/                   8 Python files
run_ablation.py
run_baselines.py
run_capacity.py
run_causal.py
run_cubico.py
run_features_hkust.py
run_features_hot.py
run_model.py
run_qc.py
run_qc_hot.py
run_ramps.py
run_regimes.py
run_revision.py
run_transfer.py
tests/                      16 Python files
```

## Tests

```powershell
python -m pytest -q tests
```

The tests cover quality control, physics features, ramp construction, event attribution, regimes, baselines, splits, causal preparation, the model, conformal calibration and the statistical tests, including a planted-leak test that the leakage check must fail.

## Citation

If you use this code, please cite the paper and this archive. The archive metadata are in `CITATION.cff`; GitHub shows a "Cite this repository" button generated from it.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their own licenses, listed in the Data section.

## Contact

Surachai Chaitusaney, Department of Electrical Engineering, Faculty of Engineering, Chulalongkorn University, Bangkok, Thailand (surachai.c@chula.ac.th).
