# Virtual stream gauges: predicting discharge in ungauged rivers using SWOT observations and graph neural networks

[![Code: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![Data: CC BY-NC 4.0 and source licences](https://img.shields.io/badge/Data-CC_BY--NC_4.0_%2B_source_licences-lightgrey.svg)](data/LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-ee4c2c.svg)](https://pytorch.org/)
[![PyG 2.8](https://img.shields.io/badge/PyG-2.8-3c2179.svg)](https://pytorch-geometric.readthedocs.io/)
[![Maintenance: as-is](https://img.shields.io/badge/maintenance-as--is-lightgrey.svg)](#maintenance-status)

This repository holds the code, data and results of the manuscript
*"Virtual stream gauges: predicting discharge in ungauged rivers using SWOT observations and graph neural networks"* (Faucher et al., submitted to *Hydrology and Earth System Sciences*).

## Overview

The models estimate daily discharge at ungauged river reaches of Québec and neighbouring regions.
They combine **SWOT** observations (water surface elevation, width, slope), **ERA5**
meteorological forcings and the **SWORD** river network. A 5-fold spatial cross-validation on
142 stations and an independent test set of 13 stations (12 in Québec, 1 in New York) evaluate each model.

| Model | Dynamic inputs | Architecture |
|---|---|---|
| Sat-LSTM | SWOT | LSTM (NeuralHydrology) |
| Meteo-LSTM | ERA5 | LSTM (NeuralHydrology) |
| Fusion-LSTM | ERA5 + SWOT | LSTM (NeuralHydrology) |
| GAT-LSTM (1, 2, 3 hops) | ERA5 + SWOT + river graph | LSTM + graph attention routing (PyTorch Geometric) |

## Repository structure

```
data/                           Dataset of the 245 gauged stations (see data/README.md)
  time_series/<station>.nc        daily ERA5, raw SWOT (NaN between overpasses) and observed Q_cms
  attributes/static_attributes.csv  SWORD reach attributes, station location, region, relocation
  graph/pruned_sword_river_graph.npz  Pruned SWORD river graph of the GAT-LSTM (2 hops)
  splits/                         fold_<k>/{train,val}_basins.txt and test_basins.txt
preprocessing/
  prepare_data.sh                 Runs the four steps below: data/ -> processed_data/
  ffill_dataset.py                1. Gap-filling of the SWOT variables
  dynamic_swot_filter.py          2. Quality-flag-aware outlier filter
  kalman.py                       3. Causal Kalman filter (local linear trend, pooled MLE variances)
  build_nh_dataset.py             4. NeuralHydrology dataset (days_since_swot, Q_log)
models/
  gat_lstm.py                     GAT-LSTM architecture and weighted NSE* loss
  train_lstm.py                   Trains the Sat-, Meteo- and Fusion-LSTM with NeuralHydrology
  scripts/train_gat.py            Trains the GAT-LSTM
  scripts/evaluate.py             Computes per-station metrics of a predictions file
  scripts/nh_dataset.py           NeuralHydrology dataset class
results/
  cv/<model>/                     config.yml, metrics_per_station.csv, predictions.csv.gz, summary.json
  test/<model>/                   the same files for the 13 independent test stations
  swot_discharge_product/         SWOT discharge products (consensus, SIC4DVar) at the study stations
analysis/
  utils.py                        Loaders, metrics and plotting helpers shared by the notebooks
  1_study_area.ipynb ... 7_network_timing.ipynb   Figures and tables of the manuscript
  figures/                        Figures written by the notebooks
docs/data_flow.md               Pipeline diagram, inputs and intermediate outputs
requirements.txt                Pinned dependencies to run the models and the notebooks
requirements-dev.txt            Pinned development tools (Ruff, mypy, pip-audit, ...)
pyproject.toml                  Package metadata, dependency ranges and Ruff settings
NOTICE                          Third-party data sources and required attributions
```

## Installation

The code needs Python 3.12. GPU training needs an NVIDIA driver that supports CUDA 13 (PyTorch
2.15 wheels from PyPI); the preprocessing and the notebooks run on a CPU.

Create a virtual environment and install the pinned dependencies from the repository root.

On Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

`requirements.txt` holds the model and notebook dependencies. To run the code checks, also
install `requirements-dev.txt`.

The code checks (lint, format, secret and forbidden-file detection, licence headers) run with
[pre-commit](https://pre-commit.com/) and in the `checks` GitHub Actions workflow:

```bash
pip install -r requirements-dev.txt
pre-commit install --hook-type pre-commit --hook-type pre-push
pre-commit run --all-files
```

## Configuration

Each model reads its hyperparameters, input features and random seed from
`results/cv/<model>/config.yml`, the configuration selected by cross-validation. Command-line
arguments set the paths, the fold and the device:

| Script | Main arguments |
|---|---|
| `preprocessing/prepare_data.sh` | output directory (default `processed_data`), number of workers (default 8) |
| `models/train_lstm.py` | `--config`, `--fold k` or `--final --epochs n`, `--data-dir`, `--run-dir` |
| `models/scripts/train_gat.py` | `--config`, `--arrays`, `--graph`, `--fold k` or `--final --epochs n`, `--output`, `--device` |
| `models/scripts/evaluate.py` | `--predictions`, `--output`, `--data-dir`, `--start-date` |

Run any script with `--help` to list every argument and its default.

## Usage

Run all commands from the repository root. [docs/data_flow.md](docs/data_flow.md) shows how the
steps connect.

**1. Prepare the data.** `prepare_data.sh` builds `processed_data/` from `data/`: gap-filling,
SWOT outlier filter, Kalman filter and NeuralHydrology layout.

```bash
bash preprocessing/prepare_data.sh processed_data 8   # output directory, number of workers
```

**2. Train the LSTMs** on one cross-validation fold, or as the final model on every non-test
station. The final model trains for the mean of the best cross-validation epochs (see
`summary.json`).

```bash
python models/train_lstm.py --config results/cv/fusion/config.yml --fold 0
python models/train_lstm.py --config results/cv/fusion/config.yml --final --epochs 26
```

**3. Train the GAT-LSTM.** The GAT-LSTM also reads the node arrays of the SWORD sub-network
(gauged and ungauged reaches). These arrays are too large for this repository. The pruned river graph of the GAT-LSTM (2 hops) is
`data/graph/pruned_sword_river_graph.npz`.

```bash
python models/scripts/train_gat.py --config results/cv/gat2h/config.yml \
    --arrays node_arrays.npz --graph data/graph/pruned_sword_river_graph.npz \
    --fold 0 --output runs/gat2h_fold0
python models/scripts/train_gat.py --config results/cv/gat2h/config.yml \
    --arrays node_arrays.npz --graph data/graph/pruned_sword_river_graph.npz \
    --final --epochs 36 --output runs/gat2h_final
```

**4. Evaluate** a predictions file (`date, station_id, q_sim`) against the observations:

```bash
python models/scripts/evaluate.py --predictions runs/gat2h_fold0/predictions.csv.gz --output runs/gat2h_fold0
```

## Results

`results/cv/<model>/` holds, for each of the six models:

- `config.yml`: the selected hyperparameters;
- `metrics_per_station.csv`: NSE, KGE, RMSE, r, alpha, beta and NNSE at the 142
  cross-validation stations;
- `predictions.csv.gz`: the out-of-fold daily simulated discharge;
- `summary.json`: the pooled metrics and the best epoch of each fold.

`results/test/<model>/` holds the four final models (Sat-, Meteo-, Fusion-LSTM and GAT-LSTM with
2 hops). Each final model trains on the 232 non-test stations for the mean of its best
cross-validation epochs (17, 20, 26 and 36 epochs). The test set covers 13 independent
stations from 26 March 2024 to 31 May 2026, the period covered by every model. The metrics
compare the simulations with the raw observed discharge, without any cleaning:

| Model | Mean NSE | Median NSE | Mean KGE | Median KGE | % NSE > 0 |
|---|---|---|---|---|---|
| Sat-LSTM | 0.285 | 0.225 | 0.369 | 0.427 | 84.6 |
| Meteo-LSTM | 0.491 | 0.472 | 0.539 | 0.596 | 100.0 |
| Fusion-LSTM | 0.399 | 0.491 | 0.468 | 0.538 | 92.3 |
| GAT-LSTM (2 hops) | **0.503** | **0.678** | **0.553** | **0.609** | 84.6 |

PyTorch 2.5.1 produced the published results. The pinned PyTorch 2.15 fixes known
vulnerabilities of 2.5.1; retrained models can differ slightly from the published metrics.

`results/swot_discharge_product/` holds the SWOT Level 4 discharge estimates (consensus, the
individual flow-law algorithms and SIC4DVar) at the reach of each study station or at an
adjacent reach (`source` column).

## Analysis notebooks

The notebooks in `analysis/` reproduce the figures and tables of the manuscript from `data/` and
`results/` only, without retraining any model. They write the figures to `analysis/figures/`.

| Notebook | Content | Figures |
|---|---|---|
| `1_study_area.ipynb` | Gauged stations by region and data source; spatial cross-validation folds and test stations | `stations_regions_sources.png`, `stations_folds.png` |
| `2_model_performance.ipynb` | Cross-validation and test metrics, NSE distributions, KGE components, test hydrographs | `cv_nse_box_cdf.png`, `cv_kge_components.png`, `test_hydrographs_swot.png` |
| `3_swot_products.ipynb` | Sat-LSTM and the other models against the SWOT consensus and SIC4DVar discharge | `sat_vs_swot_box.png` |
| `4_statistical_tests.ipynb` | One-sided paired Wilcoxon signed-rank tests, paired Cohen's d, rank-biserial correlation | - |
| `5_basins_controls.ipynb` | NSE gain of the GAT-LSTM over the Meteo-LSTM by location and drainage area | `basin_controls_map_dnse_gat.png` |
| `6_seasonal_performance.ipynb` | Timing, peak and volume of the spring freshet | `freshet_errors.png` |
| `7_network_timing.ipynb` | Hydrograph timing and upstream neighbourhood of each station | `fig_network_timing_lags.png`, `fig_network_receptive_field.png` |

```bash
jupyter lab analysis/
```

The maps download the Natural Earth basemaps, which requires an internet connection.

## Data

`data/` holds one NetCDF file per gauged station, from 1 June 2023 to 31 May 2026, with daily
ERA5 forcings, raw SWOT reach observations and observed discharge (`Q_cms`). It also holds the
static attributes of the SWORD reach of each station and the river graph.
[data/README.md](data/README.md) describes each source, its licence, the processing applied and
the known limitations.

| Product | Version | Use | Source | Licence |
|---|---|---|---|---|
| SWOT Level 2 KaRIn High Rate River Single Pass (L2_HR_RiverSP), reach product | D | WSE, width, slope and quality flags (`data/time_series/`) | [PO.DAAC](https://podaac.jpl.nasa.gov/dataset/SWOT_L2_HR_RiverSP_reach_D) | [CC0 1.0](LICENSES/CC0-1.0.txt) |
| SWOT River Database (SWORD) | 17b | Static reach attributes, river graph | [Zenodo](https://zenodo.org/records/15299138) | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |
| SWOT Level 4 river discharge (SWOT_L4_HR_RiverSP, SWORD of Science), unconstrained, North America | 3 (from L2_HR_RiverSP version C, on SWORD 16; May 2023 to May 2025) | Consensus and flow-law discharge (`results/swot_discharge_product/`) | [NASA Earthdata](https://www.earthdata.nasa.gov/data/catalog/pocloud-swot-l4-hr-dawg-sos-discharge-v3-3) | [CC0 1.0](LICENSES/CC0-1.0.txt) |
| ERA5 hourly data on single levels, aggregated to daily | - | Meteorological forcings | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/datasets/derived-era5-single-levels-daily-statistics) | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |
| Daily discharge, U.S. Geological Survey (148 stations) | - | Observed discharge `Q_cms` | [USGS Water Data](https://waterdata.usgs.gov/) | [CC0 1.0](LICENSES/CC0-1.0.txt) |
| Daily discharge, Environment and Climate Change Canada (35 stations) | - | Observed discharge `Q_cms` | [Water Office](https://wateroffice.ec.gc.ca/) | [OGL-Canada 2.0](LICENSES/OGL-Canada-2.0.txt) |
| Daily discharge, Centre d'expertise hydrique du Québec (50 stations) | - | Observed discharge `Q_cms` | [CEHQ](https://www.cehq.gouv.qc.ca/) | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |
| Daily discharge, Hydro-Québec (12 stations) | - | Observed discharge `Q_cms` | [Hydro-Québec open data](https://donnees.hydroquebec.com/explore/assets/donnees-hydrometeorologiques/) | [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt) |

## Licence

The code is released under the [MIT License](LICENSE).

The data in `data/` and `results/` combine data from several organizations, and each part keeps the licence
of the organization that produced it. The
[Creative Commons Attribution-NonCommercial 4.0 International License](LICENSES/CC-BY-NC-4.0.txt)
(CC BY-NC 4.0) applies only to the contributions of Hydro-Québec: the discharge of the 12 Hydro-Québec stations
and the work produced for this study (station selection and mapping, merged time series, splits, attributes,
pruned graph, results and figures). The data of the other organizations are not Hydro-Québec data: they remain
under their original licence and must be credited to their provider (see [Data](#data),
[data/LICENSE](data/LICENSE) and [NOTICE](NOTICE)):

| Licence | Sources | Text |
|---|---|---|
| CC BY-NC 4.0 | Hydro-Québec contributions: discharge of the 12 Hydro-Québec stations, merged data, splits, attributes, graph, results and figures | [LICENSES/CC-BY-NC-4.0.txt](LICENSES/CC-BY-NC-4.0.txt) |
| CC BY 4.0 | CEHQ discharge, ERA5, SWORD | [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt) |
| OGL-Canada 2.0 | ECCC discharge | [LICENSES/OGL-Canada-2.0.txt](LICENSES/OGL-Canada-2.0.txt) |
| CC0 1.0 | USGS discharge, SWOT Level 2 and Level 4 products | [LICENSES/CC0-1.0.txt](LICENSES/CC0-1.0.txt) |
| MIT | Code | [LICENSES/MIT.txt](LICENSES/MIT.txt) |

The repository does not include third-party code. The GAT-LSTM follows the LSTM and graph routing design of
Mosaffa et al. ([2026](https://doi.org/10.5194/hess-30-2079-2026);
[GNN_flow_routing](https://github.com/hmosaffa/GNN_flow_routing), MIT), but its code is written independently.
The LSTM models use [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology) (BSD 3-Clause) as an
unmodified dependency. The Python dependencies, installed from PyPI with `requirements.txt`, keep their own
licences, all compatible with the MIT License; the `checks` workflow lists them and fails on any GPL licence. On Linux, PyTorch also installs NVIDIA CUDA libraries, which are distributed by NVIDIA
under its own licence terms and are not redistributed by this repository.

## Disclaimer

The code and the data are provided "as is", for research purposes, without warranty of any kind, express or
implied, including accuracy, completeness or fitness for a particular purpose. Hydro-Québec and the authors are
not liable for any use of the code, the data or the results. This notice does not restrict the rights that the
licences of the other data providers grant.

## Maintenance status

This repository is provided as-is to accompany the manuscript. It is not actively maintained,
and contributions are not accepted.

## Contact

Open an issue on this repository for questions about the code or the data. Pull requests are not accepted
(see [Maintenance status](#maintenance-status)).

## Acknowledgements

This work is part of a research collaboration between Mila - Quebec Artificial Intelligence
Institute, Université de Montréal and the Hydro-Québec Research Institute (IREQ). Mitacs and
IREQ funded the project jointly through a research internship. The authors thank IREQ for hosting
the project and its research team for its support.

The authors also thank the data providers: NASA and CNES for the SWOT mission, the SWORD
developers, the Copernicus Climate Change Service for ERA5, and the U.S. Geological Survey,
Environment and Climate Change Canada, the Centre d'expertise hydrique du Québec and Hydro-Québec
for the discharge records.

## Citation

The manuscript is submitted to *Hydrology and Earth System Sciences* (HESS) and has not yet been peer reviewed.
Until it is published, please cite:

```bibtex
@unpublished{faucher2026virtualgauges,
  title  = {Virtual stream gauges: predicting discharge in ungauged rivers using {SWOT} observations and graph neural networks},
  author = {Faucher, Laurent and Larouche, Alexandre and De S{\`e}ve, Danielle and Truchon, Eric and Haguma, Didier},
  year   = {2026},
  note   = {Submitted to Hydrology and Earth System Sciences},
  url    = {https://github.com/[TO BE ADDED]}
}
```
