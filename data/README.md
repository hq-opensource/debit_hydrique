# Dataset of the 245 gauged stations

This folder holds the inputs and targets of the models: one daily time series per gauged station,
the static attributes of each station's SWOT reach, the pruned river graph of the GAT-LSTM (2 hops) and the
cross-validation splits. The preprocessing pipeline (`preprocessing/prepare_data.sh`) reads this
folder and never modifies it.

## Content

| Path | Content |
|---|---|
| `time_series/<basin_id>.nc` | 245 NetCDF files, one per station, dimension `date` (1 June 2023 to 31 May 2026, 1096 days) |
| `attributes/static_attributes.csv` | One row per station: SWORD reach attributes, station location, region, relocation |
| `graph/pruned_sword_river_graph.npz` | Pruned SWORD river graph of the GAT-LSTM (2 hops): 642 reaches (gauged and ungauged) and 455 flow edges |
| `splits/fold_<k>/{train,val}_basins.txt` | Spatial cross-validation folds (142 stations) |
| `splits/test_basins.txt` | 13 independent test stations (12 in Québec, 1 in New York) |
| `basins.txt` | The 245 station identifiers |
| `LICENSE` | Licence of the dataset (CC BY-NC 4.0) and of each source |

The prefix of each `basin_id` gives the discharge provider:

| Prefix | Provider | Stations |
|---|---|---|
| `usgs_` | U.S. Geological Survey | 148 |
| `cehq_` | Centre d'expertise hydrique du Québec | 50 |
| `eccc_` | Environment and Climate Change Canada (Water Survey of Canada) | 35 |
| `hydro-quebec_` | Hydro-Québec | 12 |

The stations cover Québec (64), Michigan (62), New York (38), Ontario (28), Maine (26),
New Hampshire (12), Vermont (10) and New Brunswick (5).

### Variables of `time_series/*.nc`

| Group | Variables |
|---|---|
| ERA5 forcings (daily) | `tp`, `cp`, `lsp`, `e`, `pev`, `ssrd`, `strd`, `ssr`, `str`, `tsr`, `slhf`, `sshf`, `u10`, `v10`, `sp`, `d2m`, `tmax`, `tmin`, `tcc`, `tcwv`, `sd`, `cape`, `cin` |
| SWOT reach observations | `wse`, `width`, `slope` and their uncertainties `wse_u`, `width_u`, `slope_u`; quality flag `reach_q`; `ice_clim_clean`, `dark_frac`, `xtrk_dist` |
| SWOT availability | `swot_avail` (1 on overpass days, 0 otherwise) |
| Calendar | `sin_doy`, `cos_doy` |
| Target | `Q_cms`, observed daily discharge (m³/s) |

SWOT variables are NaN on days without an overpass. Global attributes give `station_id`,
`reach_id`, `orig_reach_id` and `relocated`.

## Inventory of the published data and outputs

Every source below is public. The data are a static snapshot (1 June 2023 to 31 May 2026); the outputs come from
the models of the manuscript and are not updated.

| Path | Files | Size | Content | Owner | Licence |
|---|---|---|---|---|---|
| `data/time_series/` | 245 | 48.7 MB | Daily ERA5, SWOT and observed discharge per station (NetCDF) | Discharge providers, Copernicus, NASA/CNES | Licence of each provider; CC BY-NC 4.0 for `hydro-quebec_*` files and the merging |
| `data/attributes/` | 1 | 65 kB | SWORD reach attributes and station location (CSV) | SWORD developers, discharge providers, Hydro-Québec (mapping) | CC BY 4.0 (SWORD); CC BY-NC 4.0 (Hydro-Québec additions) |
| `data/graph/` | 1 | 72 kB | Pruned SWORD river graph of the GAT-LSTM (NumPy archive, no pickle) | SWORD developers, Hydro-Québec (pruning) | CC BY 4.0 (SWORD); CC BY-NC 4.0 (Hydro-Québec additions) |
| `data/splits/`, `data/basins.txt` | 12 | 19 kB | Station identifiers of the folds and of the test set | Hydro-Québec | CC BY-NC 4.0 |
| `results/cv/` | 24 | 5.2 MB | Configuration, per-station metrics, out-of-fold predictions and summary of 6 models (YAML, CSV, gzipped CSV, JSON) | Hydro-Québec (predictions, metrics); discharge providers (observed discharge) | CC BY-NC 4.0 (predictions, metrics); licence of each provider (observed discharge) |
| `results/test/` | 12 | 0.5 MB | Per-station metrics, predictions and summary of 4 final models at the 13 test stations | Hydro-Québec (predictions, metrics); discharge providers (observed discharge) | CC BY-NC 4.0 (predictions, metrics); licence of each provider (observed discharge) |
| `results/swot_discharge_product/` | 2 | 1.3 MB | SWOT Level 4 discharge (consensus, flow-law algorithms, SIC4DVar) at the study stations (CSV) | NASA/CNES | CC0 1.0 |
| `analysis/figures/` | 10 | 3.7 MB | Figures of the manuscript (PNG), written by the notebooks | Hydro-Québec | CC BY-NC 4.0; the observed discharge shown keeps the licence of its provider |

## Sources and licences

The dataset combines data from several organizations, and each part keeps the licence of the organization
that produced it. [CC BY-NC 4.0](../LICENSES/CC-BY-NC-4.0.txt) (non-commercial use, with attribution) applies
only to the contributions of Hydro-Québec: the discharge of the 12 Hydro-Québec stations and the work produced
for this study (station selection and mapping, merged time series, splits, attributes, pruned graph, results and
figures). The data of the other organizations are not Hydro-Québec data: they remain under their original
licence and must be credited to their provider:

| Source | Data | Licence | Required attribution |
|---|---|---|---|
| Hydro-Québec, [open data](https://donnees.hydroquebec.com/explore/assets/donnees-hydrometeorologiques/) | Daily discharge, 12 stations | [CC BY-NC 4.0](../LICENSES/CC-BY-NC-4.0.txt) | Credit Hydro-Québec as the source |
| [U.S. Geological Survey](https://waterdata.usgs.gov/) | Daily discharge, 148 stations | [CC0 1.0](../LICENSES/CC0-1.0.txt) | Credit the USGS as the source |
| [Environment and Climate Change Canada](https://wateroffice.ec.gc.ca/) | Daily discharge, 35 stations | [Open Government Licence - Canada 2.0](../LICENSES/OGL-Canada-2.0.txt) | "Contains information licensed under the Open Government Licence – Canada" |
| [Centre d'expertise hydrique du Québec](https://www.cehq.gouv.qc.ca/) | Daily discharge, 50 stations | [CC BY 4.0](../LICENSES/CC-BY-4.0.txt) | Credit the CEHQ as the source |
| Copernicus Climate Change Service, [CDS](https://cds.climate.copernicus.eu/datasets/derived-era5-single-levels-daily-statistics) | ERA5 daily statistics on single levels | [CC BY 4.0](../LICENSES/CC-BY-4.0.txt) | "Contains modified Copernicus Climate Change Service information [2023-2026]" |
| SWORD v17b, [Zenodo](https://doi.org/10.5281/zenodo.15299138) | Reach attributes, river graph | [CC BY 4.0](../LICENSES/CC-BY-4.0.txt) | Altenau et al., SWOT River Database (SWORD) v17b, doi:10.5281/zenodo.15299138 |
| NASA/CNES SWOT mission, [PO.DAAC](https://podaac.jpl.nasa.gov/dataset/SWOT_L2_HR_RiverSP_reach_D) | L2_HR_RiverSP reach product, version D | [CC0 1.0](../LICENSES/CC0-1.0.txt) | Cite the dataset DOI |

[LICENSE](LICENSE) states the licence of this folder and [NOTICE](../NOTICE) gathers the attribution
texts. The SWOT Level 4 discharge products in `results/swot_discharge_product/` come from
[NASA Earthdata](https://www.earthdata.nasa.gov/data/catalog/pocloud-swot-l4-hr-dawg-sos-discharge-v3-3)
under the same licence as the SWOT observations (CC0 1.0).

## Processing applied before this folder

1. Each gauging station is mapped to the SWORD v17b reach on which it lies. Only stations located
   on a SWORD reach are kept, which limits the dataset to 245 stations.
2. When the reach of a station has no valid SWOT observation, the station moves to a nearby reach
   of the same river with a similar drainage area. 24 stations moved: `relocated` is 1,
   and `orig_reach_id` keeps the original reach.
3. SWOT L2_HR_RiverSP observations of the reach are kept as raw daily values, with NaN between
   overpasses; no filtering or interpolation is applied at this stage.
4. ERA5 hourly fields on the 0.25° grid (about 28 km by 19 km in the study domain) are
   aggregated to daily values for each station.
5. Observed daily discharge comes unchanged from each provider.
6. The four sources are merged on the daily `date` axis into one NetCDF file per station.

`preprocessing/` then gap-fills, filters and smooths the SWOT variables
(see [docs/data_flow.md](../docs/data_flow.md)).

## Nature of the data

The dataset is a static snapshot for the period of the manuscript (1 June 2023 to 31 May 2026).
It is not updated: new SWOT releases, ERA5 updates or revised discharge records do not change it.

## Known limitations

- SWOT observes each reach only on overpass days, so most days of the SWOT variables are NaN.
- SWOT quality varies: `reach_q` flags suspect, degraded and bad observations, and ice cover
  (`ice_clim_clean`) and dark water (`dark_frac`) degrade some of them.
- 24 stations use a relocated reach, whose discharge can differ from the station discharge by
  the inflow between the two reaches. These stations serve for training only: no
  cross-validation or test fold contains them.
- Stations lie only on SWORD reaches observed by SWOT, which targets rivers wider than about
  100 m, so the dataset does not represent small rivers.
- An ERA5 cell covers several consecutive SWORD reaches (about 8 km each), which receive nearly
  identical forcings.
- Recent discharge records can be provisional; providers may revise them after this snapshot.
- The observed discharge is raw: no cleaning removes gaps or outliers.
