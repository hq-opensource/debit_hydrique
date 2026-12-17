# Data flow

This page shows how the raw data in `data/` becomes trained models, metrics and figures. Run every
command from the repository root.

```mermaid
flowchart TD
    subgraph inputs["Inputs (tracked)"]
        TS["data/time_series/*.nc<br/>ERA5, raw SWOT, Q_cms"]
        AT["data/attributes/static_attributes.csv"]
        SP["data/splits/"]
        GR["data/graph/pruned_sword_river_graph.npz<br/>(GAT-LSTM, 2 hops)"]
    end
    NA["node_arrays.npz"]

    subgraph prep["preprocessing/prepare_data.sh"]
        S1["1. ffill_dataset.py<br/>gap-filling"] --> W1[("_work/ffill")]
        W1 --> S2["2. dynamic_swot_filter.py<br/>quality-aware outlier filter"] --> W2[("_work/filtered<br/>+ filtering_report.json")]
        W2 --> S3["3. kalman.py<br/>causal Kalman filter"] --> W3[("_work/kalman<br/>+ params.csv, run_metadata.json")]
        W3 --> S4["4. build_nh_dataset.py<br/>days_since_swot, Q_log"]
    end

    TS --> S1
    AT --> S1
    SP --> S4
    S4 --> PD[("processed_data/")]

    PD --> LSTM["models/train_lstm.py<br/>Sat-, Meteo-, Fusion-LSTM"]
    NA --> GAT["models/scripts/train_gat.py<br/>GAT-LSTM"]
    GR --> GAT
    SP --> GAT
    LSTM --> PR[("predictions.csv.gz")]
    GAT --> PR
    PR --> EV["models/scripts/evaluate.py"]
    TS --> EV
    EV --> RS[("results/cv, results/test<br/>metrics_per_station.csv, summary.json")]

    RS --> NB["analysis/*.ipynb"]
    TS --> NB
    AT --> NB
    NB --> FG[("analysis/figures/*.png")]
```

## Execution order

| Step | Command | Reads | Writes |
|---|---|---|---|
| 1-4 | `bash preprocessing/prepare_data.sh processed_data 8` | `data/` | `processed_data/` |
| 5 | `python models/train_lstm.py --config results/cv/<model>/config.yml --fold k` | `processed_data/` | `runs/` |
| 6 | `python models/scripts/train_gat.py --config results/cv/gat2h/config.yml --arrays node_arrays.npz --graph data/graph/pruned_sword_river_graph.npz --fold k --output runs/<name>` | node arrays, graph, `data/splits/` | `runs/<name>/` |
| 7 | `python models/scripts/evaluate.py --predictions <file> --output <dir>` | predictions, `data/time_series/` | `metrics_per_station.csv`, `summary.json` |
| 8 | `jupyter lab analysis/` | `data/`, `results/` | `analysis/figures/` |

Steps 5 and 6 also run with `--final --epochs n` to train the final models on every non-test
station and predict the 13 test stations. The notebooks (step 8) only read `data/` and
`results/`, so they run without steps 1 to 7.

## Preprocessing steps

`prepare_data.sh` writes each step to `<output>_work/` and deletes this folder at the end. It
copies three reports to the output folder before the deletion.

| Step | Script | Effect | Intermediate output |
|---|---|---|---|
| 1 | `ffill_dataset.py` | Fills SWOT gaps: reach mean before the first overpass, last observation afterwards, 0 for reaches never observed | `_work/ffill/` |
| 2 | `dynamic_swot_filter.py` | Removes SWOT outliers; the threshold depends on the quality flag `reach_q` | `_work/filtered/`, `filtering_report.json` (removal counts) |
| 3 | `kalman.py` | Reconstructs daily `wse`, `width` and `slope` with a causal local-linear-trend Kalman filter (variances pooled over all reaches); adds `h_approx`, the `wse` above the reach minimum | `_work/kalman/`, `params.csv` (variances), `run_metadata.json` |
| 4 | `build_nh_dataset.py` | Adds `days_since_swot` and the target `Q_log = log(1 + Q_cms)`; copies attributes and splits | `processed_data/` (NeuralHydrology layout) |

No step reads the observed discharge except to build the target: the SWOT and ERA5 inputs never
depend on `Q_cms`.
