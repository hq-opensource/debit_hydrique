# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
r"""Train the GAT-LSTM (models/gat_lstm.py) on one cross-validation fold or as the final model.

Inputs: node arrays (.npz: dynamic (N, T, F), static (N, S), target (N, T), dynamic_feature_names,
static_feature_names, dates) and the river graph (.npz: reach_ids, basin_ids, is_gauged,
flow_edge_index and one flow_edge_<attribute> array per edge attribute), plus data/splits.
Features and edge attributes are taken by name from the config (results/cv/gat<k>h/config.yml).

--fold k : trains on fold_k/train, validates every epoch on fold_k/val and keeps
           the epoch maximising (mean NNSE + median NSE + median KGE) / 3;
           seed = config seed + k.
--final  : trains on every non-test station for --epochs epochs (same learning-rate schedule as in
           cross-validation) and predicts the test stations.
Writes predictions.csv.gz (date, station_id, reach_id, fold, q_sim), model.pt and summary.json;
models/scripts/evaluate.py computes the per-station metrics.

Usage:
    python models/scripts/train_gat.py --config results/cv/gat2h/config.yml \\
        --arrays node_arrays.npz --graph graph.npz --fold 0 --output runs/gat2h_fold0
"""

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import station_metrics  # noqa: E402
from gat_lstm import GatLstm, edge_norm_stats, nse_loss  # noqa: E402

logger = logging.getLogger(__name__)


class NodeMismatchError(ValueError):
    """The node arrays and the river graph list different reaches."""

    def __init__(self) -> None:
        super().__init__("arrays and graph nodes differ")


EDGE_KEYS = {
    "length_km": "flow_edge_length_km",
    "sinuosity": "flow_edge_sinuosity",
    "slope_m_per_km": "flow_edge_slope",
    "width_m": "flow_edge_width",
    "inv_dist": "flow_edge_inv_dist",
}


class GraphData:
    """Scaled inputs, log1p-standardised target, high-flow weights and graph of one run."""

    def __init__(
        self,
        arrays: Path,
        graph: Path,
        cfg: dict,
        train_ids: list[str],
        eval_ids: list[str],
    ) -> None:
        z = np.load(arrays)
        g = np.load(graph)
        if not np.array_equal(z["reach_ids"], g["reach_ids"]):
            raise NodeMismatchError
        dyn_names = [str(s) for s in z["dynamic_feature_names"]]
        st_names = [str(s) for s in z["static_feature_names"]]
        dyn_idx = [dyn_names.index(f) for f in cfg["dynamic_features"]]
        st_idx = [st_names.index(f) for f in cfg["static_features"]]
        dynamic = z["dynamic"][:, :, dyn_idx].astype(np.float32)
        static = z["static"][:, st_idx].astype(np.float32)
        self.target = z["target"].astype(np.float32)
        self.dates = pd.DatetimeIndex(z["dates"])
        self.reach_ids = g["reach_ids"].astype(np.int64)
        self.basin_ids = np.array([str(b) for b in g["basin_ids"]])
        node = {b: i for i, b in enumerate(self.basin_ids) if g["is_gauged"][i]}
        self.train = np.array([node[b] for b in train_ids])
        self.eval = np.array([node[b] for b in eval_ids])
        self.n_nodes, n_times, n_dyn = dynamic.shape
        self.seq_length = int(cfg["seq_length"])
        self.days = np.arange(self.seq_length - 1, n_times)

        block = dynamic[:, self.days].reshape(-1, n_dyn)
        std = block.std(0)
        std[std < 1e-6] = 1.0
        self.dynamic = ((dynamic - block.mean(0)) / std).astype(np.float32)
        self.static = torch.from_numpy((static - static.mean(0)) / (static.std(0) + 1e-6))

        logq = np.log1p(np.clip(self.target, 0.0, None))
        fit = logq[self.train][:, self.days]
        fit = fit[np.isfinite(fit)]
        self.mu, self.sigma = float(fit.mean()), float(max(fit.std(), 1e-6))
        self.target_n = ((logq - self.mu) / self.sigma).astype(np.float32)

        self.weight = np.ones_like(self.target)
        for n in self.train:
            q = self.target[n, self.days]
            q = q[np.isfinite(q)]
            if q.size >= 20:
                high = self.target[n] >= np.quantile(q, cfg["augment_quantile"])
                self.weight[n, high] = cfg["augment_factor"]
        self.node_std = np.ones(self.n_nodes, np.float32)
        for n in range(self.n_nodes):
            y = self.target_n[n, self.days]
            y = y[np.isfinite(y)]
            if y.size >= 2 and y.std() > 1e-6:
                self.node_std[n] = y.std()

        self.edge_index = torch.as_tensor(g["flow_edge_index"], dtype=torch.long)
        attrs = [g[EDGE_KEYS[a]] for a in cfg["edge_attributes"]]
        self.edge_attr = torch.as_tensor(np.stack(attrs, axis=1), dtype=torch.float32)

    def window(self, days: np.ndarray) -> torch.Tensor:
        """(B,) days -> (B*N, L, F) input windows ending on each day."""
        seq_len = self.seq_length
        w = np.stack([self.dynamic[:, t - seq_len + 1 : t + 1] for t in days])
        return torch.from_numpy(w.reshape(len(days) * self.n_nodes, seq_len, -1))

    def inverse(self, y: np.ndarray) -> np.ndarray:
        """Convert standardised log1p predictions back to discharge (m3/s)."""
        return np.expm1(y * self.sigma + self.mu)


def build_scheduler(opt: torch.optim.Optimizer, cfg: dict) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warm-up then cosine decay to lr_min, built for cfg['epochs']."""
    epochs = int(cfg["epochs"])
    frac = float(cfg.get("warmup_frac", 0.0))
    warmup = max(1, round(frac * epochs)) if frac > 0 else int(cfg.get("warmup_epochs", 0))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs - warmup), eta_min=float(cfg["lr_min"])
    )
    if warmup == 0:
        return cosine
    start = float(cfg.get("warmup_start_factor", 0.1))
    linear = torch.optim.lr_scheduler.LinearLR(opt, start_factor=start, total_iters=warmup)
    return torch.optim.lr_scheduler.SequentialLR(opt, [linear, cosine], milestones=[warmup])


@torch.no_grad()
def predict(model: GatLstm, data: GraphData, batch_size: int, device: torch.device) -> np.ndarray:
    """Daily discharge (m3/s) of the evaluation nodes, NaN before the first full window."""
    model.eval()
    sim = np.full((len(data.eval), len(data.dates)), np.nan, np.float32)
    ei, ea, static = data.edge_index.to(device), data.edge_attr.to(device), data.static.to(device)
    for i in range(0, len(data.days), batch_size):
        days = data.days[i : i + batch_size]
        out = model(data.window(days).to(device), static, ei, ea, len(days), data.n_nodes)
        sim[:, days] = data.inverse(out[:, data.eval].cpu().numpy()).T
    return sim


def criterion(data: GraphData, sim: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Model-selection score: (mean NNSE + median NSE + median KGE) / 3 over the evaluation nodes.

    Returns:
        The score and the per-station metrics.
    """
    rows = [
        {"station_id": data.basin_ids[n], **m}
        for n, s in zip(data.eval, sim, strict=True)
        if (m := station_metrics(data.target[n], s)) is not None
    ]
    df = pd.DataFrame(rows)
    return float((df.nnse.mean() + df.nse.median() + df.kge.median()) / 3), df


# PLR0913: model, data, optimiser, configuration, RNG and device of the run.
def train_epoch(  # noqa: PLR0913
    model: GatLstm,
    data: GraphData,
    opt: torch.optim.Optimizer,
    cfg: dict,
    rng: np.random.Generator,
    device: torch.device,
) -> float:
    """Train the model for one epoch on shuffled day batches; returns the mean loss."""
    model.train()
    batch_size = int(cfg["batch_size"])
    ei, ea, static = data.edge_index.to(device), data.edge_attr.to(device), data.static.to(device)
    node_std = torch.from_numpy(data.node_std[data.train]).to(device)
    order = rng.permutation(data.days)
    losses = []
    for i in range(0, len(order), batch_size):
        days = order[i : i + batch_size]
        mask = np.isfinite(data.target[data.train][:, days].T)
        if not mask.any():
            continue
        y = torch.from_numpy(data.target_n[data.train][:, days].T).to(device)
        w = torch.from_numpy(data.weight[data.train][:, days].T).to(device)
        pred = model(data.window(days).to(device), static, ei, ea, len(days), data.n_nodes)
        loss = nse_loss(
            pred[:, data.train],
            y,
            torch.from_numpy(mask).to(device),
            node_std,
            w,
            float(cfg["nse_loss_eps"]),
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        opt.step()
        losses.append(float(loss))
    return float(np.mean(losses))


# PLR0915: sequential training script kept as published.
def main() -> None:  # noqa: PLR0915
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--arrays", type=Path, required=True)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", type=int, choices=range(5))
    mode.add_argument("--final", action="store_true")
    p.add_argument("--epochs", type=int, default=None, help="Number of epochs of the final model.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.final and args.epochs is None:
        p.error("--final requires --epochs")

    cfg = yaml.safe_load(args.config.read_text())

    def read(name: str) -> list[str]:
        return (args.splits / name).read_text().split()

    if args.final:
        train_ids = sorted(set(read("fold_0/train_basins.txt")) | set(read("fold_0/val_basins.txt")))
        eval_ids, seed, n_epochs, fold = read("test_basins.txt"), int(cfg["seed"]), args.epochs, -1
    else:
        train_ids = read(f"fold_{args.fold}/train_basins.txt")
        eval_ids = read(f"fold_{args.fold}/val_basins.txt")
        seed, n_epochs, fold = int(cfg["seed"]) + args.fold, int(cfg["epochs"]), args.fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    data = GraphData(args.arrays, args.graph, cfg, train_ids, eval_ids)
    model = GatLstm(
        len(cfg["dynamic_features"]),
        len(cfg["static_features"]),
        edge_norm_stats(data.edge_attr),
        lstm_hidden=cfg["lstm_hidden"],
        lstm_layers=cfg["lstm_layers"],
        lstm_dropout=cfg["lstm_dropout"],
        static_dim=cfg["static_dim"],
        embed_dim=cfg["embed_dim"],
        gnn_hidden=cfg["gnn_hidden"],
        n_hops=cfg["n_hops"],
        gnn_heads=cfg["gnn_heads"],
        gnn_dropout=cfg["gnn_dropout"],
        n_attr=data.edge_attr.shape[1],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = build_scheduler(opt, cfg)

    best: dict[str, Any] = {"epoch": None, "criterion": None, "sim": None, "state": None}
    for epoch in range(1, n_epochs + 1):
        loss = train_epoch(model, data, opt, cfg, rng, device)
        scheduler.step()
        msg = f"epoch {epoch:3d} | loss {loss:.4f}"
        if not args.final:
            sim = predict(model, data, int(cfg["batch_size"]), device)
            crit, metrics = criterion(data, sim)
            msg += f" | criterion {crit:.4f} | median NSE {metrics.nse.median():.3f}"
            if best["criterion"] is None or crit > best["criterion"]:
                best = {
                    "epoch": epoch,
                    "criterion": crit,
                    "sim": sim,
                    "state": copy.deepcopy(model.state_dict()),
                }
        logger.info(msg)
    if args.final:
        sim = predict(model, data, int(cfg["batch_size"]), device)
        best = {"epoch": n_epochs, "criterion": None, "sim": sim, "state": model.state_dict()}

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], args.output / "model.pt")
    pred = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": data.dates.strftime("%Y-%m-%d"),
                    "station_id": data.basin_ids[n],
                    "reach_id": data.reach_ids[n],
                    "fold": fold,
                    "q_sim": s,
                }
            )
            for n, s in zip(data.eval, best["sim"], strict=True)
        ]
    ).dropna(subset=["q_sim"])
    pred.to_csv(args.output / "predictions.csv.gz", index=False, float_format="%.4f")
    summary = {
        "mode": "final" if args.final else f"fold_{args.fold}",
        "seed": seed,
        "best_epoch": best["epoch"],
        "criterion": best["criterion"],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
