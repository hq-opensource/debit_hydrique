# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
"""GAT-LSTM: per-reach LSTM runoff generation + graph attention flow routing.

The LSTM + GNN routing design is inspired by Mosaffa et al. (2026), "A GNN routing module
is all you need for LSTM Rainfall-Runoff models", Hydrol. Earth Syst. Sci., 30, 2079,
https://doi.org/10.5194/hess-30-2079-2026. Here nodes are SWORD reaches and edge weights
are learned by graph attention from channel geometry instead of being fixed.

1. A shared LSTM encodes each reach's dynamic window (meteorology + SWOT) -> z_i.
2. A static encoder embeds catchment / reach attributes -> s_i.
3. concat(z_i, s_i) -> linear -> node embedding h_i.
4. ``n_hops`` GAT layers route h over the river network. Attention uses a 4-D edge
   attribute vector [length_km, sinuosity, slope_m_per_km, width_m], log-transformed
   and standardised.
5. A linear head predicts discharge on the last day of the window (log1p-transformed
   and standardised); observed discharge is never an input.

The nodes of B days are processed as one disjoint-union graph, so a batch is B
day-graphs sharing all parameters.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv

ATTR_EPS = 1e-3


class StaticEncoder(nn.Module):
    """Linear layer and ReLU that embed the static attributes of each reach."""

    def __init__(self, n_static: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_static, out_dim), nn.ReLU())

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """Embed static attributes (nodes, n_static) into (nodes, out_dim)."""
        return self.net(s)


class EdgeAttrNorm(nn.Module):
    """log then z-score; constants are computed once from the whole graph."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean.clone().float())
        self.register_buffer("std", std.clone().float().clamp(min=1e-6))

    @staticmethod
    def transform(attr: torch.Tensor) -> torch.Tensor:
        """Log-transform edge attributes, clamped at ``ATTR_EPS``."""
        return attr.clamp(min=ATTR_EPS).log()

    def forward(self, attr: torch.Tensor) -> torch.Tensor:
        """Log-transform and standardise edge attributes (edges, n_attr)."""
        return (self.transform(attr) - self.mean) / self.std


def edge_norm_stats(edge_attr: torch.Tensor) -> dict:
    """Normalisation constants for an (E, n_attr) edge-attribute tensor."""
    t = EdgeAttrNorm.transform(edge_attr)
    return {"mean": t.mean(dim=0), "std": t.std(dim=0)}


class GatRouter(nn.Module):
    """Stack of ``n_hops`` graph attention layers that route node embeddings downstream.

    Each layer averages ``heads`` attention heads whose scores also depend on the normalised edge
    attributes.
    """

    # PLR0913: each argument is a hyperparameter of results/cv/<model>/config.yml.
    def __init__(  # noqa: PLR0913
        self,
        dim: int,
        hidden: int,
        n_hops: int,
        norm_stats: dict,
        n_attr: int = 4,
        heads: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.norm = EdgeAttrNorm(**norm_stats)
        self.convs = nn.ModuleList(
            [
                GATConv(
                    dim if k == 0 else hidden,
                    hidden,
                    heads=heads,
                    concat=False,
                    dropout=dropout,
                    edge_dim=n_attr,
                    add_self_loops=True,
                )
                for k in range(n_hops)
            ]
        )
        self.out_dim = hidden if n_hops > 0 else dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """Route node embeddings (nodes, dim) over the graph; returns (nodes, out_dim)."""
        a = self.norm(edge_attr)
        for conv in self.convs:
            x = torch.relu(conv(x, edge_index, edge_attr=a))
        return x


class GatLstm(nn.Module):
    """Per-reach LSTM and static encoder followed by graph attention routing and a linear head.

    The constructor arguments set the layer sizes, dropout rates and number of hops; ``norm_stats`` holds
    the edge-attribute normalisation constants of ``edge_norm_stats``.
    """

    # PLR0913: each argument is a hyperparameter of results/cv/<model>/config.yml.
    def __init__(  # noqa: PLR0913
        self,
        n_dynamic: int,
        n_static: int,
        norm_stats: dict,
        lstm_hidden: int = 512,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.45,
        static_dim: int = 256,
        embed_dim: int = 48,
        gnn_hidden: int = 160,
        n_hops: int = 2,
        gnn_heads: int = 2,
        gnn_dropout: float = 0.26,
        n_attr: int = 4,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_dynamic,
            lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0,
        )
        self.static_enc = StaticEncoder(n_static, static_dim)
        self.combine = nn.Linear(lstm_hidden + static_dim, embed_dim)
        self.router = GatRouter(
            embed_dim,
            gnn_hidden,
            n_hops,
            norm_stats,
            n_attr=n_attr,
            heads=gnn_heads,
            dropout=gnn_dropout,
        )
        self.head = nn.Linear(self.router.out_dim, 1)

    @staticmethod
    def batch_edges(
        edge_index: torch.Tensor, edge_attr: torch.Tensor, n_days: int, n_nodes: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tile one graph into a block-diagonal union of ``n_days`` copies."""
        e = edge_index.shape[1]
        offs = (torch.arange(n_days, device=edge_index.device) * n_nodes).repeat_interleave(e)
        return edge_index.repeat(1, n_days) + offs.unsqueeze(0), edge_attr.repeat(n_days, 1)

    # PLR0913: inputs, graph and batch shape of one disjoint-union batch.
    def forward(  # noqa: PLR0913
        self,
        dyn: torch.Tensor,
        static: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        n_days: int,
        n_nodes: int,
    ) -> torch.Tensor:
        """Dyn (B*N, L, F), static (N, S), edge_index (2, E), edge_attr (E, n_attr) -> (B, N)."""
        z = self.lstm(dyn)[0][:, -1, :]
        s = self.static_enc(static).repeat(n_days, 1)
        h = self.combine(torch.cat([z, s], dim=1))
        ei, ea = self.batch_edges(edge_index, edge_attr, n_days, n_nodes)
        h = self.router(h, ei, ea)
        return self.head(h).squeeze(-1).view(n_days, n_nodes)


# PLR0913: every term of the weighted NSE* loss is a separate tensor.
def nse_loss(  # noqa: PLR0913
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    node_std: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 0.1,
) -> torch.Tensor:
    """Weighted basin-normalised NSE* loss (``nse_w``, Kratzert et al., 2019).

    Squared errors are scaled by 1 / (std_reach + eps)^2 and weighted by ``weight``.

    pred, target, mask, weight: (days, nodes), target = standardised log1p(Q);
    weight = ``augment_factor`` on days >= the reach's 97.5th percentile of Q (training
    period), 1 otherwise; node_std: (nodes,) std of the standardised target of each reach.
    """
    w = torch.where(mask, weight, torch.zeros_like(pred))
    # zero masked entries before squaring so NaN targets cannot propagate NaN gradients
    diff = torch.where(mask, pred - target, torch.zeros_like(pred))
    se = diff * diff / (node_std.unsqueeze(0) + eps) ** 2
    return (w * se).sum() / w.sum()
