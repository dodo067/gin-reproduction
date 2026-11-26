"""GNN models used in the reproduction of Xu et al., "How Powerful are Graph Neural Networks?" (ICLR 2019).

All neighbourhood aggregations are written with plain PyTorch scatter operations so that the
code mirrors the equations in the paper one-to-one (PyTorch Geometric is only used for loading
data and batching graphs).

Notation: x is the [num_nodes, d] node-feature matrix of a mini-batch of graphs, edge_index is a
[2, num_edges] tensor with (source, target) pairs (TU datasets store every undirected edge in
both directions), batch maps every node to its graph id.

Model variants (Section 7 / Table 1 of the paper):

    name           aggregation over neighbourhood                      update
    GIN-0          (1 + 0) * h_v + sum_{u in N(v)} h_u                 2-layer MLP
    GIN-eps        (1 + eps_k) * h_v + sum_{u in N(v)} h_u, eps learnt 2-layer MLP
    SUM-1-LAYER    sum over N(v) and v                                 single linear layer + ReLU
    MEAN-MLP       mean over N(v) and v                                2-layer MLP
    MEAN-1-LAYER   mean over N(v) and v   (~ GCN)                      single linear layer + ReLU
    MAX-MLP        element-wise max over N(v) and v                    2-layer MLP
    MAX-1-LAYER    element-wise max over N(v) and v (~ GraphSAGE-pool) single linear layer + ReLU

Graph readout (Eq. 4.2): READOUT is applied to the node embeddings of every layer k = 0..K and a
linear classifier is applied to each; the class scores are summed over layers, which is the same
as a linear classifier on CONCAT_k READOUT({h_v^(k)}) (this is how the authors' code does it).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .names import MODEL_NAMES  # noqa: F401

# (aggregator, uses_mlp, learn_eps)
MODEL_SPECS = {
    "GIN-0": ("gin", True, False),
    "GIN-eps": ("gin", True, True),
    "SUM-1-LAYER": ("sum", False, False),
    "MEAN-MLP": ("mean", True, False),
    "MEAN-1-LAYER": ("mean", False, False),
    "MAX-MLP": ("max", True, False),
    "MAX-1-LAYER": ("max", False, False),
}


# --------------------------------------------------------------------------------------------
# Aggregation functions (the object the paper's theory is about)
# --------------------------------------------------------------------------------------------
def neighbour_sum(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """sum_{u in N(v)} x_u for every node v."""
    src, dst = edge_index
    out = torch.zeros_like(x)
    out.index_add_(0, dst, x[src])
    return out


def node_degree(edge_index: torch.Tensor, num_nodes: int, dtype, device) -> torch.Tensor:
    deg = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg.index_add_(0, edge_index[1], torch.ones(edge_index.size(1), dtype=dtype, device=device))
    return deg


def aggregate(x: torch.Tensor, edge_index: torch.Tensor, kind: str, eps: torch.Tensor | None = None,
              include_self: bool = True) -> torch.Tensor:
    """Aggregate the multiset of neighbour features.

    kind = "gin"  : (1 + eps) x_v + sum_{u in N(v)} x_u          (Eq. 4.1)
    kind = "sum"  : sum over N(v) (and v if include_self)
    kind = "mean" : mean over N(v) (and v if include_self)        (Corollary 8: sees the distribution)
    kind = "max"  : element-wise max over N(v) (and v)            (Corollary 9: sees the underlying set)
    """
    if kind == "gin":
        e = 0.0 if eps is None else eps
        return (1.0 + e) * x + neighbour_sum(x, edge_index)
    if kind == "sum":
        s = neighbour_sum(x, edge_index)
        return s + x if include_self else s
    if kind == "mean":
        s = neighbour_sum(x, edge_index)
        deg = node_degree(edge_index, x.size(0), x.dtype, x.device)
        if include_self:
            return (s + x) / (deg + 1.0).unsqueeze(-1)
        return s / deg.clamp(min=1.0).unsqueeze(-1)
    if kind == "max":
        src, dst = edge_index
        index = dst.unsqueeze(-1).expand(-1, x.size(1))
        if include_self:
            out = x.clone()
            return out.scatter_reduce(0, index, x[src], reduce="amax", include_self=True)
        # Without self: start from -inf, nodes without neighbours become 0.
        out = torch.full_like(x, float("-inf"))
        out = out.scatter_reduce(0, index, x[src], reduce="amax", include_self=True)
        return torch.where(torch.isinf(out), torch.zeros_like(out), out)
    raise ValueError(f"unknown aggregation {kind}")


def graph_readout(h: torch.Tensor, batch: torch.Tensor, num_graphs: int, kind: str) -> torch.Tensor:
    """READOUT over the nodes of every graph: 'sum' or 'mean'."""
    out = torch.zeros(num_graphs, h.size(1), dtype=h.dtype, device=h.device)
    out.index_add_(0, batch, h)
    if kind == "sum":
        return out
    if kind == "mean":
        counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(h.dtype)
        return out / counts.unsqueeze(-1)
    raise ValueError(f"unknown readout {kind}")


# --------------------------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------------------------
class MLP(nn.Module):
    """2-layer MLP: Linear -> BatchNorm -> ReLU -> Linear (as in the authors' implementation)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.lin2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.lin2(F.relu(self.bn(self.lin1(x))))


class GNNLayer(nn.Module):
    """One message-passing layer followed by BatchNorm and ReLU."""

    def __init__(self, in_dim: int, hidden: int, aggregator: str, use_mlp: bool, learn_eps: bool):
        super().__init__()
        self.aggregator = aggregator
        self.learn_eps = learn_eps
        if learn_eps:
            self.eps = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("eps", None)
        self.update = MLP(in_dim, hidden, hidden) if use_mlp else nn.Linear(in_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden)

    def forward(self, x, edge_index):
        a = aggregate(x, edge_index, self.aggregator, self.eps)
        return F.relu(self.bn(self.update(a)))


class GraphClassifier(nn.Module):
    """K message-passing layers + per-layer readout and linear prediction (Eq. 4.2).

    num_layers counts the input layer like the paper ("5 GNN layers including the input layer"),
    i.e. num_layers = 5 means K = 4 message-passing iterations and 5 readouts (k = 0..4).
    """

    def __init__(self, model_name: str, in_dim: int, hidden: int, num_classes: int,
                 num_layers: int = 5, readout: str = "sum", dropout: float = 0.5):
        super().__init__()
        aggregator, use_mlp, learn_eps = MODEL_SPECS[model_name]
        self.model_name = model_name
        self.readout = readout
        self.dropout = dropout
        self.layers = nn.ModuleList()
        dims = [in_dim] + [hidden] * (num_layers - 1)
        for k in range(num_layers - 1):
            self.layers.append(GNNLayer(dims[k], hidden, aggregator, use_mlp, learn_eps))
        self.predictors = nn.ModuleList([nn.Linear(d, num_classes) for d in dims])

    def forward(self, x, edge_index, batch, num_graphs):
        hs = [x]
        h = x
        for layer in self.layers:
            h = layer(h, edge_index)
            hs.append(h)
        score = 0.0
        for h_k, lin in zip(hs, self.predictors):
            pooled = graph_readout(h_k, batch, num_graphs, self.readout)
            score = score + F.dropout(lin(pooled), self.dropout, training=self.training)
        return score

    def eps_values(self):
        return [float(l.eps.item()) for l in self.layers if l.eps is not None]


class AggregatorProbe(nn.Module):
    """Single aggregation step used in the synthetic multiset experiment (Figure 3 of the paper).

    Embeds the *centre* node of every graph as MLP(AGG_{u in N(v)} x_u) (neighbours only, no
    self term) and classifies it. Mean and max aggregation provably map some different
    neighbourhood multisets to the same vector, so they cannot fit some labelings.
    """

    def __init__(self, aggregator: str, in_dim: int, hidden: int, num_classes: int):
        super().__init__()
        self.aggregator = aggregator
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, num_classes))

    def forward(self, x, edge_index, centre_index):
        a = aggregate(x, edge_index, self.aggregator, include_self=False)
        return self.mlp(a[centre_index])
