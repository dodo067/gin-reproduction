"""Dataset loading for the TU graph-classification benchmarks used in the paper.

Node features follow Section 7 of the paper:
  * bioinformatics datasets (MUTAG, PTC_MR, PROTEINS, NCI1): one-hot categorical node labels
    (already provided by PyTorch Geometric's TUDataset);
  * REDDIT datasets: the same constant feature for every node (so the graph structure is the only
    source of information);
  * other social datasets (IMDB-BINARY, IMDB-MULTI, COLLAB): one-hot encoding of the node degree.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

BIO = {"MUTAG", "PTC_MR", "PROTEINS", "NCI1"}
SOCIAL = {"IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY", "REDDIT-MULTI-5K", "COLLAB"}

# Paper's dataset abbreviations -> PyG names
ALIASES = {
    "PTC": "PTC_MR",
    "IMDB-B": "IMDB-BINARY",
    "IMDB-M": "IMDB-MULTI",
    "RDT-B": "REDDIT-BINARY",
    "RDT-M5K": "REDDIT-MULTI-5K",
}


def canonical_name(name: str) -> str:
    return ALIASES.get(name, name)


def default_readout(name: str) -> str:
    """Sum readout on bioinformatics data, mean readout on social data (paper, Section 7)."""
    return "sum" if canonical_name(name) in BIO else "mean"


def load_tu(name: str, root: str = "data"):
    """Return (list_of_Data, num_features, num_classes) with the paper's node features."""
    from torch_geometric.datasets import TUDataset
    from torch_geometric.utils import degree

    name = canonical_name(name)
    ds = TUDataset(os.path.join(root, "TU"), name=name)
    graphs = [ds[i] for i in range(len(ds))]

    if name.startswith("REDDIT"):
        for g in graphs:
            g.x = torch.ones(g.num_nodes, 1)
    elif name in SOCIAL or ds.num_node_features == 0:
        degs = [degree(g.edge_index[0], g.num_nodes, dtype=torch.long) for g in graphs]
        max_deg = int(max(int(d.max()) if d.numel() else 0 for d in degs))
        for g, d in zip(graphs, degs):
            g.x = F.one_hot(d, num_classes=max_deg + 1).float()
    else:
        for g in graphs:
            g.x = g.x.float()

    num_features = graphs[0].x.size(1)
    num_classes = int(ds.num_classes)
    return graphs, num_features, num_classes


def labels_of(graphs) -> np.ndarray:
    return np.array([int(g.y.view(-1)[0]) for g in graphs])


def dataset_stats(graphs) -> dict:
    n = np.array([g.num_nodes for g in graphs])
    e = np.array([g.edge_index.size(1) // 2 for g in graphs])
    y = labels_of(graphs)
    return {
        "graphs": len(graphs),
        "classes": int(y.max() + 1),
        "avg_nodes": float(n.mean()),
        "avg_edges": float(e.mean()),
        "majority_class_acc": float(np.bincount(y).max() / len(y)),
    }


def to_numpy_graphs(graphs):
    """Convert to (list of adjacency lists, list of initial node colours, labels) for WL code.

    The initial colour of a node is the index of its (one-hot) feature vector, or a hash of the
    feature vector if it is not one-hot.
    """
    adj_lists, colours = [], []
    for g in graphs:
        n = g.num_nodes
        nbrs = [[] for _ in range(n)]
        ei = g.edge_index.numpy()
        for s, t in zip(ei[0], ei[1]):
            nbrs[int(t)].append(int(s))
        adj_lists.append(nbrs)
        x = g.x.numpy()
        if x.shape[1] == 1:
            colours.append([0] * n)
        else:
            colours.append([tuple(np.nonzero(row)[0].tolist()) for row in x])
    return adj_lists, colours, labels_of(graphs)
