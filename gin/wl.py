"""Colour refinement, expressiveness ceilings and the WL subtree kernel.

This module only needs numpy / scipy / scikit-learn, so it runs on CPU.

1. ``refine``: generalised colour refinement. At every iteration a node gets a new colour that is
   an injective hash of what a given *class* of GNN layer can see of its neighbourhood:

     "wl"   : (own colour, multiset of neighbour colours)          -> 1-WL test, GIN-eps   (Thm 3, Cor 6)
     "sum"  : multiset of colours in N(v) + {v}                       -> GIN-0, SUM-1-LAYER
     "mean" : distribution (proportions) of colours in N(v) + {v}     -> MEAN-MLP, MEAN-1-LAYER (Cor 8)
     "max"  : underlying set of colours in N(v) + {v}                 -> MAX-MLP, MAX-1-LAYER  (Cor 9)

   By induction, every GNN of that class gives identical embeddings to two nodes with the same
   colour, at every layer. The same holds for the graph readout: a sum readout only sees the
   multiset of node colours and a mean readout only sees their distribution.

2. ``ceiling_accuracy``: if two graphs get the same signature (readout of the colours at every
   layer k = 0..K) then *every* model of that class gives them the same prediction. Grouping
   graphs by signature, the best possible training accuracy for that class is
   sum_groups (size of majority label in the group) / N. This is an exact upper bound on the
   training accuracy that any model of the class can reach, and the bound for "wl" holds for every
   message-passing GNN (Lemma 2).

3. ``wl_subtree_features`` + ``wl_kernel_*``: the WL subtree kernel (Shervashidze et al., 2011)
   with an SVM, the baseline used in the paper.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import gcd
from functools import reduce

import numpy as np
import scipy.sparse as sp

AGGREGATORS = ("wl", "sum", "mean", "max")

# Which refinement bounds which model
MODEL_TO_REFINEMENT = {
    "GIN-0": "sum",
    "GIN-eps": "wl",
    "SUM-1-LAYER": "sum",
    "MEAN-MLP": "mean",
    "MEAN-1-LAYER": "mean",
    "MAX-MLP": "max",
    "MAX-1-LAYER": "max",
}


def _normalise_counts(counter: Counter) -> tuple:
    """Canonical representation of a distribution: counts divided by their gcd."""
    items = sorted(counter.items())
    g = reduce(gcd, (c for _, c in items))
    return tuple((k, c // g) for k, c in items)


def _multiset(counter: Counter) -> tuple:
    return tuple(sorted(counter.items()))


def _set(counter: Counter) -> tuple:
    return tuple(sorted(counter.keys()))


def refine(adj_lists, init_colours, aggregator: str, iterations: int):
    """Return colours[k][graph][node] for k = 0..iterations (integers, shared across graphs)."""
    if aggregator not in AGGREGATORS:
        raise ValueError(aggregator)
    # Relabel initial colours to integers
    table = {}
    cur = [[table.setdefault(c, len(table)) for c in cols] for cols in init_colours]
    history = [cur]
    for _ in range(iterations):
        table = {}
        new = []
        for nbrs, cols in zip(adj_lists, cur):
            out = []
            for v, nv in enumerate(nbrs):
                if aggregator == "wl":
                    key = (cols[v], _multiset(Counter(cols[u] for u in nv)))
                else:
                    cnt = Counter(cols[u] for u in nv)
                    cnt[cols[v]] += 1
                    if aggregator == "sum":
                        key = _multiset(cnt)
                    elif aggregator == "mean":
                        key = _normalise_counts(cnt)
                    else:
                        key = _set(cnt)
                out.append(table.setdefault(key, len(table)))
            new.append(out)
        cur = new
        history.append(cur)
    return history


def graph_signatures(history, readout: str):
    """Signature of every graph: tuple over layers of READOUT(node colours)."""
    n_graphs = len(history[0])
    sigs = []
    for i in range(n_graphs):
        parts = []
        for k in range(len(history)):
            cnt = Counter(history[k][i])
            parts.append(_multiset(cnt) if readout == "sum" else _normalise_counts(cnt))
        sigs.append(tuple(parts))
    return sigs


def ceiling_accuracy(signatures, labels) -> dict:
    groups = defaultdict(list)
    for s, y in zip(signatures, labels):
        groups[s].append(int(y))
    correct = sum(Counter(ys).most_common(1)[0][1] for ys in groups.values())
    ambiguous = sum(len(ys) for ys in groups.values() if len(set(ys)) > 1)
    return {
        "ceiling_acc": correct / len(labels),
        "num_distinct_signatures": len(groups),
        "num_graphs": len(labels),
        "graphs_in_mixed_label_groups": ambiguous,
    }


def all_ceilings(adj_lists, init_colours, labels, readout: str, iterations: int = 4) -> dict:
    """Ceiling for each refinement type; iterations = number of message-passing layers (K)."""
    res = {}
    for agg in AGGREGATORS:
        hist = refine(adj_lists, init_colours, agg, iterations)
        res[agg] = ceiling_accuracy(graph_signatures(hist, readout), labels)
    return res


# --------------------------------------------------------------------------------------------
# WL subtree kernel
# --------------------------------------------------------------------------------------------
def wl_subtree_features(adj_lists, init_colours, iterations: int = 4) -> sp.csr_matrix:
    """Histogram of WL colours over iterations 0..h (colour ids are disjoint per iteration)."""
    hist = refine(adj_lists, init_colours, "wl", iterations)
    rows, cols, vals = [], [], []
    offset = 0
    for k, colours_k in enumerate(hist):
        n_col = 1 + max(max(c) if c else 0 for c in colours_k)
        for i, c in enumerate(colours_k):
            for col, cnt in Counter(c).items():
                rows.append(i)
                cols.append(offset + col)
                vals.append(cnt)
        offset += n_col
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(adj_lists), offset), dtype=np.float64)


def scaled_kernel(X: sp.csr_matrix) -> np.ndarray:
    """Linear kernel on WL histograms (Shervashidze et al.), divided by one global constant for
    numerical stability. A per-graph (cosine) normalisation is NOT used: it would discard the
    number of nodes, i.e. turn the multiset kernel into a distribution kernel."""
    K = (X @ X.T).toarray()
    return K / max(float(np.max(np.diag(K))), 1e-12)


def wl_kernel_train_accuracy(K: np.ndarray, labels, Cs=(1e-3, 1e-2, 1e-1, 1, 10, 100, 1000)) -> dict:
    """Training accuracy of a kernel SVM fit on the whole dataset (as in Figure 4)."""
    from sklearn.svm import SVC

    out = {}
    for C in Cs:
        clf = SVC(kernel="precomputed", C=C)
        clf.fit(K, labels)
        out[str(C)] = float((clf.predict(K) == labels).mean())
    return out


def wl_kernel_cv(K: np.ndarray, labels, folds, Cs=(1e-3, 1e-2, 1e-1, 1, 10, 100, 1000)) -> dict:
    """10-fold CV test accuracy for every C (C is then chosen like the paper: best mean)."""
    from sklearn.svm import SVC

    res = {}
    for C in Cs:
        accs = []
        for tr, te in folds:
            clf = SVC(kernel="precomputed", C=C)
            clf.fit(K[np.ix_(tr, tr)], labels[tr])
            accs.append(float((clf.predict(K[np.ix_(te, tr)]) == labels[te]).mean()))
        res[str(C)] = accs
    return res
