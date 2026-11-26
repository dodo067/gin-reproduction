"""Synthetic multiset test of Section 5 / Figure 3 of the paper.

Every graph is a star: a centre node (colour C) connected to leaves of colour A and B. The task is
to classify the centre node from ONE aggregation of its neighbours (no self term):

  task "count"      : neighbours = n x A + n x B (n = 1..10), label = n mod 2.
                      mean -> (1/2, 1/2) for every n, max -> (1, 1) for every n,
                      so mean and max are at chance; sum sees (n, n) and can fit it.
  task "proportion" : neighbours = a x A + b x B (1 <= a, b <= 8, a != b), label = [a > b].
                      max -> (1, 1) always (same underlying set) -> chance;
                      mean sees the proportion a/(a+b) and sum sees (a, b): both can fit it.

This isolates exactly the property the theory is about (Corollaries 8 and 9).
"""
from __future__ import annotations

import torch

COLOURS = {"A": 0, "B": 1, "C": 2}


def star(n_a: int, n_b: int):
    n = 1 + n_a + n_b
    x = torch.zeros(n, 3)
    x[0, COLOURS["C"]] = 1
    x[1:1 + n_a, COLOURS["A"]] = 1
    x[1 + n_a:, COLOURS["B"]] = 1
    leaves = torch.arange(1, n)
    centre = torch.zeros_like(leaves)
    edge_index = torch.cat([torch.stack([leaves, centre]), torch.stack([centre, leaves])], dim=1)
    return x, edge_index


def make_task(task: str):
    if task == "count":
        pairs = [(n, n) for n in range(1, 11)]
        labels = [n % 2 for n in range(1, 11)]
    elif task == "proportion":
        pairs = [(a, b) for a in range(1, 9) for b in range(1, 9) if a != b]
        labels = [int(a > b) for a, b in pairs]
    else:
        raise ValueError(task)
    xs, eis, centres = [], [], []
    offset = 0
    for a, b in pairs:
        x, ei = star(a, b)
        xs.append(x)
        eis.append(ei + offset)
        centres.append(offset)
        offset += x.size(0)
    return (torch.cat(xs), torch.cat(eis, dim=1), torch.tensor(centres), torch.tensor(labels), pairs)


def run_probe(task: str, aggregator: str, seed: int, epochs: int = 1000, hidden: int = 64, lr: float = 0.01):
    """Full-batch training; returns the training-accuracy curve and the final centre embeddings."""
    from .models import AggregatorProbe, aggregate
    from .utils import set_seed

    set_seed(seed)
    x, ei, centres, y, pairs = make_task(task)
    model = AggregatorProbe(aggregator, 3, hidden, 2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve = []
    for _ in range(epochs):
        model.train()
        out = model(x, ei, centres)
        loss = torch.nn.functional.cross_entropy(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float((out.argmax(-1) == y).float().mean()))
    with torch.no_grad():
        agg = aggregate(x, ei, aggregator, include_self=False)[centres]
        n_distinct = int(torch.unique(agg, dim=0).size(0))
        final = float((model(x, ei, centres).argmax(-1) == y).float().mean())
    return {"task": task, "aggregator": aggregator, "seed": seed, "train_acc_curve": curve,
            "final_train_acc": final, "distinct_aggregated_vectors": n_distinct, "num_graphs": len(pairs)}
