"""Synthetic multiset experiment (Figure 3 of the paper). Runs on CPU in about a minute."""
import argparse
import os

import _common  # noqa: F401
from gin.synthetic import run_probe
from gin.utils import results_root, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--results", default=None)
    a = p.parse_args()
    root = a.results or results_root()
    out = []
    for task in ("count", "proportion"):
        for agg in ("sum", "mean", "max"):
            for s in a.seeds:
                r = run_probe(task, agg, s, epochs=a.epochs)
                out.append(r)
                print(f"{task:10s} {agg:4s} seed={s}: train acc={r['final_train_acc']:.3f}  "
                      f"distinct aggregated vectors={r['distinct_aggregated_vectors']}/{r['num_graphs']}")
    save_json(out, os.path.join(root, "synthetic", "synthetic.json"))


if __name__ == "__main__":
    main()
