"""CPU-only analyses: dataset statistics, expressiveness ceilings and the WL subtree kernel.

Example:
    python scripts/run_wl.py --datasets MUTAG PTC_MR PROTEINS IMDB-BINARY IMDB-MULTI REDDIT-BINARY
"""
import argparse
import os

import numpy as np

import _common  # noqa: F401  (sets sys.path)
from gin.data import canonical_name, dataset_stats, default_readout, load_tu, to_numpy_graphs
from gin.train import make_folds
from gin.utils import results_root, save_json, load_json
from gin import wl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--iterations", type=int, default=4, help="message-passing layers K (paper: 4)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--results", default=None)
    p.add_argument("--skip-kernel", action="store_true")
    a = p.parse_args()
    root = a.results or results_root()
    for ds in a.datasets:
        ds = canonical_name(ds)
        out_path = os.path.join(root, "wl", f"{ds}.json")
        res = load_json(out_path, default={}) or {}
        graphs, _, _ = load_tu(ds, a.data_root)
        adj, cols, y = to_numpy_graphs(graphs)
        res["stats"] = dataset_stats(graphs)
        readout = default_readout(ds)
        res["ceilings"] = {"readout": readout, **wl.all_ceilings(adj, cols, y, readout, a.iterations)}
        # Also with the other readout, to separate the effect of aggregation and readout.
        other = "sum" if readout == "mean" else "mean"
        res["ceilings_other_readout"] = {"readout": other, **wl.all_ceilings(adj, cols, y, other, a.iterations)}
        print(f"== {ds} {res['stats']}")
        for agg in wl.AGGREGATORS:
            print(f"   ceiling[{agg:4s}] readout={readout}: {res['ceilings'][agg]['ceiling_acc']:.4f}   "
                  f"readout={other}: {res['ceilings_other_readout'][agg]['ceiling_acc']:.4f}")
        if not a.skip_kernel:
            X = wl.wl_subtree_features(adj, cols, a.iterations)
            K = wl.scaled_kernel(X)
            res["wl_kernel_train_acc"] = wl.wl_kernel_train_accuracy(K, y)
            res["wl_kernel_cv"] = {str(s): wl.wl_kernel_cv(K, y, make_folds(y, s)) for s in a.seeds}
            best = max(np.mean([np.mean(res["wl_kernel_cv"][str(s)][C]) for s in a.seeds]) for C in
                       res["wl_kernel_cv"][str(a.seeds[0])])
            print(f"   WL kernel: train acc (max over C) = {max(res['wl_kernel_train_acc'].values()):.4f}, "
                  f"CV acc (best C) = {best:.4f}")
        save_json(res, out_path)


if __name__ == "__main__":
    main()
