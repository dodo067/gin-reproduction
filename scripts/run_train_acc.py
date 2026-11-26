"""Training-set accuracy of every model (Figure 4 of the paper).

Example:
    python scripts/run_train_acc.py --datasets MUTAG PROTEINS IMDB-BINARY REDDIT-BINARY --seeds 0 1 2
"""
import time

from _common import base_parser, model_list

from gin.data import load_tu, canonical_name
from gin.train import result_path, run_train_acc, train_acc_config
from gin.utils import get_device, results_root


def main():
    a = base_parser(__doc__).parse_args()
    device = get_device(a.device)
    root = a.results or results_root()
    deadline = time.time() + 60 * a.time_budget if a.time_budget else None
    experiment = "train_acc_smoke" if a.smoke else "train_acc"
    print(f"device={device} results={root}")
    for ds in a.datasets:
        ds = canonical_name(ds)
        graphs, nf, nc = load_tu(ds, a.data_root)
        cfg = train_acc_config(ds, epochs=3 if a.smoke else a.epochs, hidden=a.hidden,
                               batch_size=a.batch_size, dropout=a.dropout)
        print(f"== {ds}: {len(graphs)} graphs, config={cfg}")
        for m in model_list(a.models):
            for s in a.seeds:
                if deadline is not None and time.time() > deadline:
                    print("Stopped because of the time budget. Run the same command again to continue.")
                    return
                run_train_acc(ds, m, s, graphs, nf, nc, cfg, result_path(root, experiment, ds, m, s),
                              device, log_every=a.log_every)
    print("ALL DONE")


if __name__ == "__main__":
    main()
