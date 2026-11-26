"""10-fold cross-validation (Table 1 of the paper).

Example:
    python scripts/run_cv.py --datasets MUTAG PTC_MR --models all --seeds 0 1 2
"""
import time

from _common import base_parser, model_list

from gin.data import load_tu, canonical_name
from gin.train import cv_config, result_path, run_cv
from gin.utils import get_device, results_root


def main():
    p = base_parser(__doc__)
    p.add_argument("--folds", nargs="+", type=int, default=None, help="only run these fold indices")
    a = p.parse_args()
    device = get_device(a.device)
    root = a.results or results_root()
    deadline = time.time() + 60 * a.time_budget if a.time_budget else None
    experiment = "cv_smoke" if a.smoke else "cv"
    print(f"device={device} results={root}")
    complete = True
    for ds in a.datasets:
        ds = canonical_name(ds)
        graphs, nf, nc = load_tu(ds, a.data_root)
        cfg = cv_config(ds, epochs=3 if a.smoke else a.epochs, hidden=a.hidden,
                        batch_size=a.batch_size, dropout=a.dropout)
        folds = [0, 1] if a.smoke else a.folds
        print(f"== {ds}: {len(graphs)} graphs, {nf} features, {nc} classes, config={cfg}")
        for m in model_list(a.models):
            for s in a.seeds:
                _, done = run_cv(ds, m, s, graphs, nf, nc, cfg, result_path(root, experiment, ds, m, s),
                                 device, folds_to_run=folds, deadline=deadline, log_every=a.log_every)
                complete &= done
                if not done:
                    print("Stopped because of the time budget. Run the same command again to continue.")
                    return
    print("ALL DONE" if complete else "")


if __name__ == "__main__":
    main()
