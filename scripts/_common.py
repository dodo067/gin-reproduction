import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gin.names import MODEL_NAMES  # noqa: E402


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--models", nargs="+", default=["all"], help="model names or 'all'")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--data-root", default="data")
    p.add_argument("--results", default=None, help="results folder (default: $GIN_RESULTS or ./results)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    p.add_argument("--time-budget", type=float, default=None,
                   help="minutes; stop cleanly after the current fold once exceeded (re-run to resume)")
    p.add_argument("--log-every", type=int, default=0, help="print accuracy every N epochs (0 = off)")
    p.add_argument("--smoke", action="store_true", help="tiny run to check that everything works")
    return p


def model_list(arg):
    if arg == ["all"]:
        return list(MODEL_NAMES)
    bad = [m for m in arg if m not in MODEL_NAMES]
    if bad:
        raise SystemExit(f"unknown models {bad}; choose from {MODEL_NAMES}")
    return arg
