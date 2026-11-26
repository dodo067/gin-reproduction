"""Training loops: 10-fold cross-validation (Table 1) and training-set accuracy (Figure 4).

Both loops write their results after every fold to a JSON file and skip folds that are already
in that file, so a disconnected Colab / Kaggle session can simply be restarted.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

from .data import BIO, canonical_name, default_readout, labels_of
from .models import GraphClassifier
from .utils import load_json, save_json, set_seed

# Fixed hyper-parameters (the paper grid-searches hidden units, batch size and dropout; we fix
# them to one value from the paper's grid to fit the free-GPU budget -- see README / report).
CV_DEFAULTS = {
    "bio": dict(hidden=32, batch_size=128, dropout=0.5, epochs=150),
    "social": dict(hidden=64, batch_size=128, dropout=0.5, epochs=150),
}
CV_OVERRIDES = {
    "NCI1": dict(batch_size=128, epochs=200),
    "REDDIT-BINARY": dict(epochs=150),
    "REDDIT-MULTI-5K": dict(epochs=150),
}
# Figure 4 setting from the paper: 5 layers, 64 hidden units, minibatch 128, dropout 0.5.
TRAIN_ACC_DEFAULTS = dict(hidden=64, batch_size=128, dropout=0.5, epochs=350)
TRAIN_ACC_OVERRIDES = {"REDDIT-BINARY": dict(epochs=200), "REDDIT-MULTI-5K": dict(epochs=200)}

COMMON = dict(num_layers=5, lr=0.01, lr_step=50, lr_gamma=0.5)


def cv_config(dataset: str, **overrides) -> dict:
    name = canonical_name(dataset)
    cfg = dict(COMMON)
    cfg.update(CV_DEFAULTS["bio" if name in BIO else "social"])
    cfg.update(CV_OVERRIDES.get(name, {}))
    cfg["readout"] = default_readout(name)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def train_acc_config(dataset: str, **overrides) -> dict:
    name = canonical_name(dataset)
    cfg = dict(COMMON)
    cfg.update(TRAIN_ACC_DEFAULTS)
    cfg.update(TRAIN_ACC_OVERRIDES.get(name, {}))
    cfg["readout"] = default_readout(name)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def make_folds(labels: np.ndarray, seed: int, n_splits: int = 10):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(labels)), labels)]


def _eval_batches(graphs, device, batch_size=512):
    """Pre-collate evaluation batches once and keep them on the device (saves a lot of time)."""
    from torch_geometric.loader import DataLoader

    return [b.to(device) for b in DataLoader(graphs, batch_size=batch_size, shuffle=False)]


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    correct, total, loss = 0, 0, 0.0
    for b in batches:
        out = model(b.x, b.edge_index, b.batch, b.num_graphs)
        y = b.y.view(-1)
        loss += float(F.cross_entropy(out, y, reduction="sum"))
        correct += int((out.argmax(-1) == y).sum())
        total += int(y.numel())
    return correct / total, loss / total


def train_one_epoch(model, loader, opt, device):
    model.train()
    for b in loader:
        b = b.to(device)
        out = model(b.x, b.edge_index, b.batch, b.num_graphs)
        loss = F.cross_entropy(out, b.y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()


def _build(model_name, num_features, num_classes, cfg, device):
    model = GraphClassifier(model_name, num_features, cfg["hidden"], num_classes,
                            num_layers=cfg["num_layers"], readout=cfg["readout"],
                            dropout=cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg["lr_step"], gamma=cfg["lr_gamma"])
    return model, opt, sched


def fit(model_name, train_graphs, eval_sets, num_features, num_classes, cfg, seed, device, log_every=0):
    """Train one model; eval_sets = {name: graphs}. Returns per-epoch accuracy/loss curves."""
    from torch_geometric.loader import DataLoader

    set_seed(seed)
    model, opt, sched = _build(model_name, num_features, num_classes, cfg, device)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(train_graphs, batch_size=cfg["batch_size"], shuffle=True, generator=gen)
    batches = {k: _eval_batches(v, device) for k, v in eval_sets.items()}
    curves = {f"{k}_{m}": [] for k in eval_sets for m in ("acc", "loss")}
    for epoch in range(cfg["epochs"]):
        train_one_epoch(model, loader, opt, device)
        sched.step()
        for k, bs in batches.items():
            acc, loss = evaluate(model, bs)
            curves[f"{k}_acc"].append(acc)
            curves[f"{k}_loss"].append(loss)
        if log_every and (epoch + 1) % log_every == 0:
            msg = " ".join(f"{k}={v[-1]:.3f}" for k, v in curves.items() if k.endswith("acc"))
            print(f"    epoch {epoch + 1:4d} {msg}", flush=True)
    curves["eps"] = model.eps_values()
    curves["num_params"] = int(sum(p.numel() for p in model.parameters()))
    return curves


def run_cv(dataset, model_name, seed, graphs, num_features, num_classes, cfg, out_path, device,
           folds_to_run=None, deadline=None, log_every=0):
    """10-fold CV with per-epoch test accuracy; resumable at fold granularity."""
    labels = labels_of(graphs)
    folds = make_folds(labels, seed, cfg.get("n_splits", 10))
    res = load_json(out_path, default=None)
    if res is None or res.get("config") != cfg:
        res = {"dataset": dataset, "model": model_name, "seed": seed, "config": cfg, "folds": {}}
    todo = range(len(folds)) if folds_to_run is None else folds_to_run
    for f in todo:
        if str(f) in res["folds"]:
            continue
        if deadline is not None and time.time() > deadline:
            print("  time budget reached, stopping (re-run to resume)")
            return res, False
        tr, te = folds[f]
        t0 = time.time()
        curves = fit(model_name, [graphs[i] for i in tr], {"train": [graphs[i] for i in tr],
                     "test": [graphs[i] for i in te]}, num_features, num_classes, cfg,
                     seed * 100 + f, device, log_every)
        curves["seconds"] = time.time() - t0
        res["folds"][str(f)] = curves
        save_json(res, out_path)
        print(f"  {dataset} {model_name} seed={seed} fold={f}: final test={curves['test_acc'][-1]:.3f} "
              f"best={max(curves['test_acc']):.3f} ({curves['seconds']:.0f}s)", flush=True)
    return res, True


def run_train_acc(dataset, model_name, seed, graphs, num_features, num_classes, cfg, out_path, device,
                  log_every=0):
    """Train on the whole dataset and record training accuracy per epoch (Figure 4)."""
    res = load_json(out_path, default=None)
    if res is not None and res.get("config") == cfg and "curves" in res:
        return res
    t0 = time.time()
    curves = fit(model_name, graphs, {"train": graphs}, num_features, num_classes, cfg, seed, device, log_every)
    curves["seconds"] = time.time() - t0
    res = {"dataset": dataset, "model": model_name, "seed": seed, "config": cfg, "curves": curves}
    save_json(res, out_path)
    print(f"  {dataset} {model_name} seed={seed}: final train acc={curves['train_acc'][-1]:.3f} "
          f"({curves['seconds']:.0f}s)", flush=True)
    return res


def result_path(root, experiment, dataset, model_name, seed):
    return os.path.join(root, experiment, canonical_name(dataset), model_name, f"seed{seed}.json")
