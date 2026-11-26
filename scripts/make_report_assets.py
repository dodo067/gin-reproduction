"""Collect all results into tables (Markdown + LaTeX) and figures for the report and the slides.

Reads results/{cv,train_acc,wl,synthetic}; anything missing is skipped. Writes to figures/ and
results/summary/.

Two ways of turning per-epoch test curves into one number per run are reported:
  * "final"  (our main result): accuracy after the last epoch. Nothing is chosen on test data.
  * "paper"  (Xu et al.'s protocol): the single epoch with the best test accuracy averaged over the
             10 folds. This selects the epoch on the test folds and is therefore optimistic; we report
             it only to compare with the paper's numbers.
"""
import argparse
import glob
import json
import os

import numpy as np

import _common  # noqa: F401
from gin.names import MODEL_NAMES
from gin.paper_results import DISPLAY, PAPER_TABLE1, SHORT_DS
from gin.utils import results_root

# Colour = aggregation family, line style = MLP (solid) vs single layer (dashed).
STYLE = {
    "GIN-0": dict(color="#2a78d6", ls="-"),
    "GIN-eps": dict(color="#1baf7a", ls="-"),
    "SUM-1-LAYER": dict(color="#2a78d6", ls="--"),
    "MEAN-MLP": dict(color="#eb6834", ls="-"),
    "MEAN-1-LAYER": dict(color="#eb6834", ls="--"),
    "MAX-MLP": dict(color="#6250d6", ls="-"),
    "MAX-1-LAYER": dict(color="#6250d6", ls="--"),
}
DS_ORDER = ["MUTAG", "PTC_MR", "PROTEINS", "NCI1", "IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY",
            "REDDIT-MULTI-5K", "COLLAB"]


def _load(path):
    with open(path) as f:
        return json.load(f)


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
                         "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
    return plt


# ------------------------------------------------------------------------------------------------
# Cross-validation table
# ------------------------------------------------------------------------------------------------
def summarise_cv(root):
    """Return {dataset: {model: summary}}."""
    out = {}
    for ds_dir in sorted(glob.glob(os.path.join(root, "cv", "*"))):
        ds = os.path.basename(ds_dir)
        for m in MODEL_NAMES:
            runs = []
            for p in sorted(glob.glob(os.path.join(ds_dir, m, "seed*.json"))):
                r = _load(p)
                n_folds = r["config"].get("n_splits", 10)
                if len(r["folds"]) < n_folds:
                    continue  # incomplete run
                test = np.array([r["folds"][str(f)]["test_acc"] for f in range(n_folds)])  # [folds, epochs]
                train = np.array([r["folds"][str(f)]["train_acc"] for f in range(n_folds)])
                mean_curve = test.mean(0)
                best_ep = int(mean_curve.argmax())
                runs.append({
                    "seed": r["seed"],
                    "final": float(test[:, -1].mean()), "final_fold_std": float(test[:, -1].std()),
                    "paper": float(mean_curve[best_ep]), "paper_fold_std": float(test[:, best_ep].std()),
                    "paper_epoch": best_ep + 1,
                    "final_train": float(train[:, -1].mean()),
                    "mean_test_curve": mean_curve.tolist(),
                    "mean_train_curve": train.mean(0).tolist(),
                    "eps": [r["folds"][str(f)].get("eps", []) for f in range(n_folds)],
                    "minutes": sum(r["folds"][str(f)].get("seconds", 0) for f in range(n_folds)) / 60,
                })
            if not runs:
                continue
            agg = lambda k: (100 * float(np.mean([x[k] for x in runs])), 100 * float(np.std([x[k] for x in runs])))
            out.setdefault(ds, {})[m] = {
                "n_seeds": len(runs),
                "final": agg("final"), "paper": agg("paper"), "final_train": agg("final_train"),
                "final_fold_std": 100 * float(np.mean([x["final_fold_std"] for x in runs])),
                "paper_fold_std": 100 * float(np.mean([x["paper_fold_std"] for x in runs])),
                "paper_epochs": [x["paper_epoch"] for x in runs],
                "minutes": float(np.sum([x["minutes"] for x in runs])),
                "runs": runs,
            }
    return out


def wl_cv(root, ds):
    p = os.path.join(root, "wl", f"{ds}.json")
    if not os.path.exists(p):
        return None
    r = _load(p)
    if "wl_kernel_cv" not in r:
        return None
    seeds = list(r["wl_kernel_cv"].keys())
    Cs = list(r["wl_kernel_cv"][seeds[0]].keys())
    # C chosen like the paper (best mean CV accuracy) -- optimistic, reported as such.
    best_C = max(Cs, key=lambda C: np.mean([np.mean(r["wl_kernel_cv"][s][C]) for s in seeds]))
    per_seed = [100 * np.mean(r["wl_kernel_cv"][s][best_C]) for s in seeds]
    return {"C": best_C, "acc": (float(np.mean(per_seed)), float(np.std(per_seed))), "n_seeds": len(seeds)}


def fmt(ms, nd=1):
    return f"{ms[0]:.{nd}f} ± {ms[1]:.{nd}f}"


def write_tables(cv, root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    datasets = [d for d in DS_ORDER if d in cv]
    md = ["| Model | " + " | ".join(SHORT_DS[d] for d in datasets) + " |",
          "|---|" + "---|" * len(datasets)]
    tex_rows = []
    for m in MODEL_NAMES:
        cells, tcells = [], []
        for d in datasets:
            s = cv[d].get(m)
            paper = PAPER_TABLE1.get(m, {}).get(d)
            ptxt = f"{paper[0]:.1f}" if paper else "–"
            if s:
                cells.append(f"{fmt(s['final'])} / {fmt(s['paper'])} (paper {ptxt})")
                tcells.append(f"{s['final'][0]:.1f}$\\pm${s['final'][1]:.1f} & {s['paper'][0]:.1f} & {ptxt}")
            else:
                cells.append("–")
                tcells.append("– & – & " + ptxt)
        md.append(f"| {m} | " + " | ".join(cells) + " |")
        tex_rows.append(DISPLAY[m].replace("–", "--") + " & " + " & ".join(tcells) + r" \\")
    wl_cells, wl_t = [], []
    for d in datasets:
        w = wl_cv(root, d)
        paper = PAPER_TABLE1["WL subtree"].get(d)
        ptxt = f"{paper[0]:.1f}" if paper else "–"
        if w:
            wl_cells.append(f"{fmt(w['acc'])} (paper {ptxt})")
            wl_t.append(f"-- & {w['acc'][0]:.1f} & {ptxt}")
        else:
            wl_cells.append("–")
            wl_t.append("– & – & " + ptxt)
    md.append("| WL subtree kernel | " + " | ".join(wl_cells) + " |")
    tex_rows.append("WL subtree kernel & " + " & ".join(wl_t) + r" \\")
    with open(os.path.join(out_dir, "cv_table.md"), "w") as f:
        f.write("Test accuracy (%). Each cell: final-epoch mean ± std over seeds / paper protocol "
                "(best epoch chosen on test folds) mean ± std over seeds (paper's Table 1 value).\n\n")
        f.write("\n".join(md) + "\n")
    header = " & ".join(rf"\multicolumn{{3}}{{c}}{{{SHORT_DS[d]}}}" for d in datasets)
    sub = " & ".join(["Ours & Ours$^\\dagger$ & Paper"] * len(datasets))
    cmid = " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(datasets)))
    with open(os.path.join(out_dir, "cv_table.tex"), "w") as f:
        f.write("\\begin{tabular}{l" + "ccc" * len(datasets) + "}\n\\toprule\n")
        f.write(f"Model & {header} \\\\\n{cmid}\n & {sub} \\\\\n\\midrule\n")
        f.write("\n".join(tex_rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # Fold-level spread, seeds, and time
    with open(os.path.join(out_dir, "cv_details.md"), "w") as f:
        f.write("| Dataset | Model | seeds | final (seed std) | avg fold std | paper-protocol | chosen epochs "
                "| final train acc | GPU minutes |\n|---|---|---|---|---|---|---|---|---|\n")
        for d in datasets:
            for m, s in cv[d].items():
                f.write(f"| {d} | {m} | {s['n_seeds']} | {fmt(s['final'])} | {s['final_fold_std']:.1f} | "
                        f"{fmt(s['paper'])} | {s['paper_epochs']} | {fmt(s['final_train'])} | {s['minutes']:.0f} |\n")
    print(open(os.path.join(out_dir, "cv_table.md")).read())


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------
def load_train_acc(root):
    out = {}
    for p in glob.glob(os.path.join(root, "train_acc", "*", "*", "seed*.json")):
        r = _load(p)
        out.setdefault(r["dataset"], {}).setdefault(r["model"], []).append(np.array(r["curves"]["train_acc"]))
    return out


def fig_train_acc(root, fig_dir):
    data = load_train_acc(root)
    if not data:
        return
    plt = _mpl()
    datasets = [d for d in DS_ORDER if d in data]
    ncol = 2 if len(datasets) == 4 else min(3, len(datasets))
    nrow = int(np.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.6 * nrow), squeeze=False)
    for ax, d in zip(axes.flat, datasets):
        for m in MODEL_NAMES:
            if m not in data[d]:
                continue
            L = min(len(c) for c in data[d][m])
            arr = 100 * np.stack([c[:L] for c in data[d][m]])
            mu, sd = arr.mean(0), arr.std(0)
            ep = np.arange(1, L + 1)
            ax.plot(ep, mu, lw=1.6, label=DISPLAY[m], **STYLE[m])
            ax.fill_between(ep, mu - sd, mu + sd, color=STYLE[m]["color"], alpha=0.12, lw=0)
        wlp = os.path.join(root, "wl", f"{d}.json")
        if os.path.exists(wlp):
            w = _load(wlp)
            if "wl_kernel_train_acc" in w:
                ax.axhline(100 * max(w["wl_kernel_train_acc"].values()), color="#5f5e5a", ls="-.", lw=1.2,
                           label="WL subtree kernel")
        ax.set_title(SHORT_DS.get(d, d))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training accuracy (%)")
    for ax in list(axes.flat)[len(datasets):]:
        ax.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.16 / nrow + 0.02, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig.savefig(os.path.join(fig_dir, "train_acc.pdf"))
    fig.savefig(os.path.join(fig_dir, "train_acc.png"), dpi=200)
    plt.close(fig)


def table_ceilings(root, out_dir):
    rows = []
    for d in DS_ORDER:
        p = os.path.join(root, "wl", f"{d}.json")
        if not os.path.exists(p):
            continue
        r = _load(p)
        c, o = r["ceilings"], r["ceilings_other_readout"]
        trainacc = {}
        ta = load_train_acc(root).get(d, {})
        for m in MODEL_NAMES:
            if m in ta:
                trainacc[m] = 100 * float(np.mean([x[-1] for x in ta[m]]))
        rows.append((d, r["stats"], c, o, trainacc))
    if not rows:
        return
    with open(os.path.join(out_dir, "ceilings.md"), "w") as f:
        f.write("Upper bound on training accuracy (%) for each class of GNN (colour refinement with that "
                "aggregator, K=4, dataset's readout). In brackets: same bound with the other readout.\n\n")
        f.write("| Dataset | graphs | majority | WL (GIN-ε) | sum+self (GIN-0, Sum-1) | mean | max |\n"
                "|---|---|---|---|---|---|---|\n")
        for d, st, c, o, _ in rows:
            f.write(f"| {d} ({c['readout']} readout) | {st['graphs']} | {100 * st['majority_class_acc']:.1f} | " +
                    " | ".join(f"{100 * c[a]['ceiling_acc']:.1f} ({100 * o[a]['ceiling_acc']:.1f})"
                               for a in ("wl", "sum", "mean", "max")) + " |\n")
    with open(os.path.join(out_dir, "ceilings.tex"), "w") as f:
        f.write("\\begin{tabular}{lrrcccc}\n\\toprule\nDataset & Graphs & Majority & WL & Sum & Mean & Max \\\\\n\\midrule\n")
        for d, st, c, o, _ in rows:
            f.write(f"{SHORT_DS[d]} & {st['graphs']} & {100 * st['majority_class_acc']:.1f} & " +
                    " & ".join(f"{100 * c[a]['ceiling_acc']:.1f}" for a in ("wl", "sum", "mean", "max")) + r" \\" + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(open(os.path.join(out_dir, "ceilings.md")).read())


def fig_synthetic(root, fig_dir):
    p = os.path.join(root, "synthetic", "synthetic.json")
    if not os.path.exists(p):
        return
    runs = _load(p)
    plt = _mpl()
    tasks = ["count", "proportion"]
    aggs = ["sum", "mean", "max"]
    colors = {"sum": "#2a78d6", "mean": "#eb6834", "max": "#6250d6"}
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    w = 0.26
    for j, a in enumerate(aggs):
        vals = [[100 * r["final_train_acc"] for r in runs if r["task"] == t and r["aggregator"] == a] for t in tasks]
        mu = [np.mean(v) for v in vals]
        sd = [np.std(v) for v in vals]
        xs = np.arange(len(tasks)) + (j - 1) * w
        ax.bar(xs, mu, w * 0.92, yerr=sd, color=colors[a], label=a, capsize=2)
        for x, m_ in zip(xs, mu):
            ax.text(x, m_ + 2, f"{m_:.0f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(50, color="#5f5e5a", ls=":", lw=1)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(["count: n·A + n·B,\nlabel = n mod 2", "proportion: a·A + b·B,\nlabel = [a > b]"])
    ax.set_ylabel("Training accuracy (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="x", visible=False)
    ax.legend(title="Aggregator", loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "synthetic.pdf"))
    fig.savefig(os.path.join(fig_dir, "synthetic.png"), dpi=200)
    plt.close(fig)


def fig_protocol(cv, fig_dir):
    """Mean test-accuracy curve over epochs, with final epoch vs paper-selected epoch."""
    if not cv:
        return
    plt = _mpl()
    datasets = [d for d in DS_ORDER if d in cv]
    ncol = min(3, len(datasets))
    nrow = int(np.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.6 * nrow), squeeze=False)
    for ax, d in zip(axes.flat, datasets):
        for m in ("GIN-0", "MEAN-1-LAYER", "MAX-1-LAYER"):
            s = cv[d].get(m)
            if not s:
                continue
            L = min(len(r["mean_test_curve"]) for r in s["runs"])
            arr = 100 * np.stack([r["mean_test_curve"][:L] for r in s["runs"]])
            ax.plot(np.arange(1, L + 1), arr.mean(0), lw=1.4, label=DISPLAY[m], **STYLE[m])
        ax.set_title(SHORT_DS[d])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Test accuracy (%)\n(mean over 10 folds, seeds)")
    for ax in list(axes.flat)[len(datasets):]:
        ax.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08 / nrow + 0.02, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(fig_dir, "test_curves.pdf"))
    fig.savefig(os.path.join(fig_dir, "test_curves.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
# Compact LaTeX tables used in the report
# ------------------------------------------------------------------------------------------------
def write_report_tables(cv, root, out_dir):
    datasets = [d for d in DS_ORDER if d in cv]
    head = " & ".join(SHORT_DS[d] for d in datasets)
    # Table: final-epoch accuracy (main result), best mean per column in bold
    rows = []
    best = {d: max(s["final"][0] for s in cv[d].values()) for d in datasets}
    for m in MODEL_NAMES:
        cells = []
        for d in datasets:
            s = cv[d].get(m)
            if not s:
                cells.append("--")
                continue
            txt = f"{s['final'][0]:.1f} $\\pm$ {s['final'][1]:.1f}"
            if s["n_seeds"] < 3:
                txt += f"$^{{{s['n_seeds']}}}$"
            cells.append(f"\\textbf{{{txt}}}" if abs(s["final"][0] - best[d]) < 1e-9 else txt)
        rows.append(DISPLAY[m].replace("–", "--") + " & " + " & ".join(cells) + r" \\")
    wl_cells = []
    for d in datasets:
        w = wl_cv(root, d)
        wl_cells.append(f"{w['acc'][0]:.1f} $\\pm$ {w['acc'][1]:.1f}$^\\ddagger$" if w else "--")
    rows.append(r"\midrule" + "\n" + "WL subtree kernel & " + " & ".join(wl_cells) + r" \\")
    with open(os.path.join(out_dir, "report_final.tex"), "w") as f:
        f.write("\\begin{tabular}{l" + "c" * len(datasets) + "}\n\\toprule\nModel & " + head + r" \\" +
                "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # Table: paper protocol (ours) vs paper
    rows = []
    for m in MODEL_NAMES:
        cells = []
        for d in datasets:
            s = cv[d].get(m)
            paper = PAPER_TABLE1.get(m, {}).get(d)
            ptxt = f"{paper[0]:.1f}" if paper else "--"
            cells.append((f"{s['paper'][0]:.1f}" if s else "--") + " / " + ptxt)
        rows.append(DISPLAY[m].replace("–", "--") + " & " + " & ".join(cells) + r" \\")
    with open(os.path.join(out_dir, "report_protocol.tex"), "w") as f:
        f.write("\\begin{tabular}{l" + "c" * len(datasets) + "}\n\\toprule\nModel & " + head + r" \\" +
                "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def write_trainacc_table(root, out_dir):
    ta = load_train_acc(root)
    datasets = [d for d in DS_ORDER if d in ta and os.path.exists(os.path.join(root, "wl", f"{d}.json"))]
    if not datasets:
        return
    rows = []
    for d in datasets:
        w = _load(os.path.join(root, "wl", f"{d}.json"))
        c = w["ceilings"]
        ceil = " & ".join(f"{100 * c[a]['ceiling_acc']:.1f}" for a in ("wl", "sum", "mean", "max"))
        acc = []
        for m in ("GIN-0", "GIN-eps", "SUM-1-LAYER", "MEAN-MLP", "MEAN-1-LAYER", "MAX-MLP", "MAX-1-LAYER"):
            v = [100 * x[-1] for x in ta[d].get(m, [])]
            acc.append(f"{np.mean(v):.1f}" if v else "--")
        wlk = f"{100 * max(w['wl_kernel_train_acc'].values()):.1f}" if "wl_kernel_train_acc" in w else "--"
        rows.append(f"{SHORT_DS[d]} & {ceil} & " + " & ".join(acc) + f" & {wlk}" + r" \\")
    with open(os.path.join(out_dir, "report_trainacc.tex"), "w") as f:
        f.write("\\begin{tabular}{l cccc ccccccc c}\n\\toprule\n"
                "& \\multicolumn{4}{c}{Ceiling (Prop.~1)} & \\multicolumn{7}{c}{Final training accuracy} & \\\\\n"
                "\\cmidrule(lr){2-5}\\cmidrule(lr){6-12}\n"
                "Dataset & WL & Sum & Mean & Max & GIN-0 & GIN-$\\epsilon$ & Sum-1 & Mean-MLP & Mean-1 & Max-MLP & Max-1 & WL kernel \\\\\n"
                "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def unpack_bundle(root, repo):
    """The raw results are committed as one archive, results/results_bundle.zip (GitHub's web upload
    takes at most 100 files at a time). Unpack it on first use."""
    import zipfile

    bundle = os.path.join(repo, "results", "results_bundle.zip")
    if os.path.exists(bundle) and not os.path.isdir(os.path.join(root, "cv")):
        with zipfile.ZipFile(bundle) as z:
            z.extractall(root)
        print(f"unpacked {bundle} -> {root}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=None)
    p.add_argument("--figures", default=None)
    a = p.parse_args()
    root = a.results or results_root()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = a.figures or os.path.join(repo, "figures")
    out_dir = os.path.join(root, "summary")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    unpack_bundle(root, repo)
    cv = summarise_cv(root)
    if cv:
        write_tables(cv, root, out_dir)
        write_report_tables(cv, root, out_dir)
        slim = {d: {m: {k: v for k, v in s.items() if k != "runs"} for m, s in ms.items()} for d, ms in cv.items()}
        with open(os.path.join(out_dir, "cv_summary.json"), "w") as f:
            json.dump(slim, f, indent=1)
    table_ceilings(root, out_dir)
    write_trainacc_table(root, out_dir)
    fig_train_acc(root, fig_dir)
    fig_synthetic(root, fig_dir)
    fig_protocol(cv, fig_dir)
    print(f"tables -> {out_dir}\nfigures -> {fig_dir}")


if __name__ == "__main__":
    main()
