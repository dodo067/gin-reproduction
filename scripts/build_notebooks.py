"""Generates the notebooks in notebooks/ (kept as code so they stay consistent)."""
import json
import os

SETUP = r'''# --- Setup: works on Google Colab, Kaggle and locally -------------------------------------
import os, sys, subprocess
REPO_URL = "https://github.com/dodo067/gin-reproduction.git"
IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = os.path.exists("/kaggle/working")

if os.path.exists("../gin") and os.path.exists("../scripts"):      # running inside the repo
    os.chdir("..")
elif not (os.path.exists("gin") and os.path.exists("scripts")):
    base = "/kaggle/working" if IN_KAGGLE else "/content" if IN_COLAB else os.getcwd()
    repo = os.path.join(base, "gin-reproduction")
    if not os.path.exists(repo):
        subprocess.run(["git", "clone", "-q", REPO_URL, repo], check=True)
    os.chdir(repo)
REPO = os.getcwd()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

# Where results are written. On Colab we use Google Drive so that nothing is lost if the
# session disconnects; every script resumes from what is already there.
if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["GIN_RESULTS"] = "/content/drive/MyDrive/gin_results"
elif IN_KAGGLE:
    os.environ["GIN_RESULTS"] = "/kaggle/working/gin_results"
else:
    os.environ["GIN_RESULTS"] = os.path.join(REPO, "results")
os.makedirs(os.environ["GIN_RESULTS"], exist_ok=True)
import torch
print("repo:", REPO, "| results:", os.environ["GIN_RESULTS"], "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'''

ZIP = r'''# Pack the results so you can download them and commit them to results/ in the GitHub repo.
import shutil
shutil.make_archive(os.path.join(REPO, "%s"), "zip", os.environ["GIN_RESULTS"])
print("download:", os.path.join(REPO, "%s.zip"))'''


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def nb(cells, gpu):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"] = {"provenance": []}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def setup_cells(gpu, use_drive=True):
    hint = ("**Runtime → Change runtime type → T4 GPU** on Colab, or **Accelerator: GPU** on Kaggle "
            "(Kaggle also needs *Internet: on* in the notebook settings)." if gpu else
            "No GPU needed for this notebook.")
    return [md(f"### Setup\n{hint}"), code(f"USE_DRIVE = {use_drive}  # Colab only: keep results on Google Drive\n" + SETUP)]


NOTEBOOKS = {}

NOTEBOOKS["00_setup_and_tests.ipynb"] = nb([
    md("""
# 00 · Setup and tests
Runs the unit tests (aggregation functions, readouts, permutation invariance, the theoretical
limits of mean/max on small graphs) and a 1-minute smoke run of the full training pipeline.
**Time:** ~3 minutes."""),
    *setup_cells(gpu=True, use_drive=False),
    code("!python -m pytest tests -q"),
    code("!python scripts/run_cv.py --datasets MUTAG --models GIN-0 MEAN-1-LAYER MAX-1-LAYER --seeds 0 --smoke"),
    code("!python scripts/run_train_acc.py --datasets MUTAG --models GIN-eps --seeds 0 --smoke"),
], gpu=True)

NOTEBOOKS["01_synthetic_and_wl.ipynb"] = nb([
    md("""
# 01 · Synthetic multiset test, expressiveness ceilings and WL kernel (CPU)
* **Synthetic test (Figure 3 of the paper):** one aggregation step on star graphs. `count` needs the
  number of neighbours (mean and max cannot see it), `proportion` needs the ratio of colours (max
  cannot see it).
* **Ceilings:** colour refinement with the information each aggregator can keep gives the *highest
  training accuracy any GNN of that class can reach* on each dataset.
* **WL subtree kernel + SVM:** the paper's baseline (training accuracy and 10-fold CV).

**Time:** ~10–20 minutes on CPU (REDDIT-BINARY is the slowest)."""),
    *setup_cells(gpu=False),
    code("!python scripts/run_synthetic.py --seeds 0 1 2"),
    code("!python scripts/run_wl.py --datasets MUTAG PTC_MR PROTEINS IMDB-BINARY IMDB-MULTI"),
    md("REDDIT-BINARY (2000 graphs, ~430 nodes each) takes longer; NCI1 is optional."),
    code("!python scripts/run_wl.py --datasets REDDIT-BINARY"),
    code(ZIP % ("results_01", "results_01")),
], gpu=False)

NOTEBOOKS["02_train_accuracy.ipynb"] = nb([
    md("""
# 02 · Training-set accuracy (Figure 4 of the paper)
Every model is trained on the **whole** dataset with the paper's fixed setting (5 layers, 64 hidden
units, batch 128, dropout 0.5, Adam lr 0.01 halved every 50 epochs) and we record training accuracy
after every epoch. The claim: GIN-0/GIN-ε fit the training data almost perfectly, close to the WL
kernel, and the mean/max variants fit noticeably worse.

**Time (T4 GPU, approx.):** MUTAG/PROTEINS/IMDB-B a few minutes per model and seed; REDDIT-B is the
most expensive. Every finished run is saved; re-running skips it."""),
    *setup_cells(gpu=True),
    code("!python scripts/run_train_acc.py --datasets MUTAG PROTEINS IMDB-BINARY --seeds 0 1 2"),
    code("!python scripts/run_train_acc.py --datasets REDDIT-BINARY --seeds 0 1 2"),
    code(ZIP % ("results_02", "results_02")),
], gpu=True)

for fname, title, dsets, note in [
    ("03_cv_bio.ipynb", "Bioinformatics datasets", "MUTAG PTC_MR PROTEINS",
     "hidden 32, batch 128, dropout 0.5, 150 epochs, sum readout"),
    ("04_cv_social.ipynb", "Social datasets", "IMDB-BINARY IMDB-MULTI",
     "hidden 64, batch 128, dropout 0.5, 150 epochs, mean readout, one-hot degree features"),
]:
    cells = [md(f"""
# {fname[:2]} · 10-fold cross-validation — {title} (Table 1 of the paper)
Settings: {note}; 5 layers; Adam lr 0.01 halved every 50 epochs; 3 seeds (the seed changes the fold
split, the initialisation and the batch order).

Test accuracy is recorded after every epoch. Our **main number is the final-epoch accuracy** (nothing
is selected on test data). The paper's protocol (best epoch averaged over folds) is computed from the
same curves in notebook 06, for comparison only.

Results are saved after every fold; if the session dies, run the notebook again and it continues."""),
             *setup_cells(gpu=True)]
    for d in dsets.split():
        cells.append(code(f"!python scripts/run_cv.py --datasets {d} --models all --seeds 0 1 2"))
    cells.append(code(ZIP % (fname[:5], fname[:5])))
    NOTEBOOKS[fname] = nb(cells, gpu=True)

NOTEBOOKS["05_cv_reddit_optional.ipynb"] = nb([
    md("""
# 05 · 10-fold CV on REDDIT-BINARY
The most striking row of Table 1: with constant node features, mean and max models stay at 50%
(chance) while GIN reaches ~92%. REDDIT graphs are large (~430 nodes), so to fit the free-GPU budget
we run the three models that carry the claim: GIN-0 for 150 epochs, and Mean-1-layer (= GCN) and
Max-1-layer (= GraphSAGE) for 50 epochs, since their output is provably the same for every graph.
The last cell runs the remaining models if GPU time is left."""),
    *setup_cells(gpu=True),
    code("!python scripts/run_cv.py --datasets REDDIT-BINARY --models GIN-0 --epochs 150 --seeds 0 1 2"),
    code("!python scripts/run_cv.py --datasets REDDIT-BINARY --models MEAN-1-LAYER MAX-1-LAYER --epochs 50 --seeds 0 1 2"),
    code("# optional\n!python scripts/run_cv.py --datasets REDDIT-BINARY --models GIN-eps SUM-1-LAYER MEAN-MLP MAX-MLP --epochs 150 --seeds 0 1 2"),
    code(ZIP % ("results_05", "results_05")),
], gpu=True)

NOTEBOOKS["06_tables_and_figures.ipynb"] = nb([
    md("""
# 06 · Tables and figures for the report
Reads every result in `results/` (the copies committed to the repository, plus anything in
`$GIN_RESULTS`) and produces the tables and figures used in the report and slides. With
`USE_DRIVE = False` it uses only the results committed to the repository."""),
    *setup_cells(gpu=False, use_drive=False),
    code(r'''# Merge results from $GIN_RESULTS (e.g. Google Drive) into the repository's results/ folder
import shutil
src, dst = os.environ["GIN_RESULTS"], os.path.join(REPO, "results")
if os.path.abspath(src) != os.path.abspath(dst):
    shutil.copytree(src, dst, dirs_exist_ok=True)
os.environ["GIN_RESULTS"] = dst'''),
    code("!python scripts/make_report_assets.py"),
    code(r'''from IPython.display import Image, Markdown, display
for f in ["cv_table.md", "cv_details.md", "ceilings.md"]:
    p = os.path.join(REPO, "results", "summary", f)
    if os.path.exists(p):
        display(Markdown(open(p).read()))
for f in ["train_acc.png", "synthetic.png", "test_curves.png"]:
    p = os.path.join(REPO, "figures", f)
    if os.path.exists(p):
        display(Image(p))'''),
], gpu=False)

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks")
    os.makedirs(out, exist_ok=True)
    for name, content in NOTEBOOKS.items():
        with open(os.path.join(out, name), "w") as f:
            json.dump(content, f, indent=1, ensure_ascii=False)
        print("wrote", name)
