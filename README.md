# Reproducing “How Powerful are Graph Neural Networks?” (Xu et al., ICLR 2019)

CMP4509 Introduction to Deep Learning, Bahçeşehir University, term project (Fall 2026).

## The claim we test

Xu et al. show that a message-passing GNN is at most as powerful as the 1-dimensional
Weisfeiler–Lehman (WL) test. They also show that it reaches that power when its neighbourhood
aggregation and its graph readout are **injective functions of multisets**. **GIN** (sum aggregation
followed by an MLP) satisfies this. **Mean** aggregation (as in GCN) only sees the *distribution* of
neighbour features, and **max** aggregation (as in GraphSAGE-pool) only sees their *set*.

We test the empirical side of this claim (Section 7, Table 1 and Figure 4 of the paper):

1. **Training accuracy (Figure 4).** GIN-0 and GIN-ε fit the training graphs almost perfectly,
   close to the WL subtree kernel. Mean/max variants and single-layer variants fit worse.
2. **Test accuracy (Table 1).** GIN is at least as good as the less powerful variants. With
   uninformative node features (REDDIT), mean/max models collapse to chance.

We add two analyses that test the theory more directly:

* **Synthetic multiset test (Figure 3).** A single aggregation on star graphs where mean and max
  provably cannot separate the classes.
* **Expressiveness ceilings.** Colour refinement that keeps exactly the information each
  aggregator can see gives the *highest training accuracy any model of that class can reach* on
  each dataset (`gin/wl.py`). Comparing it to the measured training accuracy separates
  “cannot represent” from “did not learn”.

## Repository layout

```
gin/            library code
  models.py       aggregations (sum / mean / max / GIN), readouts, the 7 model variants
  data.py         TU datasets with the paper's node features
  train.py        10-fold CV and training-accuracy loops (resumable, per-fold checkpoints)
  wl.py           colour refinement, ceilings, WL subtree kernel (CPU only)
  synthetic.py    synthetic multiset experiment
  paper_results.py  the paper's Table 1 numbers
scripts/        command-line entry points used by the notebooks
notebooks/      00–06, run top to bottom on Colab or Kaggle
tests/          unit tests (python -m pytest tests -q)
results/        results_bundle.zip = all raw JSON results (unpacked automatically by notebook 06)
figures/        figures used in the report
```

## How to run

Open the notebooks in Colab (`File → Open notebook → GitHub → dodo067/gin-reproduction`) or
Kaggle (`File → Import notebook`, then turn on *Internet* and the *GPU* accelerator). Every notebook
clones this repository, installs `torch_geometric` (PyTorch is pre-installed), and runs the
scripts.

| Notebook | What it does | Hardware | Approx. time |
|---|---|---|---|
| `00_setup_and_tests` | unit tests + 1-minute smoke run | GPU | 3 min |
| `01_synthetic_and_wl` | synthetic test, ceilings, WL kernel | CPU | 10–20 min |
| `02_train_accuracy` | Figure 4: training accuracy, 4 datasets × 7 models × 3 seeds | GPU | 1–2 h |
| `03_cv_bio` | Table 1: MUTAG, PTC, PROTEINS, 7 models × 10 folds × 3 seeds | GPU | 2–4 h |
| `04_cv_social` | Table 1: IMDB-B, IMDB-M | GPU | 1.5–3 h |
| `05_cv_reddit_optional` | Table 1: REDDIT-B (GIN-0, GCN-like, GraphSAGE-like) | GPU | ~3 h |
| `06_tables_and_figures` | all tables and figures from `results/` | CPU | 1 min |

Times are estimates; the actual time of every fold is stored in the results files.

**Interruptions.** Results are written after every fold (CV) or every run (training accuracy).
If a session disconnects, run the same notebook again and it continues where it stopped. On
Colab, results go to Google Drive (`MyDrive/gin_results`). On Kaggle, use *Save Version → Save &
Run All* so the notebook runs in the background, then download `gin_results` from the output.

**From the command line:**

```bash
pip install -r requirements.txt
python scripts/run_synthetic.py
python scripts/run_wl.py --datasets MUTAG PTC_MR PROTEINS IMDB-BINARY IMDB-MULTI REDDIT-BINARY
python scripts/run_train_acc.py --datasets MUTAG PROTEINS IMDB-BINARY REDDIT-BINARY --seeds 0 1 2
python scripts/run_cv.py --datasets MUTAG PTC_MR PROTEINS IMDB-BINARY IMDB-MULTI --seeds 0 1 2
python scripts/make_report_assets.py
```

## Main results

| | MUTAG | PTC | PROTEINS | IMDB-B | IMDB-M | RDT-B |
|---|---|---|---|---|---|---|
| GIN-0, final epoch (mean ± std over 3 seeds) | 85.8 ± 1.1 | 59.2 ± 1.7 | 74.1 ± 0.3 | 73.5 ± 0.8 | 50.8 ± 0.5 | 78.3 ± 3.1 |
| GIN-0, paper's protocol | 89.4 | 63.1 | 75.9 | 74.8 | 52.1 | 82.0 |
| GIN-0, paper (Table 1) | 89.4 | 64.6 | 76.2 | 75.1 | 52.3 | 92.4 |
| Mean-1-layer (GCN-like), final epoch | 78.6 ± 0.7 | 58.6 ± 3.1 | 71.6 ± 0.5 | 73.8 ± 0.7 | 49.3 ± 0.3 | 50.0 ± 0.0 |

* **Training accuracy:** on REDDIT-B every mean/max model stays at exactly 50.0% (the ceiling of its
  class), while GIN-0 reaches 91%, like the WL kernel. On MUTAG GIN-0 reaches 99.5% against at most 88.8%.
* **Test accuracy:** GIN is clearly better on MUTAG and REDDIT-B and within noise elsewhere.
* **Protocol:** choosing the best epoch on the test folds (as the paper does) adds 2.2 points on average.

All tables and figures: notebook `06_tables_and_figures`.

## Setup and differences from the paper

| | Paper | Ours | Why |
|---|---|---|---|
| Layers / MLP | 5 layers incl. input, 2-layer MLPs, BatchNorm | same | – |
| Optimiser | Adam, lr 0.01, ×0.5 every 50 epochs | same | – |
| Hidden units, batch size, dropout | grid-searched: {16, 32} / {32, 128} / {0, 0.5} | fixed: bio 32 / 128 / 0.5, social 64 / 128 / 0.5 | compute budget; the grid search chose them on test folds |
| Epoch selection | epoch with best test accuracy averaged over the 10 folds | **final epoch** (main); paper's rule also reported | the paper's rule selects on test data |
| Epochs | 350 | CV: 150 (REDDIT-B: three models; GIN-0 150, GCN-/GraphSAGE-like 50); training-accuracy runs: 350 (REDDIT-B: 200) | compute budget (free Colab T4 gives ~5 h per session) |
| Iterations per epoch | 50 random mini-batches (authors' code) | one pass over the training set | standard practice |
| Seeds | one fold split | 3 seeds (split, initialisation and batch order change) | course requirement |
| Datasets | 9 | MUTAG, PTC, PROTEINS, IMDB-B, IMDB-M, REDDIT-B | compute budget |
| WL kernel | LIBSVM, tuned | scikit-learn SVC, h = 4, C from {1e-3, …, 1e3} | – |

## References

* K. Xu, W. Hu, J. Leskovec, S. Jegelka. *How Powerful are Graph Neural Networks?* ICLR 2019.
  [arXiv:1810.00826](https://arxiv.org/abs/1810.00826). Authors' code:
  [weihua916/powerful-gnns](https://github.com/weihua916/powerful-gnns).
* N. Shervashidze et al. *Weisfeiler–Lehman Graph Kernels.* JMLR 2011.
* C. Morris et al. *TUDataset: A collection of benchmark datasets for learning with graphs.* 2020.
* M. Fey, J. E. Lenssen. *Fast Graph Representation Learning with PyTorch Geometric.* 2019.
