# Results

`results_bundle.zip` holds every raw result of the study as JSON (one file per dataset, model and
seed, with the accuracy after every epoch, the time per fold, the learned ε values and the number of
parameters), plus the run logs. `scripts/make_report_assets.py` (notebook 06) unpacks it here on first
use and writes the tables to `results/summary/` and the figures to `figures/`.

Layout inside the archive:

```
cv/<dataset>/<model>/seed<s>.json         10-fold cross-validation (Table 1)
train_acc/<dataset>/<model>/seed<s>.json  training accuracy on the whole dataset (Figure 4)
wl/<dataset>.json                          dataset statistics, ceilings, WL subtree kernel
synthetic/synthetic.json                   synthetic multiset test
logs/                                      console logs of the Colab runs
```
