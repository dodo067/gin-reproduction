"""CPU tests for colour refinement / ceilings (no torch needed). Run: python -m pytest tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gin import wl  # noqa: E402


def cycle(n):
    return [[(i - 1) % n, (i + 1) % n] for i in range(n)]


def two_triangles():
    return [[1, 2], [0, 2], [0, 1], [4, 5], [3, 5], [3, 4]]


def star(n_a, n_b):
    # node 0 = centre (colour C=2); leaves coloured A=0 / B=1
    n = 1 + n_a + n_b
    adj = [list(range(1, n))] + [[0] for _ in range(n - 1)]
    cols = [2] + [0] * n_a + [1] * n_b
    return adj, cols


def test_wl_cannot_separate_hexagon_and_two_triangles():
    adj = [cycle(6), two_triangles()]
    cols = [[0] * 6, [0] * 6]
    for agg in wl.AGGREGATORS:
        sig = wl.graph_signatures(wl.refine(adj, cols, agg, 4), "sum")
        assert sig[0] == sig[1], agg
    res = wl.ceiling_accuracy(wl.graph_signatures(wl.refine(adj, cols, "wl", 4), "sum"), [0, 1])
    assert res["ceiling_acc"] == 0.5


def test_mean_and_max_blind_to_counts_sum_is_not():
    graphs = [star(n, n) for n in (1, 2, 3)]
    adj = [g[0] for g in graphs]
    cols = [g[1] for g in graphs]
    centre_cols = {agg: [h[0] for h in wl.refine(adj, cols, agg, 1)[1]] for agg in wl.AGGREGATORS}
    # centre colour after one step
    assert len(set(centre_cols["wl"])) == 3
    assert len(set(centre_cols["sum"])) == 3
    assert len(set(centre_cols["max"])) == 1
    # with the self term the distribution {C:1, A:n, B:n} changes with n, so mean sees it here
    assert len(set(centre_cols["mean"])) == 3


def test_mean_blind_to_scaled_multisets_with_mean_readout():
    # a cycle of length 3 vs 6, constant features: every refinement is constant -> mean readout identical
    adj = [cycle(3), cycle(6)]
    cols = [[0] * 3, [0] * 6]
    for agg in ("mean", "max"):
        s_mean = wl.graph_signatures(wl.refine(adj, cols, agg, 4), "mean")
        assert s_mean[0] == s_mean[1]
    s_sum = wl.graph_signatures(wl.refine(adj, cols, "wl", 4), "sum")
    assert s_sum[0] != s_sum[1]


def test_proportion_distribution_vs_set():
    # {A,B} vs {A,A,B}: same set, different distribution
    adj = [star(1, 1)[0], star(2, 1)[0]]
    cols = [star(1, 1)[1], star(2, 1)[1]]
    c = {agg: [h[0] for h in wl.refine(adj, cols, agg, 1)[1]] for agg in wl.AGGREGATORS}
    assert c["max"][0] == c["max"][1]
    assert c["mean"][0] != c["mean"][1]


def test_wl_kernel_runs():
    adj = [cycle(5), cycle(6), two_triangles(), star(2, 2)[0]] * 5
    cols = [[0] * 5, [0] * 6, [0] * 6, [0] * 5] * 5
    y = np.array([0, 1, 1, 0] * 5)
    X = wl.wl_subtree_features(adj, cols, 3)
    K = wl.scaled_kernel(X)
    assert np.isclose(np.diag(K).max(), 1)
    tr = wl.wl_kernel_train_accuracy(K, y, Cs=(1000,))
    assert tr["1000"] == 1.0


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
