"""Checks of the PyTorch models (run on Colab/Kaggle: python -m pytest tests -q)."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gin.models import GraphClassifier, aggregate, graph_readout  # noqa: E402
from gin.names import MODEL_NAMES  # noqa: E402


def path_graph():
    # 0 - 1 - 2, both directions
    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    x = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0]])
    return x, ei


def test_aggregations_match_hand_computation():
    x, ei = path_graph()
    # node 1 has neighbours 0 and 2
    assert torch.allclose(aggregate(x, ei, "sum", include_self=False)[1], torch.tensor([4.0, 1.0]))
    assert torch.allclose(aggregate(x, ei, "sum")[1], torch.tensor([4.0, 3.0]))
    assert torch.allclose(aggregate(x, ei, "gin")[1], torch.tensor([4.0, 3.0]))
    assert torch.allclose(aggregate(x, ei, "gin", eps=torch.tensor([0.5]))[1], torch.tensor([4.0, 4.0]))
    assert torch.allclose(aggregate(x, ei, "mean")[1], torch.tensor([4.0, 3.0]) / 3)
    assert torch.allclose(aggregate(x, ei, "mean", include_self=False)[0], torch.tensor([0.0, 2.0]))
    assert torch.allclose(aggregate(x, ei, "max")[1], torch.tensor([3.0, 2.0]))
    assert torch.allclose(aggregate(x, ei, "max", include_self=False)[0], torch.tensor([0.0, 2.0]))


def test_readout():
    h = torch.tensor([[1.0], [2.0], [3.0], [10.0]])
    b = torch.tensor([0, 0, 0, 1])
    assert torch.allclose(graph_readout(h, b, 2, "sum"), torch.tensor([[6.0], [10.0]]))
    assert torch.allclose(graph_readout(h, b, 2, "mean"), torch.tensor([[2.0], [10.0]]))


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_permutation_invariance_and_shapes(name):
    torch.manual_seed(0)
    n = 7
    ei = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6], [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5]])
    x = torch.randn(n, 4)
    batch = torch.zeros(n, dtype=torch.long)
    model = GraphClassifier(name, 4, 16, 3, readout="sum").eval()
    out = model(x, ei, batch, 1)
    assert out.shape == (1, 3)
    perm = torch.randperm(n)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n)
    out2 = model(x[perm], inv[ei], batch, 1)
    assert torch.allclose(out, out2, atol=1e-5)


def test_mean_max_models_cannot_separate_regular_graphs_of_different_size():
    # constant features, cycle of 3 vs cycle of 6, mean readout: mean/max models give the same output
    def cycle(n, off):
        s = torch.arange(n)
        t = (s + 1) % n
        return torch.stack([torch.cat([s, t]), torch.cat([t, s])]) + off
    ei = torch.cat([cycle(3, 0), cycle(6, 3)], dim=1)
    x = torch.ones(9, 1)
    batch = torch.tensor([0] * 3 + [1] * 6)
    for name in ("MEAN-MLP", "MEAN-1-LAYER", "MAX-MLP", "MAX-1-LAYER"):
        out = GraphClassifier(name, 1, 8, 2, readout="mean").eval()(x, ei, batch, 2)
        assert torch.allclose(out[0], out[1], atol=1e-5), name


def test_synthetic_probe_runs():
    from gin.synthetic import run_probe
    r = run_probe("count", "max", seed=0, epochs=5)
    assert r["distinct_aggregated_vectors"] == 1
    r = run_probe("count", "sum", seed=0, epochs=5)
    assert r["distinct_aggregated_vectors"] == 10
