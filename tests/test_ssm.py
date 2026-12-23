import pytest
import torch

from ssm.layers import SequenceModel, scan


@pytest.mark.parametrize("T", [1, 7, 16, 33])
def test_parallel_scan_equals_recurrence(T):
    la, bu = -torch.rand(2, T, 3, 4), torch.randn(2, T, 3, 4)
    h, ref = torch.zeros(2, 3, 4), []
    for t in range(T):
        h = la[:, t].exp() * h + bu[:, t]
        ref.append(h)
    assert torch.allclose(scan(la, bu), torch.stack(ref, 1), atol=1e-5)


@pytest.mark.parametrize("kind", ["selective", "lti", "attention", "lstm"])
def test_causal(kind):
    m = SequenceModel(kind, 10).eval()
    x = torch.randint(10, (1, 20))
    y = x.clone()
    y[0, 12:] = (y[0, 12:] + 1) % 10
    assert torch.allclose(m(x)[:, :12], m(y)[:, :12], atol=1e-5)
