"""Fast checks, no long training. Run with: python -m pytest -q"""
import torch

from lm import GPT, ModelConfig, batches, evaluate, train
from run_experiments import BUDGET, STEPS, BATCH, CONTEXT, UNIQUE


def test_targets_are_inputs_shifted_by_one():
    data = torch.arange(100)
    x, y = next(batches(data, context=8, batch=4, gen=torch.Generator().manual_seed(0)))
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y - x, torch.ones_like(x))


def test_model_is_causal():
    """Changing a later character must not change predictions for earlier positions."""
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab=10, context=8, layers=2, width=32, heads=2)).eval()
    a = torch.randint(0, 10, (1, 8))
    b = a.clone()
    b[0, -1] = (b[0, -1] + 1) % 10
    assert torch.allclose(model(a)[0][0, :-1], model(b)[0][0, :-1], atol=1e-6)


def test_untrained_loss_is_near_uniform():
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab=65, context=8, layers=1, width=32, heads=2))
    x = torch.randint(0, 65, (4, 8))
    assert abs(model(x, x)[1].item() - torch.log(torch.tensor(65.0)).item()) < 0.5


def test_training_lowers_loss_and_is_reproducible():
    data = torch.tensor([i % 5 for i in range(2000)])
    val = [next(batches(data, 16, 8, torch.Generator().manual_seed(9)))]
    cfg = ModelConfig(vocab=5, context=16, layers=1, width=32, heads=2)
    a = train(data, val, cfg, steps=60, batch=8, seed=3, eval_every=60)
    b = train(data, val, cfg, steps=60, batch=8, seed=3, eval_every=60)
    assert a["curve"][-1]["val_loss"] < 1.0
    assert a["curve"] == b["curve"]


def test_every_condition_gets_the_same_budget():
    assert BUDGET == STEPS * BATCH * CONTEXT == 1_536_000
    assert all(u <= 1_015_394 for u in UNIQUE)


def test_spread_slice_has_the_right_size_and_covers_the_corpus():
    from run_ablations import PIECE, spread_slice
    pool = torch.arange(1_000_000)
    s = spread_slice(pool, 96_000)
    assert len(s) == 96_000
    assert s[0] == 0 and s[-1] == 999_999
    assert len(set(s.tolist())) == 96_000   # no character used twice
