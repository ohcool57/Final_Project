"""
Unit tests for train.py.

These tests are intentionally lightweight -- they verify the training
infrastructure works correctly without running a full training loop.

Usage:
    python tests_train.py              # run all tests
    python tests_train.py lr           # run tests matching 'lr'
"""

from __future__ import annotations

import inspect
import sys
import math
from pathlib import Path
import tempfile

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from train import get_lr, evaluate, save_checkpoint, load_checkpoint
from model import build_model
from data import MASK_ID, PAD_ID

VOCAB_SIZE = 28
MAX_LEN = 36
D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 2
DIM_FF = 128
B = 8


def _make_model():
    return build_model(VOCAB_SIZE, MAX_LEN, d_model=D_MODEL,
                       nhead=NHEAD, num_layers=NUM_LAYERS,
                       dim_feedforward=DIM_FF)


def _make_loader(n=64):
    tokens = torch.randint(2, VOCAB_SIZE, (n, MAX_LEN))
    return DataLoader(TensorDataset(tokens), batch_size=B, shuffle=False)


# ---- get_lr ----------------------------------------------------------------

def test_lr_zero_at_start():
    """LR should be 0 at step 0."""
    lr = get_lr(step=0, warmup_steps=100, total_steps=1000, base_lr=3e-4)
    assert lr == 0.0, f"expected 0.0 at step 0, got {lr}"


def test_lr_peak_at_warmup():
    """LR should equal base_lr at the end of warmup."""
    base_lr = 3e-4
    lr = get_lr(step=100, warmup_steps=100, total_steps=1000, base_lr=base_lr)
    assert abs(lr - base_lr) < 1e-10, \
        f"expected {base_lr} at end of warmup, got {lr}"


def test_lr_near_zero_at_end():
    """LR should be near 0 at total_steps."""
    lr = get_lr(step=1000, warmup_steps=100, total_steps=1000, base_lr=3e-4)
    assert lr < 1e-6, f"expected ~0 at total_steps, got {lr}"


def test_lr_monotone_warmup():
    """LR should increase monotonically during warmup."""
    lrs = [get_lr(s, 100, 1000, 3e-4) for s in range(101)]
    for i in range(len(lrs) - 1):
        assert lrs[i] <= lrs[i+1], \
            f"LR decreased during warmup at step {i}: {lrs[i]} -> {lrs[i+1]}"


def test_lr_monotone_decay():
    """LR should decrease monotonically after warmup."""
    lrs = [get_lr(s, 100, 1000, 3e-4) for s in range(100, 1001)]
    for i in range(len(lrs) - 1):
        assert lrs[i] >= lrs[i+1], \
            f"LR increased during decay at step {i+100}: {lrs[i]} -> {lrs[i+1]}"


# ---- evaluate --------------------------------------------------------------

def test_evaluate_returns_float():
    """evaluate() returns a positive float."""
    model = _make_model()
    loader = _make_loader()
    device = torch.device("cpu")
    loss = evaluate(model, loader, device)
    assert isinstance(loss, float), f"expected float, got {type(loss)}"
    assert loss > 0.0, f"loss should be positive, got {loss}"


def test_evaluate_model_back_to_train():
    """evaluate() should leave the model in train mode."""
    model = _make_model()
    loader = _make_loader()
    device = torch.device("cpu")
    evaluate(model, loader, device)
    assert model.training, "model should be in train mode after evaluate()"


def test_evaluate_deterministic():
    """evaluate() gives same result on same data with eval mode."""
    model = _make_model()
    model.eval()
    loader = _make_loader(n=32)
    device = torch.device("cpu")
    # evaluate puts model in eval mode internally
    loss1 = evaluate(model, loader, device)
    loss2 = evaluate(model, loader, device)
    assert abs(loss1 - loss2) < 1e-5, \
        f"evaluate not deterministic: {loss1} vs {loss2}"


# ---- save/load checkpoint --------------------------------------------------

def test_checkpoint_roundtrip():
    """Saved checkpoint can be loaded and produces identical outputs."""
    model = _make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    config = {"d_model": D_MODEL, "vocab_size": VOCAB_SIZE}

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.pt"
        save_checkpoint(model, optimizer, step=42, val_loss=1.23,
                        path=path, config=config)

        # Build a fresh model and load into it
        model2 = _make_model()
        ckpt = load_checkpoint(path, model2)

        assert ckpt["step"] == 42
        assert abs(ckpt["val_loss"] - 1.23) < 1e-6

        # Both models should produce identical outputs
        zt = torch.randint(2, VOCAB_SIZE, (2, MAX_LEN))
        t = torch.tensor([0.3, 0.7])
        with torch.no_grad():
            model.eval(); model2.eval()
            out1 = model(zt, t)
            out2 = model2(zt, t)
        assert torch.allclose(out1, out2, atol=1e-5), \
            "loaded model produces different outputs than saved model"


# ---- Test runner -----------------------------------------------------------

def _collect_tests(pattern):
    return [
        (name, fn)
        for name, fn in inspect.getmembers(sys.modules[__name__])
        if name.startswith("test_") and (pattern is None or pattern in name)
    ]


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else None
    tests = _collect_tests(pattern)
    if not tests:
        print(f"No tests matched {pattern!r}")
        sys.exit(1)

    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except NotImplementedError:
            print(f"  SKIP  {name}  (not implemented)")
            failed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERR   {name}: {type(e).__name__}: {e}")
            failed += 1

    n = len(tests)
    print(f"\n{n - failed}/{n} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()