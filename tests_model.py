"""
Unit tests for model.py. Run after filling in each function.

Usage:
    python tests_model.py              # run all tests
    python tests_model.py forward      # run tests matching 'forward'
"""

from __future__ import annotations

import inspect
import sys
import math

import torch

from model import DenoisingTransformer, sinusoidal_time_embedding, build_model

# Test configuration — small enough to run fast on CPU
VOCAB_SIZE = 28
MAX_LEN = 36
D_MODEL = 64       # smaller than default 256 for test speed
NHEAD = 4          # must divide D_MODEL
NUM_LAYERS = 2
DIM_FF = 128
PAD_ID = 0
MASK_ID = 1
B, L = 4, MAX_LEN


def _make_model() -> DenoisingTransformer:
    return DenoisingTransformer(
        vocab_size=VOCAB_SIZE,
        max_len=MAX_LEN,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FF,
        pad_id=PAD_ID,
    )


def _random_batch():
    """Random token IDs (2..vocab_size-1) with no PAD, shape (B, L)."""
    return torch.randint(2, VOCAB_SIZE, (B, L))


def _random_t():
    """Random time values in (0, 1], shape (B,)."""
    return torch.rand(B).clamp(min=1e-3)


# ---- sinusoidal_time_embedding ---------------------------------------------

def test_time_embedding_shape():
    """Output shape is (B, d_model)."""
    t = _random_t()
    emb = sinusoidal_time_embedding(t, D_MODEL)
    assert emb.shape == (B, D_MODEL), f"expected ({B}, {D_MODEL}), got {emb.shape}"


def test_time_embedding_no_nan():
    """Embedding contains no NaN or Inf."""
    t = _random_t()
    emb = sinusoidal_time_embedding(t, D_MODEL)
    assert torch.isfinite(emb).all(), "embedding contains NaN or Inf"


def test_time_embedding_deterministic():
    """Same t gives same embedding."""
    t = _random_t()
    a = sinusoidal_time_embedding(t, D_MODEL)
    b = sinusoidal_time_embedding(t, D_MODEL)
    assert torch.allclose(a, b), "embedding is not deterministic"


def test_time_embedding_different_t():
    """Different t values give different embeddings."""
    t1 = torch.tensor([0.1, 0.2, 0.3, 0.4])
    t2 = torch.tensor([0.5, 0.6, 0.7, 0.8])
    e1 = sinusoidal_time_embedding(t1, D_MODEL)
    e2 = sinusoidal_time_embedding(t2, D_MODEL)
    assert not torch.allclose(e1, e2), "different t values gave identical embeddings"


# ---- DenoisingTransformer.forward ------------------------------------------

def test_forward_output_shape():
    """Forward pass returns (B, L, vocab_size)."""
    model = _make_model()
    zt = _random_batch()
    t = _random_t()
    logits = model(zt, t)
    assert logits.shape == (B, L, VOCAB_SIZE), \
        f"expected ({B}, {L}, {VOCAB_SIZE}), got {logits.shape}"


def test_forward_no_nan():
    """Forward pass produces no NaN or Inf logits."""
    model = _make_model()
    zt = _random_batch()
    t = _random_t()
    logits = model(zt, t)
    assert torch.isfinite(logits).all(), "logits contain NaN or Inf"


def test_forward_pad_sequences():
    """Model handles sequences with PAD tokens without NaN."""
    model = _make_model()
    zt = _random_batch()
    # Pad the last 10 positions of every sequence
    zt[:, -10:] = PAD_ID
    t = _random_t()
    logits = model(zt, t)
    assert torch.isfinite(logits).all(), \
        "logits contain NaN or Inf when PAD tokens present"


def test_forward_different_t_different_output():
    """Same zt but different t should give different logits."""
    model = _make_model()
    zt = _random_batch()
    t1 = torch.full((B,), 0.1)
    t2 = torch.full((B,), 0.9)
    logits1 = model(zt, t1)
    logits2 = model(zt, t2)
    assert not torch.allclose(logits1, logits2), \
        "model ignores t -- logits identical for t=0.1 and t=0.9"


def test_forward_batch_independence():
    """Each example in a batch is processed independently."""
    model = _make_model()
    model.eval()
    zt = _random_batch()
    t = _random_t()

    # Full batch
    logits_batch = model(zt, t)

    # Single example (first row)
    logits_single = model(zt[:1], t[:1])

    assert torch.allclose(logits_batch[:1], logits_single, atol=1e-5), \
        "batch result differs from single-example result (batch independence violated)"


# ---- build_model -----------------------------------------------------------

def test_build_model_returns_model():
    """build_model returns a DenoisingTransformer instance."""
    model = build_model(VOCAB_SIZE, MAX_LEN, d_model=D_MODEL,
                        nhead=NHEAD, num_layers=NUM_LAYERS,
                        dim_feedforward=DIM_FF)
    assert isinstance(model, DenoisingTransformer)


def test_build_model_param_count():
    """Default config (~7M params) is in a reasonable range."""
    model = build_model(VOCAB_SIZE, MAX_LEN)   # default d_model=256
    n_params = sum(p.numel() for p in model.parameters())
    assert 4_000_000 < n_params < 15_000_000, \
        f"unexpected param count: {n_params:,} -- expected ~7M"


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
        print(f"No tests matched pattern {pattern!r}")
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