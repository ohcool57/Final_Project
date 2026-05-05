"""
Unit tests for diffusion.py. Run after filling in each function.

Usage:
    python tests_diffusion.py              # run all tests
    python tests_diffusion.py forward      # run tests matching 'forward'
"""

from __future__ import annotations

import inspect
import sys

import torch
import torch.nn as nn

from diffusion import forward_process, mdlm_loss, sample

MASK_ID = 1
VOCAB_SIZE = 28
B, L = 8, 36   # batch size, sequence length


# ---- Helpers ---------------------------------------------------------------

def _random_tokens(b=B, l=L, vocab_size=VOCAB_SIZE, mask_id=MASK_ID) -> torch.Tensor:
    """Random clean token IDs -- never mask_id, never pad (0)."""
    return torch.randint(2, vocab_size, (b, l))


def _t(val: float, b: int = B) -> torch.Tensor:
    return torch.full((b,), val)


# ---- forward_process -------------------------------------------------------

def test_forward_shape_dtype():
    """Output shape and dtype match input."""
    x0 = _random_tokens()
    zt = forward_process(x0, _t(0.5), MASK_ID)
    assert zt.shape == x0.shape, f"shape mismatch: {zt.shape}"
    assert zt.dtype == torch.long, f"dtype mismatch: {zt.dtype}"


def test_forward_t0_no_masking():
    """At t=0 no tokens should be masked (output equals input)."""
    x0 = _random_tokens()
    zt = forward_process(x0, _t(0.0), MASK_ID)
    assert (zt == x0).all(), "t=0 should leave all tokens unchanged"


def test_forward_t1_full_masking():
    """At t=1 all tokens should be masked."""
    x0 = _random_tokens()
    zt = forward_process(x0, _t(1.0), MASK_ID)
    assert (zt == MASK_ID).all(), "t=1 should mask all tokens"


def test_forward_unmasked_positions_unchanged():
    """Positions that are not masked must equal x0 exactly."""
    x0 = _random_tokens()
    zt = forward_process(x0, _t(0.5), MASK_ID)
    unmasked = (zt != MASK_ID)
    assert (zt[unmasked] == x0[unmasked]).all(), \
        "non-masked positions must be identical to x0"


def test_forward_mask_rate():
    """Empirical mask rate should be approximately t (within 5%)."""
    x0 = _random_tokens(b=512, l=64)
    t_val = 0.4
    zt = forward_process(x0, _t(t_val, b=512), MASK_ID)
    empirical = (zt == MASK_ID).float().mean().item()
    assert abs(empirical - t_val) < 0.05, \
        f"empirical mask rate {empirical:.3f} too far from t={t_val}"


# ---- mdlm_loss -------------------------------------------------------------

def test_loss_scalar():
    """Loss should be a scalar."""
    x0 = _random_tokens()
    zt = forward_process(x0, _t(0.5), MASK_ID)
    logits = torch.randn(B, L, VOCAB_SIZE)
    loss = mdlm_loss(logits, x0, zt, _t(0.5))
    assert loss.shape == torch.Size([]), f"loss should be scalar, got {loss.shape}"


def test_loss_nonnegative():
    """Cross-entropy is always non-negative."""
    x0 = _random_tokens()
    zt = forward_process(x0, _t(0.5), MASK_ID)
    logits = torch.randn(B, L, VOCAB_SIZE)
    loss = mdlm_loss(logits, x0, zt, _t(0.5))
    assert loss.item() >= 0.0, f"loss should be non-negative, got {loss.item()}"


def test_loss_perfect_logits_near_zero():
    """With logits that perfectly predict x0, loss should be near zero."""
    x0 = _random_tokens()
    zt = forward_process(x0, _t(0.5), MASK_ID)
    # Build logits that put all probability mass on the correct token
    logits = torch.full((B, L, VOCAB_SIZE), -1e9)
    logits.scatter_(2, x0.unsqueeze(-1), 1e9)
    loss = mdlm_loss(logits, x0, zt, _t(0.5))
    assert loss.item() < 0.01, f"perfect logits should give near-zero loss, got {loss.item()}"


def test_loss_only_masked_positions_contribute():
    """Changing logits at unmasked positions should not change the loss."""
    x0 = _random_tokens()
    # Force full masking so we have a clear picture
    zt = forward_process(x0, _t(1.0), MASK_ID)
    logits_a = torch.randn(B, L, VOCAB_SIZE)
    logits_b = logits_a.clone()
    # Corrupt logits at unmasked positions -- but t=1 means all are masked,
    # so instead test with partial masking and perturb unmasked positions.
    zt_partial = forward_process(x0, _t(0.5), MASK_ID)
    logits_c = torch.randn(B, L, VOCAB_SIZE)
    logits_d = logits_c.clone()
    unmasked = (zt_partial != MASK_ID)
    logits_d[unmasked] = torch.randn_like(logits_d[unmasked])
    loss_c = mdlm_loss(logits_c, x0, zt_partial, _t(0.5))
    loss_d = mdlm_loss(logits_d, x0, zt_partial, _t(0.5))
    assert torch.isclose(loss_c, loss_d, atol=1e-5), \
        "loss changed when perturbing unmasked logits"


# ---- sample ----------------------------------------------------------------

class _ConstantModel(nn.Module):
    """Dummy model: always predicts token ID 5 regardless of input."""
    def __init__(self, vocab_size: int, token_id: int = 5):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_id = token_id

    def forward(self, zt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, L = zt.shape
        logits = torch.full((B, L, self.vocab_size), -1e9)
        logits[:, :, self.token_id] = 1e9
        return logits


def test_sample_shape_dtype():
    """Output shape and dtype are correct."""
    model = _ConstantModel(VOCAB_SIZE)
    out = sample(model, n_samples=4, max_len=L,
                 mask_id=MASK_ID, vocab_size=VOCAB_SIZE, T=10)
    assert out.shape == (4, L), f"shape mismatch: {out.shape}"
    assert out.dtype == torch.long, f"dtype mismatch: {out.dtype}"


def test_sample_no_masks_remaining():
    """No MASK tokens should remain after sampling."""
    model = _ConstantModel(VOCAB_SIZE)
    out = sample(model, n_samples=4, max_len=L,
                 mask_id=MASK_ID, vocab_size=VOCAB_SIZE, T=10)
    assert (out == MASK_ID).sum().item() == 0, \
        "MASK tokens remain in output"


def test_sample_constant_model_fills_correct_token():
    """A model that always predicts token 5 should produce all 5s."""
    model = _ConstantModel(VOCAB_SIZE, token_id=5)
    out = sample(model, n_samples=4, max_len=L,
                 mask_id=MASK_ID, vocab_size=VOCAB_SIZE, T=10)
    assert (out == 5).all(), \
        f"expected all 5s, got unique tokens: {out.unique().tolist()}"


# ---- Test runner -----------------------------------------------------------

def _collect_tests(pattern: str | None):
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