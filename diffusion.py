from __future__ import annotations

import torch
import torch.nn.functional as F
from data import MASK_ID

def forward_process(
    x0: torch.Tensor,
    t: torch.Tensor,
    mask_id: int = MASK_ID,
) -> torch.Tensor:
    """Apply absorbing-state masking to a batch of clean token sequences.
    
    Args:
        x0:      Clean token IDs. Shape (B, L), dtype torch.long.
        t:       Continuous time per example. Shape (B,), values in (0, 1].
        mask_id: Integer ID of the [MASK] token (= MASK_ID = 1 from data.py).

    Returns:
        zt: Corrupted token IDs. Same shape and dtype as x0. Each position
            is either mask_id (with probability t) or the original token
            (with probability 1 - t).
    """
    t_expanded = t.unsqueeze(-1).expand_as(x0)
    mask = torch.bernoulli(t_expanded.float())
    return torch.where(mask.bool(), torch.full_like(x0, mask_id), x0)

def mdlm_loss(
    logits: torch.Tensor,
    x0: torch.Tensor,
    zt: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Compute the MDLM SUBS training objective.

    Args:
        logits: Model output. Shape (B, L, V) where V is vocab size.
        x0:     Clean token IDs (targets). Shape (B, L), dtype torch.long.
        zt:     Corrupted token IDs (model input). Shape (B, L), dtype torch.long.
        t:      Continuous time per example. Shape (B,), values in (0, 1].
                WARNING: never pass t=0 -- division by zero. In practice the
                training loop samples t ~ Uniform(0, 1) so exact 0 has
                probability zero, but add a clamp if you see NaN losses.

    Returns:
        Scalar loss (mean over batch).
    """
    ce = F.cross_entropy(logits.transpose(1,2), x0, reduction="none")
    masked = (zt != x0).float()
    loss = (ce * masked).sum(dim=-1) / t
    return loss.mean()

def sample(
    model: torch.nn.Module,
    n_samples: int,
    max_len: int,
    mask_id: int,
    vocab_size: int,
    T: int = 128,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Generate samples via ancestral sampling.

    Args:
        model:      Trained denoiser. Callable: (zt, t) -> logits (B, L, V).
        n_samples:  Number of sequences to generate.
        max_len:    Sequence length (same as training max_len).
        mask_id:    Integer ID of the [MASK] token.
        vocab_size: Size of the vocabulary (= len(vocab) from data.py).
        T:          Number of denoising steps. Default 128.
        device:     torch.device for tensor allocation. Defaults to CPU.

    Returns:
        Completed token IDs. Shape (n_samples, max_len), dtype torch.long.
        No mask_id tokens should remain (all positions filled).
    """
    z = torch.full((n_samples, max_len), mask_id, dtype=torch.long, device=device)
    with torch.no_grad():
        for i in reversed(range(T)):
            t_now = (i+1) / T
            t_next = i / T
            t_tensor = torch.full((n_samples,), t_now, device=device)
            logits = model(z, t_tensor)
            x0_hat = torch.distributions.Categorical(logits=logits).sample()
            ratio = t_next / t_now if t_now > 0 else 0.0
            keep_masked = torch.bernoulli(
                torch.full_like(z.float(), ratio)
            ).bool()
            is_masked = (z == mask_id)
            z = torch.where(is_masked & ~keep_masked, x0_hat, z)
    return z