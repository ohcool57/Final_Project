"""
MDLM diffusion math module.

Implements the three core operations of masked discrete diffusion:
    1. forward_process  -- corrupt clean tokens by masking
    2. mdlm_loss        -- SUBS training objective (Sahoo et al. 2024)
    3. sample           -- ancestral sampler: all-mask -> clean sequence

All functions operate on batches. Time t is always a float tensor of
shape (B,) with values in (0, 1]. The token tensor x0/zt has shape (B, L).

References:
    Sahoo et al. 2024 -- "Simple and Effective Masked Diffusion Language Models"
    Austin et al. 2021 -- "Structured Denoising Diffusion in Discrete State Spaces"
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from data import MASK_ID


# ---- Forward process -------------------------------------------------------

def forward_process(
    x0: torch.Tensor,
    t: torch.Tensor,
    mask_id: int = MASK_ID,
) -> torch.Tensor:
    """Apply absorbing-state masking to a batch of clean token sequences.

    Each token is independently replaced with mask_id with probability t.
    This implements the linear absorbing-state schedule: alpha_t = t.

    Args:
        x0:      Clean token IDs. Shape (B, L), dtype torch.long.
        t:       Continuous time per example. Shape (B,), values in (0, 1].
        mask_id: Integer ID of the [MASK] token (= MASK_ID = 1 from data.py).

    Returns:
        zt: Corrupted token IDs. Same shape and dtype as x0. Each position
            is either mask_id (with probability t) or the original token
            (with probability 1 - t).

    Hints:
        - t has shape (B,); x0 has shape (B, L). To broadcast t across the
          sequence dimension use t.unsqueeze(-1).expand_as(x0).
        - torch.bernoulli(p) samples a 0/1 tensor where 1 has probability p.
        - torch.where(condition, x, y) selects from x where True, y where False.
        - torch.full_like(x0, mask_id) creates a same-shape tensor filled
          with mask_id.

    Smell tests (postconditions):
        - zt.shape == x0.shape
        - zt.dtype == torch.long
        - At t=0 (no masking): zt should equal x0 everywhere.
        - At t=1 (full masking): zt should equal mask_id everywhere.
        - Non-masked positions must be identical to x0 (no token substitution).
    """
    t_expanded = t.unsqueeze(-1).expand_as(x0)
    mask = torch.bernoulli(t_expanded.float())
    return torch.where(mask.bool(), torch.full_like(x0, mask_id), x0)


# ---- Training objective ----------------------------------------------------

def mdlm_loss(
    logits: torch.Tensor,
    x0: torch.Tensor,
    zt: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Compute the MDLM SUBS training objective.

    Cross-entropy loss over masked positions only, reweighted by 1/t.
    This is the Rao-Blackwellized continuous-time ELBO from Sahoo et al. 2024.

    The reweighting intuition: at small t, very few positions are masked,
    so the loss signal is sparse. The 1/t factor upweights those rare masked
    positions to give them equal expected contribution across timesteps.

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

    Hints:
        - F.cross_entropy(input, target, reduction='none') expects input of
          shape (B, V, L) -- note the transposition. Use logits.transpose(1, 2).
          Returns shape (B, L).
        - masked_positions = (zt == mask_id).float()  # 1 where masked, 0 elsewhere
          But mask_id isn't an argument here -- use zt != x0, which is equivalent
          for absorbing-state diffusion (only masked tokens differ from x0).
        - Weight each example's loss by 1/t:
              per_example_loss = (ce * masked_positions).sum(dim=-1) / t
          This gives shape (B,); take .mean() for the scalar.
        - If you see NaN losses during training, add:
              t = t.clamp(min=1e-5)
          before the division.

    Smell tests (postconditions):
        - Result is a scalar (shape == torch.Size([])).
        - Result is non-negative.
        - With logits that perfectly predict x0, loss should be near zero.
        - With random logits and t close to 1, loss should be large and positive.
    """
    # Compute cross entropy for every predicted token
    ce = F.cross_entropy(logits.transpose(1,2), x0, reduction="none")
    # Get the mask on our tokens
    masked = (zt != x0).float()
    # Get the sum of the loss over all tokens, weighted by time
    loss = (ce * masked).sum(dim=-1) / t
    # return the loss
    return loss.mean()


# ---- Ancestral sampler -----------------------------------------------------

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

    Starting from a fully-masked sequence, iteratively predicts and unmasks
    tokens over T steps using the analytic D3PM-absorbing reverse step.

    At each step i (counting down from T-1 to 0):
        t_now  = (i + 1) / T   # time at start of step
        t_next =  i      / T   # time at end of step

        1. Run the model to get logits for x0 given zt at t_now.
        2. Sample x0_hat from the per-position categoricals.
        3. For each still-masked position, decide whether to keep it masked
           or reveal x0_hat. The probability of staying masked is t_next/t_now.
        4. Already-unmasked positions are never re-masked.

    At i=0, t_next=0 so all remaining masks are revealed (t_next/t_now = 0).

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

    Hints:
        - Start: z = torch.full((n_samples, max_len), mask_id, dtype=torch.long)
        - Use torch.no_grad() -- no gradients needed during sampling.
        - t_tensor = torch.full((n_samples,), t_now, device=device)
        - Sample from categoricals:
              x0_hat = torch.distributions.Categorical(logits=logits).sample()
        - For the keep-masked decision:
              keep_masked = torch.bernoulli(
                  torch.full_like(z.float(), t_next / t_now)
              ).bool()
          Guard against division by zero at i=0 (t_now=1/T, t_next=0):
              if t_now == 0: ratio = 0.0  else: ratio = t_next / t_now
          Or simply let it be 0.0/anything = 0.0 -- at i=0, t_next=0 so
          ratio=0 meaning everything gets unmasked.
        - Update rule (only touch currently-masked positions):
              is_masked = (z == mask_id)
              z = torch.where(is_masked & ~keep_masked, x0_hat, z)

    Smell tests (postconditions):
        - result.shape == (n_samples, max_len)
        - result.dtype == torch.long
        - (result == mask_id).sum() == 0  # no masks remaining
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