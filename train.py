"""
Training loop for masked discrete diffusion on QM9.

Usage:
    python train.py                          # train with defaults
    python train.py --epochs 10              # train for 10 epochs
    python train.py --batch_size 128         # smaller batch
    python train.py --data_dir ./data        # custom data directory
    python train.py --checkpoint_dir ./ckpt  # custom checkpoint directory
    python train.py --sanity_check           # train on 1k molecules only

The sanity check (--sanity_check) is important: run it first and confirm
the loss decreases before committing to a full training run.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data import PAD_ID, MASK_ID
from diffusion import forward_process, mdlm_loss
from model import build_model


# ---- Learning rate schedule ------------------------------------------------

def get_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
) -> float:
    """Cosine schedule with linear warmup.

    Linearly increases from 0 to base_lr over warmup_steps, then follows
    a cosine decay from base_lr to 0 over the remaining steps.

    Args:
        step:         Current training step (0-indexed).
        warmup_steps: Number of warmup steps.
        total_steps:  Total number of training steps.
        base_lr:      Peak learning rate.

    Returns:
        Learning rate for this step.

    Hints:
        - During warmup (step < warmup_steps):
              lr = base_lr * step / warmup_steps
        - After warmup:
              progress = (step - warmup_steps) / (total_steps - warmup_steps)
              lr = base_lr * 0.5 * (1 + math.cos(math.pi * progress))

    Smell test (postcondition):
        - get_lr(0, ...) == 0.0
        - get_lr(warmup_steps, ...) == base_lr
        - get_lr(total_steps, ...) ~= 0.0
    """
    raise NotImplementedError

# ---- Validation ------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute mean MDLM loss over the validation set.

    Args:
        model:      Trained (or partially trained) denoiser.
        val_loader: DataLoader over validation token tensors.
        device:     Device to run on.

    Returns:
        Mean validation loss (float).

    Hints:
        - model.eval() before the loop, model.train() after
        - Sample t ~ Uniform(0, 1) for each batch (same as training)
        - Accumulate total loss and divide by number of batches

    Smell test (postcondition):
        - Returns a positive float
        - Should be comparable to training loss at the same step
    """
    raise NotImplementedError


# ---- Checkpoint ------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    val_loss: float,
    path: Path,
    config: dict,
) -> None:
    """Save model weights, optimizer state, and metadata to disk.

    Args:
        model:     The denoiser model.
        optimizer: The optimizer.
        step:      Current training step.
        val_loss:  Validation loss at this checkpoint.
        path:      File path to save to (e.g. checkpoint_dir / 'best.pt').
        config:    Dict of hyperparameters to save alongside weights.

    Hints:
        - torch.save({
              'model_state': model.state_dict(),
              'optimizer_state': optimizer.state_dict(),
              'step': step,
              'val_loss': val_loss,
              'config': config,
          }, path)
    """
    raise NotImplementedError


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """Load a checkpoint saved by save_checkpoint.

    Args:
        path:      Path to the checkpoint file.
        model:     Model to load weights into (modified in place).
        optimizer: If provided, load optimizer state too.

    Returns:
        The full checkpoint dict (contains step, val_loss, config).

    Hints:
        - ckpt = torch.load(path, weights_only=False)
        - model.load_state_dict(ckpt['model_state'])
    """
    raise NotImplementedError


# ---- Main training loop ----------------------------------------------------

def train(args: argparse.Namespace) -> None:
    """Full training loop.

    Steps:
        1. Load dataset from cache.
        2. Build model.
        3. Build optimizer and compute LR schedule.
        4. Training loop: for each batch, corrupt, predict, loss, step.
        5. Every val_every steps: evaluate on val set, save if best.
        6. Print a summary line every log_every steps.

    Args:
        args: Parsed arguments from main().

    Key implementation notes:
        - Device selection: use CUDA if available, else CPU.
        - Dataloader: shuffle=True for train, False for val.
        - Mixed precision: use torch.autocast if on CUDA.
        - The LR schedule updates every step (not every epoch).
        - Use torch.optim.lr_scheduler.LambdaLR with get_lr as the lambda.

    Pseudocode for one training step:
        x0 = batch[0].to(device)          # (B, L)
        t  = torch.rand(B, device=device) # ~ Uniform(0, 1)
        zt = forward_process(x0, t, MASK_ID)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=on_cuda):
            logits = model(zt, t)
            loss = mdlm_loss(logits, x0, zt, t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    Gradient clipping (clip_grad_norm_ with max_norm=1.0) is important here
    because the 1/t reweighting in mdlm_loss can produce large gradients at
    small t. Without clipping, a single unlucky batch near t=0 can destabilize
    training.
    """
    raise NotImplementedError


# ---- CLI -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])

    # Data
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--checkpoint_dir", type=Path, default=Path("./checkpoints"))

    # Model
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dim_feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    # Logging
    parser.add_argument("--log_every", type=int, default=100,
                        help="print training loss every N steps")
    parser.add_argument("--val_every", type=int, default=500,
                        help="evaluate on val set every N steps")

    # Debugging
    parser.add_argument("--sanity_check", action="store_true",
                        help="train on 1k molecules only (smoke test)")

    args = parser.parse_args()
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train(args)


if __name__ == "__main__":
    main()