"""
Evaluation script for trained discrete diffusion model.

Generates molecules from the trained model and evaluates them against
the QM9 test set using standard molecular generation metrics.

Metrics:
    - Validity:    fraction of generated SELFIES that decode to valid molecules
                   (~100% by SELFIES grammar -- sanity check only)
    - Uniqueness:  fraction of distinct canonical SMILES among generated samples
    - Novelty:     fraction of generated molecules not in the training set
    - QED:         Quantitative Estimate of Drug-likeness histogram comparison
    - FCD:         Frechet ChemNet Distance -- distributional similarity to test set

Usage:
    python eval.py                              # evaluate with defaults
    python eval.py --n_samples 10000           # generate 10k molecules
    python eval.py --checkpoint checkpoints/best.pt
    python eval.py --T 64                      # fewer denoising steps (faster)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED, RDLogger

import selfies as sf

from data import MASK_ID, PAD_ID
from diffusion import sample
from model import build_model
from train import load_checkpoint


# Silence RDKit warnings
RDLogger.DisableLog('rdApp.*')


# ---- Conversion utilities --------------------------------------------------

def ids_to_selfies(token_ids: torch.Tensor, inv_vocab: dict[int, str],
                   pad_id: int = PAD_ID) -> str:
    """Convert a 1D tensor of token IDs to a SELFIES string.

    Args:
        token_ids: 1D tensor of token IDs, shape (L,).
        inv_vocab: Inverse vocabulary mapping ID -> token string.
        pad_id:    ID of the padding token to strip.

    Returns:
        SELFIES string with padding removed.

    Hints:
        - Strip pad tokens: [inv_vocab[i.item()] for i in token_ids if i.item() != pad_id]
        - Join the token list with "".join(tokens)
    """
    raise NotImplementedError


def selfies_to_canonical_smiles(selfies_str: str) -> str | None:
    """Convert a SELFIES string to a canonical SMILES string.

    Returns None if conversion fails at any step.

    Args:
        selfies_str: A SELFIES string.

    Returns:
        Canonical SMILES string, or None on failure.

    Hints:
        - sf.decoder(selfies_str) -> SMILES (may return None)
        - Chem.MolFromSmiles(smiles) -> mol (may return None)
        - Chem.MolToSmiles(mol) -> canonical SMILES
    """
    raise NotImplementedError


def generated_ids_to_smiles(
    token_tensor: torch.Tensor,
    inv_vocab: dict[int, str],
) -> list[str | None]:
    """Convert a batch of generated token ID tensors to canonical SMILES.

    Args:
        token_tensor: Shape (N, L) tensor of generated token IDs.
        inv_vocab:    Inverse vocabulary mapping ID -> token string.

    Returns:
        List of N canonical SMILES strings (or None for failed conversions).

    Hints:
        - Iterate over rows of token_tensor
        - Call ids_to_selfies then selfies_to_canonical_smiles for each row
    """
    raise NotImplementedError


# ---- Metrics ---------------------------------------------------------------

def compute_validity(smiles_list: list[str | None]) -> float:
    """Fraction of generated molecules that are valid.

    With SELFIES this should be ~100% -- any failures indicate a bug
    in the conversion pipeline rather than the model.

    Args:
        smiles_list: List of SMILES strings or None for failed conversions.

    Returns:
        Fraction in [0, 1].

    Hints:
        - Count non-None entries divided by total length
    """
    raise NotImplementedError


def compute_uniqueness(smiles_list: list[str | None]) -> float:
    """Fraction of valid generated molecules that are structurally distinct.

    Args:
        smiles_list: List of canonical SMILES or None.

    Returns:
        Fraction in [0, 1]. Computed over valid molecules only.

    Hints:
        - Filter out None values first
        - len(set(valid)) / len(valid)
    """
    raise NotImplementedError


def compute_novelty(
    smiles_list: list[str | None],
    train_smiles: set[str],
) -> float:
    """Fraction of valid generated molecules not in the training set.

    Args:
        smiles_list:  Generated canonical SMILES (or None).
        train_smiles: Set of canonical SMILES from the training split.

    Returns:
        Fraction in [0, 1]. Computed over valid molecules only.

    Hints:
        - Filter out None values
        - Count molecules not in train_smiles
    """
    raise NotImplementedError


def compute_qed(smiles_list: list[str | None]) -> list[float]:
    """Compute QED (drug-likeness) for each valid generated molecule.

    QED is in [0, 1]; higher is more drug-like.

    Args:
        smiles_list: Generated canonical SMILES or None.

    Returns:
        List of QED values for valid molecules only.

    Hints:
        - from rdkit.Chem import QED
        - mol = Chem.MolFromSmiles(s)
        - QED.qed(mol) -> float
        - Wrap in try/except -- QED can fail on unusual molecules
    """
    raise NotImplementedError


def compute_fcd(
    generated_smiles: list[str | None],
    test_smiles: list[str],
    device: torch.device,
) -> float:
    """Compute Frechet ChemNet Distance between generated and test molecules.

    Lower is better. DiGress achieves 0.95 on QM9 (graph model, larger).
    Expect 5-15 for a sequence model of this size.

    Args:
        generated_smiles: Generated canonical SMILES (or None).
        test_smiles:      Canonical SMILES from the test split.
        device:           torch.device for the ChemNet model.

    Returns:
        FCD score (float, lower is better).

    Hints:
        - pip install fcd_torch
        - from fcd_torch import FCD
        - fcd = FCD(device=device, n_jobs=1)
        - Filter out None values from generated_smiles first
        - fcd(generated_smiles, test_smiles) -> float
    """
    raise NotImplementedError


# ---- Training set utilities ------------------------------------------------

def load_split_smiles(
    tokens: torch.Tensor,
    idx: np.ndarray,
    inv_vocab: dict[int, str],
) -> list[str]:
    """Convert a split (train/val/test) from token IDs to canonical SMILES.

    Used to build the training-set reference for novelty, and the test-set
    reference for FCD.

    Args:
        tokens:    Full token tensor, shape (N, L).
        idx:       Index array for the split (e.g. train_idx).
        inv_vocab: Inverse vocabulary.

    Returns:
        List of canonical SMILES strings (None values filtered out).

    Hints:
        - split_tokens = tokens[idx]
        - Call generated_ids_to_smiles(split_tokens, inv_vocab)
        - Filter out None values
    """
    raise NotImplementedError


# ---- Plots -----------------------------------------------------------------

def plot_qed_histogram(
    gen_qed: list[float],
    train_qed: list[float],
    save_path: Path,
) -> None:
    """Plot overlapping QED histograms for generated vs training molecules.

    Args:
        gen_qed:    QED values for generated molecules.
        train_qed:  QED values for training molecules.
        save_path:  Path to save the figure (PNG).

    Hints:
        - plt.hist(train_qed, bins=50, alpha=0.5, label='Train', density=True)
        - plt.hist(gen_qed,   bins=50, alpha=0.5, label='Generated', density=True)
        - plt.xlabel('QED'); plt.ylabel('Density'); plt.legend()
        - plt.savefig(save_path, dpi=150, bbox_inches='tight')
        - plt.close()  -- important in scripts to avoid memory leaks
    """
    raise NotImplementedError


def plot_atom_distribution(
    gen_smiles: list[str | None],
    train_smiles: list[str],
    save_path: Path,
) -> None:
    """Bar chart comparing atom-type distributions (generated vs training).

    Args:
        gen_smiles:   Generated canonical SMILES (or None).
        train_smiles: Training set canonical SMILES.
        save_path:    Path to save the figure (PNG).

    Hints:
        - Count atom symbols using mol.GetAtoms() and atom.GetSymbol()
        - Normalize counts to fractions (divide by total atoms)
        - Plot side-by-side bars for train vs generated
        - Common QM9 atoms: C, N, O, F, H
    """
    raise NotImplementedError


# ---- Main ------------------------------------------------------------------

def evaluate(args: argparse.Namespace) -> None:
    """Load checkpoint, generate molecules, compute and print all metrics.

    Steps:
        1. Load dataset and checkpoint.
        2. Build inverse vocab and reference SMILES sets.
        3. Generate n_samples molecules using diffusion.sample().
        4. Convert to SMILES.
        5. Compute all metrics.
        6. Print summary table.
        7. Save plots.

    Args:
        args: Parsed arguments from main().

    Pseudocode for generation:
        ckpt = load_checkpoint(args.checkpoint, model)
        token_tensor = sample(
            model, n_samples=args.n_samples, max_len=max_len,
            mask_id=MASK_ID, vocab_size=vocab_size, T=args.T, device=device
        )
        gen_smiles = generated_ids_to_smiles(token_tensor, inv_vocab)

    Printing the summary:
        print(f"Validity:    {validity:.1%}")
        print(f"Uniqueness:  {uniqueness:.1%}")
        print(f"Novelty:     {novelty:.1%}")
        print(f"FCD:         {fcd:.4f}")
        print(f"QED (gen):   {np.mean(gen_qed):.4f} +/- {np.std(gen_qed):.4f}")
        print(f"QED (train): {np.mean(train_qed):.4f} +/- {np.std(train_qed):.4f}")
    """
    raise NotImplementedError


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("./checkpoints/best.pt"))
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--output_dir", type=Path, default=Path("./results"))
    parser.add_argument("--n_samples", type=int, default=10_000)
    parser.add_argument("--T", type=int, default=128,
                        help="number of denoising steps")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="generation batch size")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluate(args)


if __name__ == "__main__":
    main()