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
from rdkit import Chem, RDLogger
from collections.abc import Sequence

import selfies as sf

from data import MASK_ID, PAD_ID
from diffusion import sample
from model import build_model
from train import load_checkpoint


lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)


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
    """
    tokens = [inv_vocab[int(i.item())] for i in token_ids if int(i.item()) != pad_id]
    return "".join(tokens)


def selfies_to_canonical_smiles(selfies_str: str) -> str | None:
    """Convert a SELFIES string to a canonical SMILES string.

    Returns None if conversion fails at any step.

    Args:
        selfies_str: A SELFIES string.

    Returns:
        Canonical SMILES string, or None on failure.
    """
    try:
        smiles = sf.decoder(selfies_str)
        if not isinstance(smiles, str) or not smiles:
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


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
    """
    results = []
    for row in token_tensor:
        selfies_str = ids_to_selfies(row, inv_vocab)
        results.append(selfies_to_canonical_smiles(selfies_str))
    return results


# ---- Metrics ---------------------------------------------------------------

def compute_validity(smiles_list: list[str | None]) -> float:
    """Fraction of generated molecules that are valid.

    With SELFIES this should be ~100% -- any failures indicate a bug
    in the conversion pipeline rather than the model.

    Args:
        smiles_list: List of SMILES strings or None for failed conversions.

    Returns:
        Fraction in [0, 1].
    """
    return sum(s is not None for s in smiles_list) / len(smiles_list)


def compute_uniqueness(smiles_list: list[str | None]) -> float:
    """Fraction of valid generated molecules that are structurally distinct.

    Args:
        smiles_list: List of canonical SMILES or None.

    Returns:
        Fraction in [0, 1]. Computed over valid molecules only.
    """
    valid = [s for s in smiles_list if s is not None]
    return len(set(valid)) / len(valid)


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
    """
    valid = [s for s in smiles_list if s is not None]
    novel = sum(s not in train_smiles for s in valid)
    return novel / len(valid)


def compute_qed(smiles_list: Sequence[str | None]) -> list[float]:
    """Compute QED (drug-likeness) for each valid generated molecule.

    QED is in [0, 1]; higher is more drug-like.

    Args:
        smiles_list: Generated canonical SMILES or None.

    Returns:
        List of QED values for valid molecules only.
    """
    from rdkit.Chem import QED
    qeds = []
    for s in smiles_list:
        if s is None:
            continue
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                qeds.append(QED.qed(mol))
        except Exception:
            continue
    return qeds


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
    """
    from fcd_torch import FCD
    fcd = FCD(device=str(device), n_jobs=1)
    valid_gen = [s for s in generated_smiles if s is not None]
    return fcd(valid_gen, test_smiles)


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
    """
    split_tokens = tokens[idx]
    smiles_list = generated_ids_to_smiles(split_tokens, inv_vocab)
    return [s for s in smiles_list if s is not None]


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
    """
    plt.figure(figsize=(7, 4))
    plt.hist(train_qed, bins=50, alpha=0.5, label='Train', density=True)
    plt.hist(gen_qed,   bins=50, alpha=0.5, label='Generated', density=True)
    plt.xlabel('QED')
    plt.ylabel('Density')
    plt.title('QED Distribution: Generated vs Training')
    plt.legend()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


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
    """
    def count_atoms(smiles_iter):
        counts: dict[str, int] = {}
        for s in smiles_iter:
            if s is None:
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            for atom in mol.GetAtoms():
                sym = atom.GetSymbol()
                counts[sym] = counts.get(sym, 0) + 1
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()} if total > 0 else counts

    train_fracs = count_atoms(train_smiles)
    gen_fracs   = count_atoms(gen_smiles)

    # Union of atom types, sorted by train frequency
    all_atoms = sorted(
        set(train_fracs) | set(gen_fracs),
        key=lambda a: -train_fracs.get(a, 0)
    )

    x = np.arange(len(all_atoms))
    width = 0.35

    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, [train_fracs.get(a, 0) for a in all_atoms],
            width, label='Train', alpha=0.8)
    plt.bar(x + width / 2, [gen_fracs.get(a, 0)   for a in all_atoms],
            width, label='Generated', alpha=0.8)
    plt.xticks(x, all_atoms)
    plt.xlabel('Atom Type')
    plt.ylabel('Fraction')
    plt.title('Atom Distribution: Generated vs Training')
    plt.legend()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ---- Main ------------------------------------------------------------------

def evaluate(args: argparse.Namespace) -> None:
    """Load checkpoint, generate molecules, compute and print all metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    import pathlib
    import platform

    if platform.system() != 'Windows':
        pathlib.WindowsPath = pathlib.PosixPath

    # Load dataset
    cache_files = {"qm9": "qm9_processed.pt", "moses": "moses_processed.pt"}
    d = torch.load(args.data_dir / cache_files[args.dataset], weights_only=False)
    tokens, vocab, max_len = d['tokens'], d['vocab'], d['max_len']
    vocab_size = len(vocab)
    inv_vocab = {v: k for k, v in vocab.items()}

    # Load checkpoint config before building model
    raw_ckpt = torch.load(args.checkpoint, weights_only=False)
    cfg = raw_ckpt['config']

    model = build_model(
        vocab_size=vocab_size,
        max_len=max_len,
        d_model=cfg['d_model'],
        nhead=cfg['nhead'],
        num_layers=cfg['num_layers'],
        dim_feedforward=cfg['dim_feedforward'],
        dropout=cfg['dropout'],
    )

    ckpt = load_checkpoint(args.checkpoint, model)
    model = model.to(device).eval()
    print(f"Loaded checkpoint: step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f}")

    # 3. Build reference SMILES sets (slow ~2 min -- cache if re-running)
    print("Building reference SMILES sets (this takes ~2 min)...")
    train_smiles = set(load_split_smiles(tokens, d['train_idx'], inv_vocab))
    test_smiles  =     load_split_smiles(tokens, d['test_idx'],  inv_vocab)

    # 4. Generate molecules in batches to avoid OOM
    print(f"Generating {args.n_samples} molecules (T={args.T}, batch={args.batch_size})...")
    all_tokens = []
    for _ in range(0, args.n_samples, args.batch_size):
        batch = sample(model, args.batch_size, max_len, MASK_ID,
                       vocab_size, T=args.T, device=device)
        all_tokens.append(batch.cpu())
    token_tensor = torch.cat(all_tokens, dim=0)[:args.n_samples]

    # 5. Convert to SMILES
    gen_smiles = generated_ids_to_smiles(token_tensor, inv_vocab)

    # 6. Compute metrics
    print("Computing metrics...")
    validity   = compute_validity(gen_smiles)
    uniqueness = compute_uniqueness(gen_smiles)
    novelty    = compute_novelty(gen_smiles, train_smiles)
    gen_qed    = compute_qed(gen_smiles)
    train_qed  = compute_qed(list(train_smiles)[:10_000])  # subsample for speed
    fcd_score  = compute_fcd(gen_smiles, test_smiles, device)

    # 7. Print summary
    print(f"\nEvaluation Results ({args.n_samples} samples)")
    print("=" * 40)
    print(f"Validity:    {validity:.1%}")
    print(f"Uniqueness:  {uniqueness:.1%}")
    print(f"Novelty:     {novelty:.1%}")
    print(f"FCD:         {fcd_score:.4f}")
    print(f"QED (gen):   {np.mean(gen_qed):.4f} +/- {np.std(gen_qed):.4f}")
    print(f"QED (train): {np.mean(train_qed):.4f} +/- {np.std(train_qed):.4f}")

    # 8. Save plots
    plot_qed_histogram(gen_qed, train_qed,
                       args.output_dir / "qed_histogram.png")
    plot_atom_distribution(gen_smiles, list(train_smiles),
                           args.output_dir / "atom_distribution.png")
    print(f"\nPlots saved to {args.output_dir}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("./checkpoints/best.pt"))
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--dataset", choices=["qm9", "moses"], default="qm9",
                        help="which dataset cache to evaluate against")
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