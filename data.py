from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import math

import numpy as np
import torch

import pandas as pd
from rdkit import Chem, RDLogger
import selfies as sf

from urllib.request import urlretrieve

PAD_TOKEN = "[PAD]"
MASK_TOKEN = "[MASK]"
PAD_ID = 0
MASK_ID = 1
SPECIAL_TOKENS = [PAD_TOKEN, MASK_TOKEN]

QM9_DEFAULT_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm9.csv"

DEFAULT_TRAIN_SIZE = 110_000
DEFAULT_VAL_SIZE = 10_000
DEFAULT_SEED = 42
LENGTH_PERCENTILE = 99.5

CACHE_FILENAME = "qm9_processed.pt"
RAW_FILENAME = "qm9.csv"

# MOSES constants
MOSES_CACHE_FILENAME = "moses_processed.pt"
MOSES_SUBSAMPLE = 250_000
MOSES_TRAIN_SIZE = 200_000
MOSES_VAL_SIZE = 25_000
MOSES_URL = "https://media.githubusercontent.com/media/molecularsets/moses/master/data/train.csv"
MOSES_RAW_FILENAME = "moses_train.csv"


@dataclass
class Manifest:
    n_raw: int
    n_after_canonical: int
    n_after_selfies: int
    n_after_length_filter: int
    n_train: int
    n_val: int
    n_test: int
    max_len: int
    vocab_size: int
    seed: int
    qm9_url: str
    source: str = "qm9"

    def summary(self) -> str:
        def drop_str(before: int, after: int) -> str:
            n = before - after
            pct = n / before * 100 if before > 0 else 0
            return f"(-{n:,}, {pct:.2f}%)"

        lines = [
            "",
            f"{self.source.upper()} dataset summary",
            "-------------------",
            f"{'Raw molecules:':<32} {self.n_raw:>10,}",
            f"{'After RDKit canonicalize:':<32} {self.n_after_canonical:>10,}  "
            f"{drop_str(self.n_raw, self.n_after_canonical)}",
            f"{'After SELFIES round-trip:':<32} {self.n_after_selfies:>10,}  "
            f"{drop_str(self.n_after_canonical, self.n_after_selfies)}",
            f"{'After length filter (<=' + str(self.max_len) + '):':<32} "
            f"{self.n_after_length_filter:>10,}  "
            f"{drop_str(self.n_after_selfies, self.n_after_length_filter)}",
            "",
            f"Splits:  train={self.n_train:,}   val={self.n_val:,}   test={self.n_test:,}",
            f"max_len:    {self.max_len}",
            f"vocab_size: {self.vocab_size}",
            "",
        ]
        return "\n".join(lines)

def download_or_load_qm9(data_dir: Path, url: str = QM9_DEFAULT_URL) -> list[str]:
    """Download the QM9 CSV if not present; return its 'smiles' column.

    Args:
        data_dir: directory to read/write the cached CSV.
        url: HTTP URL for the QM9 CSV.

    Returns:
        List of ~134k raw SMILES strings (no canonicalization yet).
    """
    dest = data_dir / RAW_FILENAME
    if not dest.exists():
        urlretrieve(url, str(dest))
    df = pd.read_csv(dest)
    return df['smiles'].tolist()

def canonicalize_smiles(smiles_list: list[str]) -> tuple[list[str], int]:
    """Round-trip every SMILES through RDKit; drop unparseable ones.

    Args:
        smiles_list: raw SMILES from QM9.

    Returns:
        (canonical_smiles, n_dropped). The output list is shorter than
        the input by exactly n_dropped. Order is preserved among kept items.
    """
    RDLogger.DisableLog('rdApp.*')
    canonical_list = [] 
    n_dropped = 0
    for s in smiles_list:
        canonical = canonicalize_single_smiles(s)
        if canonical is not None:
            canonical_list.append(canonical)
        else:
            n_dropped = n_dropped + 1
    return (canonical_list, n_dropped)

def canonicalize_single_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        canonical = Chem.MolToSmiles(mol)
        return canonical
    else:
        return None

def smiles_to_selfies(smiles_list: list[str]) -> tuple[list[str], int]:
    """Convert canonical SMILES to SELFIES with round-trip validation.

    Args:
        smiles_list: canonical SMILES (output of canonicalize_smiles).

    Returns:
        (selfies_list, n_dropped). Order preserved among kept items.
    """
    selfies_list = []
    n_dropped = 0
    for s in smiles_list:
        try:
            selfies_s = sf.encoder(s)
            smiles_recovered = sf.decoder(selfies_s)
            if not isinstance(smiles_recovered, str):
                n_dropped = n_dropped + 1
                continue
            recanon = canonicalize_single_smiles(smiles_recovered)
            if s != recanon:
                n_dropped = n_dropped + 1
                continue
            else:
                selfies_list.append(selfies_s)
        except Exception:
            n_dropped = n_dropped + 1
    return (selfies_list, n_dropped)

def compute_max_len(
    selfies_list: list[str],
    percentile: float = LENGTH_PERCENTILE,
) -> int:
    """Determine the padding length.

    Args:
        selfies_list: list of SELFIES.
        percentile: 99.5 by default. Lower values drop more molecules later.

    Returns:
        max_len: int, multiple of 4, >= 1.
    """
    lengths = []
    for s in selfies_list:
        tokens = list(sf.split_selfies(s))
        lengths.append(len(tokens))
    return math.ceil(np.percentile(lengths, percentile) / 4) * 4

def filter_by_length(
    selfies_list: list[str],
    max_len: int,
) -> tuple[list[str], int]:
    """Drop SELFIES whose token count exceeds max_len.

    Args:
        selfies_list: SELFIES strings.
        max_len: hard cap from compute_max_len.

    Returns:
        (kept, n_dropped). Order preserved among kept items.
    """
    kept = []
    n_dropped = 0
    for s in selfies_list:
        if len(list(sf.split_selfies(s))) <= max_len:
            kept.append(s)
        else:
            n_dropped += 1
    return (kept, n_dropped)

def build_vocab(selfies_list: list[str]) -> dict[str, int]:
    """Build the token vocabulary.
    
    Args:
        selfies_list: full list of SELFIES (all splits).

    Returns:
        dict[str, int]. Iteration order is: PAD, MASK, then alphabetical.
    """
    vocab = {PAD_TOKEN: PAD_ID, MASK_TOKEN: MASK_ID}
    all_tokens = set()
    for s in selfies_list:
        for token in sf.split_selfies(s):
            all_tokens.add(token)
    for token in sorted(all_tokens):
        vocab[token] = len(vocab)
    return vocab

def tokenize_and_pad(
    selfies_list: list[str],
    vocab: dict[str, int],
    max_len: int,
) -> torch.Tensor:
    """Convert each SELFIES string to a padded integer tensor.

    Args:
        selfies_list: SELFIES strings, all with token count <= max_len.
        vocab: token -> ID map from build_vocab.
        max_len: padded sequence length (multiple of 4).

    Returns:
        torch.LongTensor of shape (len(selfies_list), max_len).
    """
    tokens = torch.zeros((len(selfies_list), max_len), dtype = torch.long)
    for i, s in enumerate(selfies_list):
        for j, token in enumerate(sf.split_selfies(s)):
            tokens[i,j] = vocab[token]
    return tokens

def make_splits(
    n: int,
    train_size: int = DEFAULT_TRAIN_SIZE,
    val_size: int = DEFAULT_VAL_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic train/val/test split into disjoint index arrays.

    Args:
        n: total number of items (after all filtering).
        train_size: number of training examples.
        val_size: number of validation examples.
        seed: RNG seed for reproducibility.

    Returns:
        (train_idx, val_idx, test_idx). Each is a SORTED np.ndarray of int64
        (sorted purely for nicer downstream indexing - the underlying sample
        is still random).
    """

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    train_idx = np.sort(perm[0:train_size])
    val_idx = np.sort(perm[train_size:train_size+val_size])
    test_idx = np.sort(perm[train_size+val_size:])
    return (train_idx, val_idx, test_idx)

def build_dataset(
    data_dir: Path,
    force_rebuild: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Top-level entry point. Build the dataset, or load from cache.

    Args:
        data_dir: directory for both raw CSV and processed cache.
        force_rebuild: if True, ignore cache and rebuild from scratch.
        seed: RNG seed for the split.

    Returns:
        dict with the keys listed above.
    """
    cache_path = data_dir / CACHE_FILENAME
    print (cache_path)
    if cache_path.exists() and not force_rebuild:
        return torch.load(cache_path, weights_only=False)
    raw_smiles = download_or_load_qm9(data_dir)
    n_raw = len(raw_smiles)
    canon_smiles, _ = canonicalize_smiles(raw_smiles)
    selfies, _ = smiles_to_selfies(canon_smiles)
    max_len = compute_max_len(selfies)
    filtered_selfies, _ = filter_by_length(selfies, max_len)
    vocab = build_vocab(filtered_selfies)
    tokens = tokenize_and_pad(filtered_selfies, vocab, max_len)
    (train_idx, val_idx, test_idx) = make_splits(len(filtered_selfies))
    manifest = Manifest(
        n_raw = n_raw,
        n_after_canonical = len(canon_smiles),
        n_after_selfies = len(selfies),
        n_after_length_filter = len(filtered_selfies),
        n_train = len(train_idx),
        n_val=len(val_idx),
        n_test=len(test_idx),
        max_len=max_len,
        vocab_size=len(vocab),
        seed=seed,
        qm9_url=QM9_DEFAULT_URL,
    )
    d = {
        'tokens':    tokens,
        'train_idx': train_idx,
        'val_idx':   val_idx,
        'test_idx':  test_idx,
        'vocab':     vocab,
        'manifest':  asdict(manifest),
        'max_len':   max_len,
    }
    torch.save(d, cache_path)
    return d

def download_or_load_moses(
    data_dir: Path,
    subsample: int = MOSES_SUBSAMPLE,
    seed: int = DEFAULT_SEED,
) -> list[str]:
    dest = data_dir / MOSES_RAW_FILENAME
    if not dest.exists():
        print(f"Downloading MOSES train CSV (~50MB)...")
        urlretrieve(MOSES_URL, str(dest))
    df = pd.read_csv(dest)
    all_smiles = df['SMILES'].tolist()
    print(f"MOSES train set: {len(all_smiles):,} molecules. "
          f"Subsampling {subsample:,}...")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_smiles), size=min(subsample, len(all_smiles)),
                     replace=False)
    return [all_smiles[i] for i in sorted(idx)]

def build_dataset_moses(
    data_dir: Path,
    force_rebuild: bool = False,
    seed: int = DEFAULT_SEED,
    subsample: int = MOSES_SUBSAMPLE,
    train_size: int = MOSES_TRAIN_SIZE,
    val_size: int = MOSES_VAL_SIZE,
) -> dict:
    """Build (or load from cache) the MOSES dataset.

    Args:
        data_dir:    Directory for cache file.
        force_rebuild: Ignore cache and rebuild from scratch.
        seed:        RNG seed for subsample and split.
        subsample:   How many MOSES molecules to draw.
        train_size:  Training split size.
        val_size:    Validation split size.

    Returns:
        dict with keys: tokens, train_idx, val_idx, test_idx, vocab,
        manifest, max_len. Same schema as build_dataset.
    """
    cache_path = data_dir / MOSES_CACHE_FILENAME
    print(cache_path)
    if cache_path.exists() and not force_rebuild:
        return torch.load(cache_path, weights_only=False)

    raw_smiles = download_or_load_moses(data_dir=data_dir, subsample=subsample, seed=seed)
    n_raw = len(raw_smiles)
    canon_smiles, _ = canonicalize_smiles(raw_smiles)
    selfies, _ = smiles_to_selfies(canon_smiles)
    max_len = compute_max_len(selfies)
    filtered_selfies, _ = filter_by_length(selfies, max_len)
    vocab = build_vocab(filtered_selfies)
    tokens = tokenize_and_pad(filtered_selfies, vocab, max_len)
    train_idx, val_idx, test_idx = make_splits(
        len(filtered_selfies), train_size=train_size, val_size=val_size,
        seed=seed,
    )
    manifest = Manifest(
        n_raw=n_raw,
        n_after_canonical=len(canon_smiles),
        n_after_selfies=len(selfies),
        n_after_length_filter=len(filtered_selfies),
        n_train=len(train_idx),
        n_val=len(val_idx),
        n_test=len(test_idx),
        max_len=max_len,
        vocab_size=len(vocab),
        seed=seed,
        qm9_url="",
        source="moses",
    )
    d = {
        'tokens':    tokens,
        'train_idx': train_idx,
        'val_idx':   val_idx,
        'test_idx':  test_idx,
        'vocab':     vocab,
        'manifest':  asdict(manifest),
        'max_len':   max_len,
    }
    torch.save(d, cache_path)
    return d

def _print_summary(d: dict) -> None:
    m = d['manifest']
    manifest = Manifest(**m)
    print(manifest.summary())
    print(f"Tokens tensor shape: {list(d['tokens'].shape)}")

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--data_dir", type=Path, default=Path("./data"),
                        help="cache directory for raw CSV + processed tensors")
    parser.add_argument("--rebuild", action="store_true",
                        help="ignore cache and rebuild from scratch")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="RNG seed for the train/val/test split")
    parser.add_argument("--dataset", choices=["qm9", "moses"], default="qm9",
                        help="which dataset to build (default: qm9)")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "moses":
        d = build_dataset_moses(args.data_dir, force_rebuild=args.rebuild,
                                seed=args.seed)
    else:
        d = build_dataset(args.data_dir, force_rebuild=args.rebuild,
                          seed=args.seed)
    _print_summary(d)

if __name__ == "__main__":
    main()