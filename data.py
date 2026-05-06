"""
QM9 -> SELFIES -> tensors data pipeline.

Pipeline stages:
    1. Load QM9 SMILES (from local cache or HTTP).
    2. Canonicalize via RDKit (drop unparseable).
    3. Convert to SELFIES with round-trip check (drop on any failure).
    4. Compute MAX_LEN as the 99.5th percentile of token counts,
       rounded UP to the nearest multiple of 4.
    5. Drop sequences longer than MAX_LEN (no truncation).
    6. Build vocab over the full kept set (PAD=0, MASK=1, then alphabetical).
    7. Tokenize and pad to a (N, MAX_LEN) torch.long tensor.
    8. Make a deterministic train/val/test split.
    9. Cache everything to disk.

Usage:
    python data.py                    # build (or load from cache)
    python data.py --rebuild          # force a clean rebuild
    python data.py --data_dir /tmp/d  # use a different cache directory
"""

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


# ---- Constants -------------------------------------------------------------

PAD_TOKEN = "[PAD]"
MASK_TOKEN = "[MASK]"
PAD_ID = 0
MASK_ID = 1
SPECIAL_TOKENS = [PAD_TOKEN, MASK_TOKEN]  # index in this list == reserved ID

QM9_DEFAULT_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm9.csv"

DEFAULT_TRAIN_SIZE = 110_000
DEFAULT_VAL_SIZE = 10_000
DEFAULT_SEED = 42
LENGTH_PERCENTILE = 99.5

CACHE_FILENAME = "qm9_processed.pt"
RAW_FILENAME = "qm9.csv"

# MOSES constants
MOSES_CACHE_FILENAME = "moses_processed.pt"
MOSES_SUBSAMPLE = 250_000   # draw from ~1.58M; keeps T4 training in a few hours
MOSES_TRAIN_SIZE = 200_000
MOSES_VAL_SIZE = 25_000     # test = remainder (~25k)
MOSES_URL = "https://media.githubusercontent.com/media/molecularsets/moses/master/data/train.csv"
MOSES_RAW_FILENAME = "moses_train.csv"


# ---- Data structures -------------------------------------------------------

@dataclass
class Manifest:
    """Stats and config for a built dataset. Saved alongside the tensors so
    that we can later print drop rates / reproduce the build / dump to JSON
    for the writeup."""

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
    source: str = "qm9"  # 'qm9' or 'moses'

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


# ---- Pipeline functions ----------------------------------------------------

def download_or_load_qm9(data_dir: Path, url: str = QM9_DEFAULT_URL) -> list[str]:
    """Download the QM9 CSV if not present; return its 'smiles' column.

    Looks for {data_dir}/qm9.csv. If absent, downloads from `url`.
    The CSV is ~17 MB and has a 'smiles' column among others; we
    ignore everything except that column.

    Args:
        data_dir: directory to read/write the cached CSV.
        url: HTTP URL for the QM9 CSV.

    Returns:
        List of ~134k raw SMILES strings (no canonicalization yet).

    Hints:
        - urllib.request.urlretrieve(url, dest) for the download.
        - pandas.read_csv() and ['smiles'].tolist().
        - Print one line confirming download or cache hit.

    Smell test (postcondition):
        - len(result) > 100_000
        - all(isinstance(s, str) and len(s) > 0 for s in result)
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

    Hints:
        - from rdkit import Chem
        - mol = Chem.MolFromSmiles(s)            # returns None on failure
        - canonical = Chem.MolToSmiles(mol)      # always non-None when mol is
        - Suppress RDKit's chatty warnings:
            from rdkit import RDLogger
            RDLogger.DisableLog('rdApp.*')

    Smell test (postcondition):
        - n_dropped < 0.01 * len(smiles_list)   # QM9 is clean; <1% drop expected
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

    For each SMILES s:
        1. Try sf.encoder(s) -> selfies string. Drop on any exception.
        2. Try sf.decoder(selfies) -> recovered SMILES. Drop on any exception.
        3. Re-canonicalize the recovered SMILES via RDKit and compare to s.
           Drop on mismatch.

    Step 3 catches silent grammar mismatches. They are rare but they happen
    with SELFIES versions that disagree on minor edge cases.

    Args:
        smiles_list: canonical SMILES (output of canonicalize_smiles).

    Returns:
        (selfies_list, n_dropped). Order preserved among kept items.

    Hints:
        - import selfies as sf
        - sf.encoder(...) can raise sf.EncoderError or other exceptions.
        - sf.decoder(...) can also raise; wrap in try/except as well.

    Smell test (postcondition):
        - n_dropped < 0.02 * len(smiles_list)
        - all(s.startswith("[") for s in result)  # SELFIES tokens are bracketed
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

    Counts tokens (NOT characters) in each SELFIES string via
    sf.split_selfies, takes the `percentile`-th percentile, and rounds
    UP to the next multiple of 4 for tensor-core friendliness.

    Args:
        selfies_list: list of SELFIES.
        percentile: 99.5 by default. Lower values drop more molecules later.

    Returns:
        max_len: int, multiple of 4, >= 1.

    Hints:
        - import selfies as sf
        - tokens = list(sf.split_selfies(s))
        - np.percentile(lengths, percentile) gives a float; ceil to int,
          then round up to next multiple of 4.

    Smell test (postcondition):
        - max_len % 4 == 0
        - max_len >= 1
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

    Truncation is forbidden: a truncated SELFIES does not in general decode
    to a valid sub-molecule because of how ring-closure and branch tokens
    reference earlier positions. Always drop, never truncate.

    Args:
        selfies_list: SELFIES strings.
        max_len: hard cap from compute_max_len.

    Returns:
        (kept, n_dropped). Order preserved among kept items.

    Smell test (postcondition):
        - For every s in kept: len(list(sf.split_selfies(s))) <= max_len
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

    Vocab maps token string -> integer ID. Reserved IDs:
        0 -> [PAD]
        1 -> [MASK]
    All distinct SELFIES tokens (collected via sf.split_selfies across the
    whole dataset) are sorted alphabetically and assigned IDs starting at 2.

    NOTE: We deliberately build vocab from ALL splits rather than only train.
    Reasons:
      (a) QM9's token alphabet is small (~25-30); train-only vs full vocab
          differ by zero or one token in practice.
      (b) Full-data vocab is independent of the random split, which means
          changing the seed does not change vocab IDs - simpler reproducibility.
    The cost is that we cannot use this code to study OOV generalization,
    which we are not trying to do.

    Args:
        selfies_list: full list of SELFIES (all splits).

    Returns:
        dict[str, int]. Iteration order is: PAD, MASK, then alphabetical.

    Smell test (postcondition):
        - vocab[PAD_TOKEN] == 0
        - vocab[MASK_TOKEN] == 1
        - All other IDs are >= 2 and form a contiguous range.
        - len(vocab) == 2 + (number of unique SELFIES tokens in the dataset).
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

    Padding is RIGHT-padding with PAD_ID. If a token is not in vocab, this
    function raises KeyError - failing loudly is preferable to silent UNK
    substitution. With the full-data vocab from build_vocab(), this should
    be unreachable; if it fires, the pipeline has a bug.

    Args:
        selfies_list: SELFIES strings, all with token count <= max_len.
        vocab: token -> ID map from build_vocab.
        max_len: padded sequence length (multiple of 4).

    Returns:
        torch.LongTensor of shape (len(selfies_list), max_len).

    Smell test (postcondition):
        - result.shape == (len(selfies_list), max_len)
        - result.dtype == torch.long
        - 0 <= result.min() and result.max() < len(vocab)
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

    Generates a permutation of range(n) using `seed`, then slices:
        train = first train_size indices
        val   = next val_size indices
        test  = the remainder

    Args:
        n: total number of items (after all filtering).
        train_size: number of training examples.
        val_size: number of validation examples.
        seed: RNG seed for reproducibility.

    Returns:
        (train_idx, val_idx, test_idx). Each is a SORTED np.ndarray of int64
        (sorted purely for nicer downstream indexing - the underlying sample
        is still random).

    Preconditions:
        n > train_size + val_size  # need at least one test example.

    Smell tests (postconditions):
        - The three arrays are pairwise disjoint.
        - np.sort(np.concatenate([tr, va, te])) == np.arange(n)
        - Re-running with the same seed gives identical splits.
    """

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    train_idx = np.sort(perm[0:train_size])
    val_idx = np.sort(perm[train_size:train_size+val_size])
    test_idx = np.sort(perm[train_size+val_size:])
    return (train_idx, val_idx, test_idx)


# ---- Top-level orchestration ----------------------------------------------

def build_dataset(
    data_dir: Path,
    force_rebuild: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Top-level entry point. Build the dataset, or load from cache.

    On a clean build this runs the entire pipeline and saves
    {data_dir}/qm9_processed.pt as a torch.save'd dict containing:
        'tokens':     torch.LongTensor (N, max_len)
        'train_idx':  np.ndarray
        'val_idx':    np.ndarray
        'test_idx':   np.ndarray
        'vocab':      dict[str, int]
        'manifest':   dict (asdict(Manifest))
        'max_len':    int   (also in manifest, duplicated for convenience)

    Subsequent calls without --rebuild should return in well under a second.

    Args:
        data_dir: directory for both raw CSV and processed cache.
        force_rebuild: if True, ignore cache and rebuild from scratch.
        seed: RNG seed for the split.

    Returns:
        dict with the keys listed above.

    Hints:
        - data_dir.mkdir(parents=True, exist_ok=True)
        - Cache check: (data_dir / CACHE_FILENAME).exists()
        - Use torch.save / torch.load with weights_only=False (we have
          a vocab dict and Manifest in there).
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


# ---- MOSES pipeline --------------------------------------------------------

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

    Runs the same pipeline as build_dataset but sourced from MOSES:
        1. Load and subsample MOSES training SMILES via molsets API.
        2. Canonicalize via RDKit.
        3. Convert to SELFIES with round-trip check.
        4. Compute max_len at 99.5th percentile.
        5. Filter by length.
        6. Build vocab.
        7. Tokenize and pad.
        8. Make train/val/test split.
        9. Cache to {data_dir}/moses_processed.pt.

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


# ---- CLI ------------------------------------------------------------------

def _print_summary(d: dict) -> None:
    """Pretty-print the manifest and final shapes after a build or load.

    Should produce output similar to:

        QM9 dataset summary
        -------------------
        Raw molecules:               133,885
        After RDKit canonicalize:    133,712  (-173,  0.13%)
        After SELFIES round-trip:    133,489  (-223,  0.17%)
        After length filter (<=36):  133,201  (-288,  0.22%)

        Splits: train=110,000  val=10,000  test=13,201
        max_len: 36
        vocab_size: 28

    Implementation is straightforward formatted printing from d['manifest'].
    """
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