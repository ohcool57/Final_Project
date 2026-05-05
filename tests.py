"""
Unit tests for data.py. Run after filling in each function.

Each test is small and targets exactly one function. Functions that still
raise NotImplementedError will appear as failures with that exception type
(rather than as AssertionError), so it's safe to run the suite at any
intermediate point.

Usage:
    python tests.py              # run all tests
    python tests.py canonical    # run tests whose name contains 'canonical'
"""

from __future__ import annotations

import inspect
import sys

import numpy as np
import torch

import data
from data import (
    PAD_ID,
    PAD_TOKEN,
    MASK_TOKEN,
    canonicalize_smiles,
    smiles_to_selfies,
    compute_max_len,
    filter_by_length,
    build_vocab,
    tokenize_and_pad,
    make_splits,
)


# ---- Tests for canonicalize_smiles ----------------------------------------

def test_canonicalize_idempotent():
    """Running canonicalization twice gives the same result."""
    seed = ["CCO", "c1ccccc1", "CC(=O)O"]
    once, _ = canonicalize_smiles(seed)
    twice, _ = canonicalize_smiles(once)
    assert once == twice, f"not idempotent: {once} -> {twice}"


def test_canonicalize_drops_garbage():
    """Unparseable strings are dropped; valid ones are kept."""
    seed = ["CCO", "not_a_real_molecule_xyz", "c1ccccc1"]
    kept, n_dropped = canonicalize_smiles(seed)
    assert n_dropped == 1, f"expected 1 drop, got {n_dropped}"
    assert len(kept) == 2


# ---- Tests for smiles_to_selfies ------------------------------------------

def test_selfies_round_trip_clean():
    """Common molecules round-trip without drops."""
    canonical, _ = canonicalize_smiles(["CCO", "c1ccccc1", "CC(=O)O"])
    selfies, n_dropped = smiles_to_selfies(canonical)
    assert n_dropped == 0, f"unexpected drops: {n_dropped}"
    assert all(s.startswith("[") for s in selfies), "SELFIES should start with '['"


# ---- Tests for compute_max_len --------------------------------------------

def test_compute_max_len_multiple_of_four():
    """MAX_LEN is always a multiple of 4 and >= 1."""
    import selfies as sf
    seed = [sf.encoder(s) for s in ["C", "CC", "CCO", "CCCC", "c1ccccc1"]]
    m = compute_max_len(seed)
    assert m % 4 == 0, f"max_len {m} is not a multiple of 4"
    assert m >= 1


# ---- Tests for filter_by_length -------------------------------------------

def test_filter_by_length_drops_long():
    """Anything strictly longer than max_len is dropped; equal-length kept."""
    import selfies as sf
    short = sf.encoder("CCO")          # 3 tokens
    long_ = sf.encoder("CCCCCCCCCC")   # 10 tokens
    kept, n_dropped = filter_by_length([short, long_, short], max_len=4)
    assert n_dropped == 1
    assert len(kept) == 2


# ---- Tests for build_vocab ------------------------------------------------

def test_vocab_special_tokens_reserved():
    """PAD has ID 0, MASK has ID 1; SELFIES tokens start at 2."""
    import selfies as sf
    seed = [sf.encoder(s) for s in ["CCO", "c1ccccc1"]]
    v = build_vocab(seed)
    assert v[PAD_TOKEN] == 0
    assert v[MASK_TOKEN] == 1
    other_ids = [i for tok, i in v.items() if tok not in (PAD_TOKEN, MASK_TOKEN)]
    assert min(other_ids) == 2
    assert sorted(other_ids) == list(range(2, 2 + len(other_ids)))


# ---- Tests for tokenize_and_pad -------------------------------------------

def test_tokenize_padding_layout():
    """Real tokens are followed by exactly PAD_ID tokens; no PAD before."""
    import selfies as sf
    s = [sf.encoder("CCO")]
    v = build_vocab(s)
    max_len = 16
    t = tokenize_and_pad(s, v, max_len)

    assert t.shape == (1, max_len)
    assert t.dtype == torch.long

    n_real = len(list(sf.split_selfies(s[0])))
    assert (t[0, :n_real] != PAD_ID).all(), "PAD found before real tokens"
    assert (t[0, n_real:] == PAD_ID).all(), "non-PAD after real tokens"


def test_tokenize_round_trip():
    """tokens -> ints -> tokens (stripping pads) recovers the original SELFIES."""
    import selfies as sf
    seed = [sf.encoder("CCO"), sf.encoder("c1ccccc1")]
    v = build_vocab(seed)
    inv_v = {i: tok for tok, i in v.items()}
    max_len = 16
    t = tokenize_and_pad(seed, v, max_len)

    for i, original in enumerate(seed):
        ids = [x for x in t[i].tolist() if x != PAD_ID]
        recovered = "".join(inv_v[x] for x in ids)
        assert recovered == original, f"mismatch: {recovered!r} vs {original!r}"


# ---- Tests for make_splits ------------------------------------------------

def test_splits_disjoint_and_complete():
    """The three index arrays partition range(n) without overlap."""
    n = 120_500
    tr, va, te = make_splits(n=n, seed=42)
    all_idx = np.concatenate([tr, va, te])
    assert len(all_idx) == n
    assert len(np.unique(all_idx)) == n, "splits overlap"
    assert np.array_equal(np.sort(all_idx), np.arange(n))


def test_splits_deterministic():
    """Same seed -> same splits."""
    a = make_splits(n=120_500, seed=42)
    b = make_splits(n=120_500, seed=42)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


# ---- Test runner ----------------------------------------------------------

def _collect_tests(pattern: str | None) -> list[tuple[str, callable]]:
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