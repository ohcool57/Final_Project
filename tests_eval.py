"""
Unit tests for eval.py.

Tests cover the conversion utilities and metric functions. The main
evaluate() function is not unit tested here -- run eval.py directly
with a trained checkpoint to test it end to end.

Usage:
    python tests_eval.py              # run all tests
    python tests_eval.py validity     # run tests matching 'validity'
"""

from __future__ import annotations

import inspect
import sys

import numpy as np
import torch

from eval import (
    ids_to_selfies,
    selfies_to_canonical_smiles,
    generated_ids_to_smiles,
    compute_validity,
    compute_uniqueness,
    compute_novelty,
    compute_qed,
)
from data import PAD_ID, MASK_ID

import selfies as sf

# ---- Fixtures --------------------------------------------------------------

VOCAB = {
    "[PAD]": 0, "[MASK]": 1,
    "[C]": 2, "[=C]": 3, "[N]": 4, "[O]": 5, "[F]": 6,
    "[Branch1]": 7, "[Branch2]": 8, "[Ring1]": 9,
    "[=O]": 10, "[#N]": 11,
}
INV_VOCAB = {v: k for k, v in VOCAB.items()}

# ethanol: [C][C][O]
ETHANOL_IDS = torch.tensor([2, 2, 5, 0, 0, 0])  # [C][C][O][PAD][PAD][PAD]
ETHANOL_SELFIES = "[C][C][O]"
ETHANOL_SMILES = "CCO"


# ---- ids_to_selfies --------------------------------------------------------

def test_ids_to_selfies_basic():
    """Converts token IDs to SELFIES string, stripping PAD."""
    result = ids_to_selfies(ETHANOL_IDS, INV_VOCAB)
    assert result == ETHANOL_SELFIES, f"expected {ETHANOL_SELFIES!r}, got {result!r}"


def test_ids_to_selfies_no_pad():
    """Works correctly when no padding present."""
    ids = torch.tensor([2, 2, 5])
    result = ids_to_selfies(ids, INV_VOCAB)
    assert result == "[C][C][O]"


def test_ids_to_selfies_all_pad():
    """All-PAD sequence returns empty string."""
    ids = torch.tensor([0, 0, 0])
    result = ids_to_selfies(ids, INV_VOCAB)
    assert result == "", f"expected empty string, got {result!r}"


# ---- selfies_to_canonical_smiles -------------------------------------------

def test_selfies_to_smiles_valid():
    """Valid SELFIES converts to canonical SMILES."""
    result = selfies_to_canonical_smiles(ETHANOL_SELFIES)
    assert result == ETHANOL_SMILES, f"expected {ETHANOL_SMILES!r}, got {result!r}"


def test_selfies_to_smiles_invalid():
    """Garbage string returns None, not an exception."""
    result = selfies_to_canonical_smiles("not_valid_selfies")
    assert result is None, f"expected None for invalid input, got {result!r}"


def test_selfies_to_smiles_empty():
    """Empty string returns None."""
    result = selfies_to_canonical_smiles("")
    assert result is None


# ---- generated_ids_to_smiles -----------------------------------------------

def test_generated_ids_to_smiles_shape():
    """Returns a list of length N for input of shape (N, L)."""
    tensor = ETHANOL_IDS.unsqueeze(0).expand(4, -1)
    result = generated_ids_to_smiles(tensor, INV_VOCAB)
    assert len(result) == 4, f"expected 4 results, got {len(result)}"


def test_generated_ids_to_smiles_correct():
    """Each row converts correctly."""
    tensor = ETHANOL_IDS.unsqueeze(0).expand(3, -1).clone()
    result = generated_ids_to_smiles(tensor, INV_VOCAB)
    assert all(s == ETHANOL_SMILES for s in result), \
        f"unexpected SMILES: {result}"


# ---- compute_validity ------------------------------------------------------

def test_validity_all_valid():
    """All non-None entries -> 1.0."""
    assert compute_validity(["CCO", "CC", "c1ccccc1"]) == 1.0


def test_validity_some_none():
    """None entries count as invalid."""
    result = compute_validity(["CCO", None, "CC", None])
    assert abs(result - 0.5) < 1e-6, f"expected 0.5, got {result}"


def test_validity_all_none():
    """All None -> 0.0."""
    assert compute_validity([None, None]) == 0.0


# ---- compute_uniqueness ----------------------------------------------------

def test_uniqueness_all_unique():
    """All distinct SMILES -> 1.0."""
    assert compute_uniqueness(["CCO", "CC", "c1ccccc1"]) == 1.0


def test_uniqueness_all_same():
    """All identical SMILES -> low uniqueness."""
    result = compute_uniqueness(["CCO", "CCO", "CCO"])
    assert abs(result - 1/3) < 1e-6


def test_uniqueness_ignores_none():
    """None values are excluded from uniqueness calculation."""
    result = compute_uniqueness(["CCO", None, "CCO", None])
    assert abs(result - 0.5) < 1e-6


# ---- compute_novelty -------------------------------------------------------

def test_novelty_all_novel():
    """All generated molecules outside train set -> 1.0."""
    train = {"c1ccccc1", "CC"}
    result = compute_novelty(["CCO", "CCCO"], train)
    assert result == 1.0


def test_novelty_none_novel():
    """All generated molecules in train set -> 0.0."""
    train = {"CCO", "CC"}
    result = compute_novelty(["CCO", "CC"], train)
    assert result == 0.0


def test_novelty_mixed():
    """Half novel -> 0.5."""
    train = {"CCO"}
    result = compute_novelty(["CCO", "CCCO"], train)
    assert abs(result - 0.5) < 1e-6


def test_novelty_ignores_none():
    """None values excluded from novelty calculation."""
    train = {"CCO"}
    result = compute_novelty(["CCO", None, "CCCO", None], train)
    assert abs(result - 0.5) < 1e-6


# ---- compute_qed -----------------------------------------------------------

def test_qed_range():
    """QED values are in [0, 1]."""
    smiles = ["CCO", "c1ccccc1", "CC(=O)O"]
    qeds = compute_qed(smiles)
    assert len(qeds) == 3
    assert all(0.0 <= q <= 1.0 for q in qeds), f"QED out of range: {qeds}"


def test_qed_ignores_none():
    """None values are excluded."""
    smiles = ["CCO", None, "CC"]
    qeds = compute_qed(smiles)
    assert len(qeds) == 2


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
        print(f"No tests matched {pattern!r}")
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