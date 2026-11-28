"""Prose documents for rung 2 (WikiText-103, token level).

A split of `Salesforce/wikitext`, config `wikitext-103-raw-v1`, is tokenised line by line (every line of the raw split
encoded on its own, without special tokens) and the lines' tokens are concatenated into one stream. Tokenising per
line makes every token position independent of where tokenisation started, so "the last N tokens" is well defined.
Documents are consecutive, non-overlapping cuts of n_windows * WINDOW tokens.

  training documents   the `train` stream minus its last HELDOUT_TOKENS tokens, in a seeded random order
  held-out prose       the last HELDOUT_TOKENS tokens of `train`: never trained on, never evaluated during development
  development prose    the `validation` stream, cut the same way, in order

The token stream of a split is cached as .npy under $NAPLM_CACHE (default ~/.cache/naplm), because tokenising the
train split takes a few minutes.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .facts import WINDOW, _tokenizer

DATASET, CONFIG = "Salesforce/wikitext", "wikitext-103-raw-v1"
HELDOUT_TOKENS = 2_500_000
CALIBRATION_DOCS = 4


def _cache_dir() -> Path:
    return Path(os.environ.get("NAPLM_CACHE", Path.home() / ".cache" / "naplm"))


@lru_cache(maxsize=None)
def stream_ids(split: str) -> np.ndarray:
    """The whole split as one int32 token stream (lines tokenised separately, then concatenated)."""
    from .core import MODEL_REVISION

    path = _cache_dir() / f"wt103_{split}_{MODEL_REVISION[:8]}.npy"
    if path.exists():
        return np.load(path)
    from datasets import load_dataset

    text = load_dataset(DATASET, CONFIG, split=split)["text"]
    tok, parts = _tokenizer(), []
    for i in range(0, len(text), 20000):
        enc = tok(text[i : i + 20000], add_special_tokens=False)["input_ids"]
        parts.append(np.fromiter((t for line in enc for t in line), dtype=np.int32))
    ids = np.concatenate(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, ids)
    os.replace(tmp, path)
    return ids


def doc_len(n_windows: int) -> int:
    return n_windows * WINDOW


# ----------------------------------------------------------------------------- training

def train_cut() -> int:
    """First token of the held-out tail of the train stream. No training document reaches it."""
    return len(stream_ids("train")) - HELDOUT_TOKENS


def n_train_docs(n_windows: int) -> int:
    return train_cut() // doc_len(n_windows)


def train_doc(n_windows: int, k: int) -> np.ndarray:
    """Training document k (in stream order): tokens [k*L, (k+1)*L) of the train stream, all before the tail."""
    L = doc_len(n_windows)
    if not 0 <= k < n_train_docs(n_windows) or (k + 1) * L > train_cut():
        raise IndexError(f"training document {k} would reach the held-out tail")
    return stream_ids("train")[k * L : (k + 1) * L]


def train_order(n_windows: int, seed: int) -> np.ndarray:
    """The order in which training documents are visited: a permutation seeded by `seed` alone."""
    return np.random.default_rng([2, seed]).permutation(n_train_docs(n_windows))


def calibration_docs(n_windows: int, n: int = CALIBRATION_DOCS) -> list[np.ndarray]:
    """The documents the gates' fixed per-dimension scale is measured on: the first n training documents."""
    return [train_doc(n_windows, k) for k in range(n)]


# ----------------------------------------------------------------------------- evaluation

def dev_prose_docs(n_windows: int) -> list[np.ndarray]:
    """Development prose: the validation stream cut into consecutive documents (the last partial one dropped)."""
    ids, L = stream_ids("validation"), doc_len(n_windows)
    return [ids[k * L : (k + 1) * L] for k in range(len(ids) // L)]


def heldout_prose_docs(n_windows: int) -> list[np.ndarray]:
    """Held-out prose: the last HELDOUT_TOKENS tokens of the train stream, cut into consecutive documents.
    For the held-out run only. Not used during development."""
    ids, L, cut = stream_ids("train"), doc_len(n_windows), train_cut()
    return [ids[cut + k * L : cut + (k + 1) * L] for k in range(HELDOUT_TOKENS // L)]
