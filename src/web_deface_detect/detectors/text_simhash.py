"""Deterministic 64-bit Charikar SimHash (ACM STOC 2002) and word k-shingle Jaccard (Broder 1997)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z0-9\u00c0-\u024f\u1e00-\u1eff]+", re.IGNORECASE)
_SIMHASH_BITS = 64


def tokenize_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text or "")]


def build_word_shingles(text: str, k: int = 3) -> list[str]:
    tokens = tokenize_words(text)
    if not tokens:
        return []
    if len(tokens) < k:
        return [" ".join(tokens)]
    return [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]


def _hash64(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def compute_simhash(text: str, *, k: int = 3) -> int:
    """Compute deterministic 64-bit Charikar SimHash over weighted word k-shingles."""
    shingles = build_word_shingles(text, k=k)
    if not shingles:
        return 0

    weights = [0] * _SIMHASH_BITS
    for shingle, freq in Counter(shingles).items():
        h = _hash64(shingle)
        for bit in range(_SIMHASH_BITS):
            if (h >> bit) & 1:
                weights[bit] += freq
            else:
                weights[bit] -= freq

    fp = 0
    for bit in range(_SIMHASH_BITS):
        if weights[bit] > 0:
            fp |= 1 << bit
    return fp


def simhash_distance(hash_a: int, hash_b: int) -> int:
    """Hamming distance between two 64-bit SimHash fingerprints."""
    mask = (1 << _SIMHASH_BITS) - 1
    return ((hash_a & mask) ^ (hash_b & mask)).bit_count()


def simhash_similarity(hash_a: int, hash_b: int) -> float:
    """Normalized SimHash similarity in [0, 1]."""
    return 1.0 - (simhash_distance(hash_a, hash_b) / float(_SIMHASH_BITS))


def compute_shingle_jaccard(text_a: str, text_b: str, *, k: int = 3) -> float:
    """Jaccard similarity over unique word k-shingle sets (Broder, 1997)."""
    sa = set(build_word_shingles(text_a, k=k))
    sb = set(build_word_shingles(text_b, k=k))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))
