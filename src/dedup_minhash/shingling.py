"""Text normalization and deterministic n-gram shingling utilities."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Literal

ShingleMode = Literal["word", "char"]

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def normalize_text(
    text: str,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = False,
) -> str:
    """Normalize text deterministically for hashing and shingling.

    Applies Unicode NFKC normalization, optional case folding, optional punctuation
    removal, and whitespace collapsing.
    """
    normalized = unicodedata.normalize("NFKC", text)
    if lowercase:
        normalized = normalized.lower()
    if strip_punctuation:
        normalized = _PUNCT_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def exact_text_digest(normalized_text: str) -> str:
    """Return a deterministic SHA-256 hex digest for normalized text."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def hash_shingle(shingle: str) -> int:
    """Deterministically hash a shingle string to a 64-bit unsigned integer."""
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def extract_shingles(
    text: str,
    *,
    ngram_size: int = 5,
    mode: ShingleMode = "word",
    normalize: bool = True,
    strip_punctuation: bool = False,
) -> frozenset[int]:
    """Convert text into a set of deterministic 64-bit integer shingle hashes.

    If a non-empty text contains fewer tokens/characters than ``ngram_size``,
    the entire normalized sequence is emitted as a single shingle so short
    documents remain comparable.
    """
    if ngram_size < 1:
        raise ValueError(f"ngram_size must be >= 1, got {ngram_size}")
    if mode not in ("word", "char"):
        raise ValueError(f"Unsupported shingle mode: {mode!r} (expected 'word' or 'char')")

    processed = (
        normalize_text(text, lowercase=True, strip_punctuation=strip_punctuation)
        if normalize
        else text.strip()
    )
    if not processed:
        return frozenset()

    if mode == "word":
        tokens = _TOKEN_RE.findall(processed) if strip_punctuation else processed.split()
        if not tokens:
            return frozenset()
        if len(tokens) <= ngram_size:
            return frozenset((hash_shingle(" ".join(tokens)),))
        return frozenset(
            hash_shingle(" ".join(tokens[i : i + ngram_size]))
            for i in range(len(tokens) - ngram_size + 1)
        )

    # Character n-gram shingling.
    if len(processed) <= ngram_size:
        return frozenset((hash_shingle(processed),))
    return frozenset(
        hash_shingle(processed[i : i + ngram_size]) for i in range(len(processed) - ngram_size + 1)
    )
