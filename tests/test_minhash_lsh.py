"""Unit tests for shingling, MinHash signatures, LSH banding, and Union-Find."""

from __future__ import annotations

import pytest

from dedup_minhash.lsh import LSHIndex, UnionFind
from dedup_minhash.minhash import (
    MinHashConfig,
    MinHasher,
    estimated_jaccard,
    exact_jaccard,
    lsh_hit_probability,
    optimal_lsh_params,
)
from dedup_minhash.shingling import extract_shingles, normalize_text


def test_normalize_text_collapses_whitespace_and_unicode() -> None:
    raw = "  Café   \t  Data\nPipeline!!  "
    assert normalize_text(raw, lowercase=True, strip_punctuation=False) == "café data pipeline!!"
    assert normalize_text(raw, lowercase=True, strip_punctuation=True) == "café data pipeline"


def test_extract_shingles_word_and_char_modes() -> None:
    text = "the quick brown fox jumps over the lazy dog"
    word_3 = extract_shingles(text, ngram_size=3, mode="word")
    assert len(word_3) == 7

    char_4 = extract_shingles("abcdef", ngram_size=4, mode="char")
    assert len(char_4) == 3


def test_extract_shingles_short_and_empty_text() -> None:
    assert extract_shingles("", ngram_size=5) == frozenset()
    assert extract_shingles("   \n\t  ", ngram_size=5) == frozenset()

    short_a = extract_shingles("hello world", ngram_size=5, mode="word")
    short_b = extract_shingles("  Hello   world ", ngram_size=5, mode="word")
    assert len(short_a) == 1
    assert short_a == short_b


def test_minhash_seeded_determinism_and_jaccard_estimation() -> None:
    text_a = (
        "language model pretraining corpora require deterministic deduplication "
        "to prevent memorization of repeated web documents across shards"
    )
    text_b = (
        "language model pretraining corpora require deterministic deduplication "
        "to prevent memorization of repeated web documents across clusters"
    )
    shingles_a = extract_shingles(text_a, ngram_size=3, mode="word")
    shingles_b = extract_shingles(text_b, ngram_size=3, mode="word")

    h1 = MinHasher(num_perm=256, seed=1234)
    h2 = MinHasher(num_perm=256, seed=1234)
    h3 = MinHasher(num_perm=256, seed=9999)

    sig_a1 = h1.signature(shingles_a)
    sig_a2 = h2.signature(shingles_a)
    sig_a3 = h3.signature(shingles_a)
    sig_b1 = h1.signature(shingles_b)

    assert sig_a1 == sig_a2
    assert sig_a1 != sig_a3

    true_j = exact_jaccard(shingles_a, shingles_b)
    est_j = estimated_jaccard(sig_a1, sig_b1)
    assert 0.7 < true_j < 1.0
    assert abs(true_j - est_j) < 0.08


def test_optimal_lsh_params_respects_budget_and_threshold() -> None:
    b_low, r_low = optimal_lsh_params(128, 0.5)
    b_high, r_high = optimal_lsh_params(128, 0.9)

    assert b_low * r_low <= 128
    assert b_high * r_high <= 128
    # Higher threshold should use more rows per band (steeper S-curve shifted right).
    assert r_high > r_low
    assert lsh_hit_probability(0.95, b_high, r_high) > 0.95
    assert lsh_hit_probability(0.2, b_high, r_high) < 0.05


def test_minhash_config_validation() -> None:
    with pytest.raises(ValueError, match="threshold"):
        MinHashConfig(threshold=0.0)
    with pytest.raises(ValueError, match="exceeds num_perm"):
        MinHashConfig(num_perm=64, bands=16, rows=8)
    cfg = MinHashConfig(num_perm=128, bands=16)
    assert cfg.resolve_lsh_params() == (16, 8)


def test_lsh_index_and_union_find() -> None:
    lsh = LSHIndex(bands=4, rows=2)
    lsh.add(0, (1, 2, 3, 4, 5, 6, 7, 8))
    lsh.add(1, (1, 2, 9, 9, 9, 9, 9, 9))  # shares band 0 with doc 0
    lsh.add(2, (8, 7, 6, 5, 4, 3, 2, 1))  # shares nothing

    assert lsh.find_candidate_pairs() == {(0, 1)}
    assert lsh.query((0, 0, 0, 0, 5, 6, 0, 0)) == {0}

    uf = UnionFind([0, 1, 2, 3])
    uf.union(3, 1)
    uf.union(1, 0)
    assert uf.groups() == [[0, 1, 3], [2]]
