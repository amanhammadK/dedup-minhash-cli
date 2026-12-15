"""Deterministic pure-Python MinHash signatures and LSH parameter optimization."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

from dedup_minhash.shingling import ShingleMode

# Large Mersenne prime (2^61 - 1) for universal hashing over 64-bit shingle hashes.
MERSENNE_PRIME: int = (1 << 61) - 1
MAX_HASH: int = MERSENNE_PRIME


def lsh_hit_probability(similarity: float, bands: int, rows: int) -> float:
    """Compute theoretical LSH candidate probability 1 - (1 - s^r)^b."""
    if not 0.0 <= similarity <= 1.0:
        raise ValueError(f"similarity must be in [0.0, 1.0], got {similarity}")
    if bands < 1 or rows < 1:
        raise ValueError(f"bands and rows must be >= 1, got bands={bands}, rows={rows}")
    return 1.0 - (1.0 - (similarity**rows)) ** bands


def _integrated_error(
    threshold: float,
    bands: int,
    rows: int,
    steps: int = 200,
    fp_weight: float = 0.5,
    fn_weight: float = 0.5,
) -> float:
    """Compute weighted mean false-positive (below threshold) and false-negative (above) rates."""
    # Mean false-positive probability on [0, threshold].
    fp_mean = 0.0
    if threshold > 0.0:
        dt = threshold / steps
        fp_area = sum(lsh_hit_probability((i + 0.5) * dt, bands, rows) * dt for i in range(steps))
        fp_mean = fp_area / threshold

    # Mean false-negative probability on [threshold, 1].
    fn_mean = 0.0
    if threshold < 1.0:
        span = 1.0 - threshold
        dt = span / steps
        fn_area = sum(
            (1.0 - lsh_hit_probability(threshold + (i + 0.5) * dt, bands, rows)) * dt
            for i in range(steps)
        )
        fn_mean = fn_area / span

    return fp_weight * fp_mean + fn_weight * fn_mean


def optimal_lsh_params(
    num_perm: int,
    threshold: float,
    *,
    fp_weight: float = 0.25,
    fn_weight: float = 0.75,
) -> tuple[int, int]:
    """Select optimal (bands, rows) with bands * rows <= num_perm for a target Jaccard threshold.

    Minimizes the weighted false-positive and false-negative mean error of the
    LSH S-curve relative to ``threshold``. Defaults favor candidate recall
    (``fn_weight=0.75``) because exact Jaccard verification filters false positives.
    """
    if num_perm < 1:
        raise ValueError(f"num_perm must be >= 1, got {num_perm}")
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0.0, 1.0], got {threshold}")

    best_error = float("inf")
    best_pair = (1, num_perm)

    for bands in range(1, num_perm + 1):
        max_rows = num_perm // bands
        for rows in range(1, max_rows + 1):
            # Prefer maximal utilization for each band count to avoid wasting permutations.
            if bands * (rows + 1) <= num_perm and rows < max_rows:
                continue
            error = _integrated_error(
                threshold,
                bands,
                rows,
                fp_weight=fp_weight,
                fn_weight=fn_weight,
            )
            if error < best_error - 1e-12 or (
                abs(error - best_error) <= 1e-12 and bands * rows > best_pair[0] * best_pair[1]
            ):
                best_error = error
                best_pair = (bands, rows)

    return best_pair


@dataclass(frozen=True)
class MinHashConfig:
    """Configuration for shingling, MinHash signatures, and LSH banding."""

    threshold: float = 0.8
    ngram_size: int = 5
    shingle_mode: ShingleMode = "word"
    num_perm: int = 128
    bands: int | None = None
    rows: int | None = None
    seed: int = 42
    normalize: bool = True
    strip_punctuation: bool = False
    verify_jaccard: bool = True
    exact_only: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError(f"threshold must be in (0.0, 1.0], got {self.threshold}")
        if self.ngram_size < 1:
            raise ValueError(f"ngram_size must be >= 1, got {self.ngram_size}")
        if self.shingle_mode not in ("word", "char"):
            raise ValueError(f"shingle_mode must be 'word' or 'char', got {self.shingle_mode!r}")
        if self.num_perm < 1:
            raise ValueError(f"num_perm must be >= 1, got {self.num_perm}")
        if self.bands is not None and self.bands < 1:
            raise ValueError(f"bands must be >= 1, got {self.bands}")
        if self.rows is not None and self.rows < 1:
            raise ValueError(f"rows must be >= 1, got {self.rows}")

        resolved_bands, resolved_rows = self.resolve_lsh_params()
        if resolved_bands * resolved_rows > self.num_perm:
            raise ValueError(
                f"bands * rows ({resolved_bands} * {resolved_rows} = "
                f"{resolved_bands * resolved_rows}) exceeds num_perm ({self.num_perm})"
            )

    def resolve_lsh_params(self) -> tuple[int, int]:
        """Return concrete (bands, rows) values, inferring omitted dimensions deterministically."""
        if self.bands is not None and self.rows is not None:
            return (self.bands, self.rows)
        if self.bands is not None:
            rows = self.num_perm // self.bands
            if rows < 1:
                raise ValueError(f"bands ({self.bands}) cannot exceed num_perm ({self.num_perm})")
            return (self.bands, rows)
        if self.rows is not None:
            bands = self.num_perm // self.rows
            if bands < 1:
                raise ValueError(f"rows ({self.rows}) cannot exceed num_perm ({self.num_perm})")
            return (bands, self.rows)
        return optimal_lsh_params(self.num_perm, self.threshold)


class MinHasher:
    """Seeded universal-hash MinHash signature generator."""

    def __init__(self, num_perm: int = 128, seed: int = 42) -> None:
        if num_perm < 1:
            raise ValueError(f"num_perm must be >= 1, got {num_perm}")
        self.num_perm = num_perm
        self.seed = seed

        rng = random.Random(seed)
        # Universal hash family h_i(x) = (a_i * x + b_i) mod P, with 1 <= a_i < P, 0 <= b_i < P.
        self._permutations: tuple[tuple[int, int], ...] = tuple(
            (rng.randrange(1, MERSENNE_PRIME), rng.randrange(0, MERSENNE_PRIME))
            for _ in range(num_perm)
        )

    @property
    def permutations(self) -> tuple[tuple[int, int], ...]:
        """Return the deterministic (a, b) coefficients for each hash permutation."""
        return self._permutations

    def signature(self, shingles: Iterable[int]) -> tuple[int, ...]:
        """Compute the MinHash signature tuple for a collection of 64-bit shingle hashes."""
        prime = MERSENNE_PRIME
        reduced = [h % prime for h in shingles]
        if not reduced:
            return (MAX_HASH,) * self.num_perm
        return tuple(min([(a * h + b) % prime for h in reduced]) for a, b in self._permutations)


def exact_jaccard(shingles_a: frozenset[int], shingles_b: frozenset[int]) -> float:
    """Compute exact Jaccard similarity |A & B| / |A | B|."""
    if not shingles_a or not shingles_b:
        return 0.0
    if len(shingles_a) > len(shingles_b):
        shingles_a, shingles_b = shingles_b, shingles_a
    intersection = len(shingles_a.intersection(shingles_b))
    union = len(shingles_a) + len(shingles_b) - intersection
    return intersection / union if union else 0.0


def estimated_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    """Estimate Jaccard similarity as the fraction of matching MinHash signature lanes."""
    if len(sig_a) != len(sig_b):
        raise ValueError(f"Signature lengths must match: {len(sig_a)} != {len(sig_b)}")
    if not sig_a:
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b, strict=True) if x == y)
    return matches / len(sig_a)
