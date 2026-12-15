"""Locality-Sensitive Hashing (banding) index and Union-Find clustering."""

from __future__ import annotations

from collections import defaultdict


class LSHIndex:
    """Banded Locality-Sensitive Hashing index over MinHash signatures."""

    def __init__(self, bands: int, rows: int) -> None:
        if bands < 1 or rows < 1:
            raise ValueError(f"bands and rows must be >= 1, got bands={bands}, rows={rows}")
        self.bands = bands
        self.rows = rows
        self.required_perm = bands * rows
        self._buckets: list[dict[tuple[int, ...], list[int]]] = [
            defaultdict(list) for _ in range(bands)
        ]
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def _validate_signature(self, signature: tuple[int, ...]) -> None:
        if len(signature) < self.required_perm:
            raise ValueError(
                f"Signature length ({len(signature)}) is smaller than "
                f"bands * rows ({self.required_perm})"
            )

    def add(self, doc_key: int, signature: tuple[int, ...]) -> None:
        """Insert a document key and its MinHash signature into all band tables."""
        self._validate_signature(signature)
        rows = self.rows
        for band_idx in range(self.bands):
            start = band_idx * rows
            band_slice = signature[start : start + rows]
            self._buckets[band_idx][band_slice].append(doc_key)
        self._size += 1

    def query(self, signature: tuple[int, ...]) -> set[int]:
        """Return all indexed document keys colliding with ``signature`` in at least one band."""
        self._validate_signature(signature)
        candidates: set[int] = set()
        rows = self.rows
        for band_idx in range(self.bands):
            start = band_idx * rows
            band_slice = signature[start : start + rows]
            bucket = self._buckets[band_idx].get(band_slice)
            if bucket:
                candidates.update(bucket)
        return candidates

    def find_candidate_pairs(self) -> set[tuple[int, int]]:
        """Return all unique ordered candidate pairs (a, b) with a < b sharing any LSH band."""
        pairs: set[tuple[int, int]] = set()
        for band_table in self._buckets:
            for bucket in band_table.values():
                if len(bucket) < 2:
                    continue
                n = len(bucket)
                for i in range(n):
                    a = bucket[i]
                    for j in range(i + 1, n):
                        b = bucket[j]
                        if a < b:
                            pairs.add((a, b))
                        elif b < a:
                            pairs.add((b, a))
        return pairs


class UnionFind:
    """Disjoint Set Union structure with path compression and deterministic smallest-root union."""

    def __init__(self, elements: list[int] | None = None) -> None:
        self._parent: dict[int, int] = {}
        if elements is not None:
            for item in elements:
                self._parent[item] = item

    def add(self, x: int) -> None:
        if x not in self._parent:
            self._parent[x] = x

    def find(self, x: int) -> int:
        if x not in self._parent:
            self._parent[x] = x
            return x
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        curr = x
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, a: int, b: int) -> int:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return root_a
        # Always attach larger root under smaller root for deterministic cluster leaders.
        if root_a < root_b:
            self._parent[root_b] = root_a
            return root_a
        self._parent[root_a] = root_b
        return root_b

    def groups(self) -> list[list[int]]:
        """Return sorted connected components, ordered by their smallest member."""
        buckets: dict[int, list[int]] = defaultdict(list)
        for item in self._parent:
            buckets[self.find(item)].append(item)
        result = [sorted(members) for members in buckets.values()]
        result.sort(key=lambda members: members[0])
        return result
