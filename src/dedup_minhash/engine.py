"""Core deduplication, clustering, and cross-split contamination engines."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from dedup_minhash.io import Document
from dedup_minhash.lsh import LSHIndex, UnionFind
from dedup_minhash.minhash import (
    MinHashConfig,
    MinHasher,
    estimated_jaccard,
    exact_jaccard,
)
from dedup_minhash.shingling import exact_text_digest, extract_shingles, normalize_text

KeepStrategy = Literal["first", "longest", "shortest"]
MatchType = Literal["exact", "near"]


@dataclass(frozen=True)
class DuplicatePair:
    """Verified duplicate pair between two document indices."""

    left_index: int
    right_index: int
    similarity: float
    match_type: MatchType


@dataclass(frozen=True)
class ClusterMember:
    """Member of a duplicate cluster relative to its chosen representative."""

    index: int
    doc_id: str
    similarity: float
    match_type: MatchType
    is_representative: bool = False
    snippet: str = ""


@dataclass(frozen=True)
class DuplicateCluster:
    """Connected component of exact and/or near-duplicate documents."""

    cluster_id: int
    representative_index: int
    representative_id: str
    members: tuple[ClusterMember, ...]

    @property
    def size(self) -> int:
        return len(self.members)


@dataclass(frozen=True)
class RemovedDocument:
    """Audit record for a document removed during deduplication."""

    index: int
    doc_id: str
    kept_index: int
    kept_id: str
    similarity: float
    match_type: MatchType
    cluster_id: int


@dataclass(frozen=True)
class DedupResult:
    """Full result of deduplicating a corpus."""

    total_documents: int
    kept_documents: list[Document]
    removed_documents: list[RemovedDocument]
    clusters: list[DuplicateCluster]
    empty_documents: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    candidate_pairs_evaluated: int
    bands: int
    rows: int
    config: MinHashConfig

    @property
    def kept_count(self) -> int:
        return len(self.kept_documents)

    @property
    def removed_count(self) -> int:
        return len(self.removed_documents)

    @property
    def duplicate_rate(self) -> float:
        if self.total_documents == 0:
            return 0.0
        return self.removed_count / self.total_documents


@dataclass(frozen=True)
class ClusterReport:
    """Result of clustering exact and near-duplicate documents."""

    total_documents: int
    empty_documents: int
    clusters: list[DuplicateCluster]
    candidate_pairs_evaluated: int
    verified_near_pairs: int
    bands: int
    rows: int
    config: MinHashConfig

    @property
    def clustered_documents(self) -> int:
        return sum(cluster.size for cluster in self.clusters)


@dataclass(frozen=True)
class LeakageMatch:
    """Single contamination match between an evaluation document and a training document."""

    eval_index: int
    eval_id: str
    train_index: int
    train_id: str
    similarity: float
    match_type: MatchType
    eval_snippet: str = ""
    train_snippet: str = ""


@dataclass(frozen=True)
class LeakageReport:
    """Cross-split contamination analysis between reference (train) and target (eval) corpora."""

    train_count: int
    eval_count: int
    empty_train_count: int
    empty_eval_count: int
    contaminated_eval_count: int
    exact_contaminated_count: int
    near_contaminated_count: int
    matches: list[LeakageMatch]
    clean_eval_indices: list[int]
    candidate_pairs_evaluated: int
    bands: int
    rows: int
    config: MinHashConfig

    @property
    def contamination_rate(self) -> float:
        if self.eval_count == 0:
            return 0.0
        return self.contaminated_eval_count / self.eval_count


def _snippet(text: str, max_chars: int = 120) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3] + "..."


def _prepare_normalized(text: str, config: MinHashConfig) -> str:
    if config.normalize:
        return normalize_text(
            text,
            lowercase=True,
            strip_punctuation=config.strip_punctuation,
        )
    return text.strip()


def _select_representative(
    members: list[int],
    documents: list[Document],
    keep: KeepStrategy,
) -> int:
    if keep == "first":
        return members[0]
    if keep == "longest":
        return max(members, key=lambda idx: (len(documents[idx].text), -idx))
    if keep == "shortest":
        return min(members, key=lambda idx: (len(documents[idx].text), idx))
    raise ValueError(
        f"Unsupported keep strategy: {keep!r} (expected 'first', 'longest', 'shortest')"
    )


def _analyze_corpus(
    documents: list[Document],
    config: MinHashConfig,
    *,
    keep: KeepStrategy = "first",
    include_snippets: bool = False,
) -> tuple[
    list[DuplicateCluster],
    set[int],
    int,
    int,
    int,
    int,
    int,
]:
    """Run exact hashing + MinHash LSH clustering and return clusters plus diagnostics."""
    bands, rows = config.resolve_lsh_params()
    empty_indices: set[int] = set()
    digests: dict[int, str] = {}
    exact_groups: dict[str, list[int]] = defaultdict(list)

    for doc in documents:
        norm = _prepare_normalized(doc.text, config)
        if not norm:
            empty_indices.add(doc.index)
            continue
        digest = exact_text_digest(norm)
        digests[doc.index] = digest
        exact_groups[digest].append(doc.index)

    non_empty_indices = [doc.index for doc in documents if doc.index not in empty_indices]
    uf = UnionFind(non_empty_indices)

    exact_reps: list[int] = []
    for group in exact_groups.values():
        rep = group[0]
        exact_reps.append(rep)
        for other in group[1:]:
            uf.union(rep, other)

    shingles_by_rep: dict[int, frozenset[int]] = {}
    sigs_by_rep: dict[int, tuple[int, ...]] = {}
    candidate_pairs_evaluated = 0
    verified_near_pairs = 0

    if not config.exact_only and len(exact_reps) > 1:
        hasher = MinHasher(num_perm=config.num_perm, seed=config.seed)
        lsh = LSHIndex(bands=bands, rows=rows)

        for rep in exact_reps:
            shingle_set = extract_shingles(
                documents[rep].text,
                ngram_size=config.ngram_size,
                mode=config.shingle_mode,
                normalize=config.normalize,
                strip_punctuation=config.strip_punctuation,
            )
            shingles_by_rep[rep] = shingle_set
            if not shingle_set:
                continue
            sig = hasher.signature(shingle_set)
            sigs_by_rep[rep] = sig
            lsh.add(rep, sig)

        candidate_pairs = sorted(lsh.find_candidate_pairs())
        candidate_pairs_evaluated = len(candidate_pairs)

        for left, right in candidate_pairs:
            if config.verify_jaccard:
                score = exact_jaccard(shingles_by_rep[left], shingles_by_rep[right])
            else:
                score = estimated_jaccard(sigs_by_rep[left], sigs_by_rep[right])

            if score >= config.threshold:
                verified_near_pairs += 1
                uf.union(left, right)

    # Map each non-empty doc index to its exact-group representative for O(1) shingle/sig lookup.
    doc_to_exact_rep: dict[int, int] = {}
    for group in exact_groups.values():
        rep = group[0]
        for idx in group:
            doc_to_exact_rep[idx] = rep

    clusters: list[DuplicateCluster] = []
    cluster_id = 0
    for members in uf.groups():
        if len(members) < 2:
            continue
        rep_idx = _select_representative(members, documents, keep)
        rep_doc = documents[rep_idx]
        rep_digest = digests[rep_idx]
        rep_exact_key = doc_to_exact_rep[rep_idx]

        cluster_members: list[ClusterMember] = []
        for idx in members:
            doc = documents[idx]
            if idx == rep_idx:
                cluster_members.append(
                    ClusterMember(
                        index=idx,
                        doc_id=doc.doc_id,
                        similarity=1.0,
                        match_type="exact",
                        is_representative=True,
                        snippet=_snippet(doc.text) if include_snippets else "",
                    )
                )
                continue

            if digests[idx] == rep_digest:
                sim = 1.0
                mtype: MatchType = "exact"
            else:
                mtype = "near"
                member_exact_key = doc_to_exact_rep[idx]
                if config.verify_jaccard and member_exact_key in shingles_by_rep:
                    sim = exact_jaccard(
                        shingles_by_rep[member_exact_key],
                        shingles_by_rep[rep_exact_key],
                    )
                elif member_exact_key in sigs_by_rep and rep_exact_key in sigs_by_rep:
                    sim = estimated_jaccard(
                        sigs_by_rep[member_exact_key],
                        sigs_by_rep[rep_exact_key],
                    )
                else:
                    sim = 0.0

            cluster_members.append(
                ClusterMember(
                    index=idx,
                    doc_id=doc.doc_id,
                    similarity=round(sim, 6),
                    match_type=mtype,
                    is_representative=False,
                    snippet=_snippet(doc.text) if include_snippets else "",
                )
            )

        clusters.append(
            DuplicateCluster(
                cluster_id=cluster_id,
                representative_index=rep_idx,
                representative_id=rep_doc.doc_id,
                members=tuple(cluster_members),
            )
        )
        cluster_id += 1

    return (
        clusters,
        empty_indices,
        candidate_pairs_evaluated,
        verified_near_pairs,
        bands,
        rows,
        len(empty_indices),
    )


def deduplicate_documents(
    documents: list[Document],
    config: MinHashConfig | None = None,
    *,
    keep: KeepStrategy = "first",
    drop_empty: bool = False,
) -> DedupResult:
    """Remove exact and near-duplicate documents while preserving original corpus order."""
    cfg = config or MinHashConfig()
    (
        clusters,
        empty_indices,
        candidate_pairs_evaluated,
        _verified_near_pairs,
        bands,
        rows,
        empty_count,
    ) = _analyze_corpus(documents, cfg, keep=keep, include_snippets=False)

    removed_map: dict[int, RemovedDocument] = {}
    exact_removed = 0
    near_removed = 0

    for cluster in clusters:
        for member in cluster.members:
            if member.is_representative:
                continue
            if member.match_type == "exact":
                exact_removed += 1
            else:
                near_removed += 1
            removed_map[member.index] = RemovedDocument(
                index=member.index,
                doc_id=member.doc_id,
                kept_index=cluster.representative_index,
                kept_id=cluster.representative_id,
                similarity=member.similarity,
                match_type=member.match_type,
                cluster_id=cluster.cluster_id,
            )

    kept_documents: list[Document] = []
    for doc in documents:
        if doc.index in removed_map:
            continue
        if drop_empty and doc.index in empty_indices:
            continue
        kept_documents.append(doc)

    removed_documents = [removed_map[idx] for idx in sorted(removed_map)]

    return DedupResult(
        total_documents=len(documents),
        kept_documents=kept_documents,
        removed_documents=removed_documents,
        clusters=clusters,
        empty_documents=empty_count,
        exact_duplicates_removed=exact_removed,
        near_duplicates_removed=near_removed,
        candidate_pairs_evaluated=candidate_pairs_evaluated,
        bands=bands,
        rows=rows,
        config=cfg,
    )


def find_clusters(
    documents: list[Document],
    config: MinHashConfig | None = None,
    *,
    keep: KeepStrategy = "first",
    min_cluster_size: int = 2,
    include_snippets: bool = False,
) -> ClusterReport:
    """Identify clusters of exact and near-duplicate documents."""
    if min_cluster_size < 2:
        raise ValueError(f"min_cluster_size must be >= 2, got {min_cluster_size}")
    cfg = config or MinHashConfig()
    (
        clusters,
        _empty_indices,
        candidate_pairs_evaluated,
        verified_near_pairs,
        bands,
        rows,
        empty_count,
    ) = _analyze_corpus(documents, cfg, keep=keep, include_snippets=include_snippets)

    filtered = [cluster for cluster in clusters if cluster.size >= min_cluster_size]
    reindexed = [
        DuplicateCluster(
            cluster_id=i,
            representative_index=cluster.representative_index,
            representative_id=cluster.representative_id,
            members=cluster.members,
        )
        for i, cluster in enumerate(filtered)
    ]

    return ClusterReport(
        total_documents=len(documents),
        empty_documents=empty_count,
        clusters=reindexed,
        candidate_pairs_evaluated=candidate_pairs_evaluated,
        verified_near_pairs=verified_near_pairs,
        bands=bands,
        rows=rows,
        config=cfg,
    )


def check_leakage(
    train_documents: list[Document],
    eval_documents: list[Document],
    config: MinHashConfig | None = None,
    *,
    max_matches_per_doc: int = 5,
    include_snippets: bool = False,
) -> LeakageReport:
    """Detect exact and near-duplicate leakage from ``train_documents`` into ``eval_documents``."""
    if max_matches_per_doc < 1:
        raise ValueError(f"max_matches_per_doc must be >= 1, got {max_matches_per_doc}")
    cfg = config or MinHashConfig()
    bands, rows = cfg.resolve_lsh_params()

    # Index training split.
    train_exact_map: dict[str, list[int]] = defaultdict(list)
    empty_train_count = 0
    for doc in train_documents:
        norm = _prepare_normalized(doc.text, cfg)
        if not norm:
            empty_train_count += 1
            continue
        train_exact_map[exact_text_digest(norm)].append(doc.index)

    hasher = MinHasher(num_perm=cfg.num_perm, seed=cfg.seed)
    lsh = LSHIndex(bands=bands, rows=rows)
    train_shingles: dict[int, frozenset[int]] = {}
    train_sigs: dict[int, tuple[int, ...]] = {}
    rep_to_train_indices: dict[int, list[int]] = {}

    if not cfg.exact_only:
        for indices in train_exact_map.values():
            rep = indices[0]
            rep_to_train_indices[rep] = indices
            shingle_set = extract_shingles(
                train_documents[rep].text,
                ngram_size=cfg.ngram_size,
                mode=cfg.shingle_mode,
                normalize=cfg.normalize,
                strip_punctuation=cfg.strip_punctuation,
            )
            train_shingles[rep] = shingle_set
            if not shingle_set:
                continue
            sig = hasher.signature(shingle_set)
            train_sigs[rep] = sig
            lsh.add(rep, sig)

    # Query evaluation split against indexed training split.
    all_matches: list[LeakageMatch] = []
    clean_eval_indices: list[int] = []
    empty_eval_count = 0
    contaminated_eval_count = 0
    exact_contaminated_count = 0
    near_contaminated_count = 0
    candidate_pairs_evaluated = 0

    for eval_doc in eval_documents:
        norm = _prepare_normalized(eval_doc.text, cfg)
        if not norm:
            empty_eval_count += 1
            clean_eval_indices.append(eval_doc.index)
            continue

        eval_digest = exact_text_digest(norm)
        doc_matches: list[LeakageMatch] = []
        seen_train_indices: set[int] = set()

        exact_hits = train_exact_map.get(eval_digest, [])
        for train_idx in exact_hits:
            seen_train_indices.add(train_idx)
            train_doc = train_documents[train_idx]
            doc_matches.append(
                LeakageMatch(
                    eval_index=eval_doc.index,
                    eval_id=eval_doc.doc_id,
                    train_index=train_idx,
                    train_id=train_doc.doc_id,
                    similarity=1.0,
                    match_type="exact",
                    eval_snippet=_snippet(eval_doc.text) if include_snippets else "",
                    train_snippet=_snippet(train_doc.text) if include_snippets else "",
                )
            )

        if not cfg.exact_only and len(lsh) > 0:
            eval_shingles = extract_shingles(
                eval_doc.text,
                ngram_size=cfg.ngram_size,
                mode=cfg.shingle_mode,
                normalize=cfg.normalize,
                strip_punctuation=cfg.strip_punctuation,
            )
            if eval_shingles:
                eval_sig = hasher.signature(eval_shingles)
                candidates = sorted(lsh.query(eval_sig))
                candidate_pairs_evaluated += len(candidates)

                for train_rep in candidates:
                    if train_rep in seen_train_indices:
                        continue
                    if cfg.verify_jaccard:
                        score = exact_jaccard(eval_shingles, train_shingles[train_rep])
                    else:
                        score = estimated_jaccard(eval_sig, train_sigs[train_rep])

                    if score >= cfg.threshold:
                        rounded = round(score, 6)
                        for train_idx in rep_to_train_indices[train_rep]:
                            if train_idx in seen_train_indices:
                                continue
                            seen_train_indices.add(train_idx)
                            train_doc = train_documents[train_idx]
                            doc_matches.append(
                                LeakageMatch(
                                    eval_index=eval_doc.index,
                                    eval_id=eval_doc.doc_id,
                                    train_index=train_idx,
                                    train_id=train_doc.doc_id,
                                    similarity=rounded,
                                    match_type="near",
                                    eval_snippet=_snippet(eval_doc.text)
                                    if include_snippets
                                    else "",
                                    train_snippet=_snippet(train_doc.text)
                                    if include_snippets
                                    else "",
                                )
                            )

        if not doc_matches:
            clean_eval_indices.append(eval_doc.index)
            continue

        doc_matches.sort(key=lambda m: (-m.similarity, m.train_index))
        top_matches = doc_matches[:max_matches_per_doc]
        all_matches.extend(top_matches)

        contaminated_eval_count += 1
        if top_matches[0].match_type == "exact":
            exact_contaminated_count += 1
        else:
            near_contaminated_count += 1

    return LeakageReport(
        train_count=len(train_documents),
        eval_count=len(eval_documents),
        empty_train_count=empty_train_count,
        empty_eval_count=empty_eval_count,
        contaminated_eval_count=contaminated_eval_count,
        exact_contaminated_count=exact_contaminated_count,
        near_contaminated_count=near_contaminated_count,
        matches=all_matches,
        clean_eval_indices=clean_eval_indices,
        candidate_pairs_evaluated=candidate_pairs_evaluated,
        bands=bands,
        rows=rows,
        config=cfg,
    )
