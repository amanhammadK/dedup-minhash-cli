"""Pure-Python MinHash LSH near-duplicate text detector and deduplicator."""

from dedup_minhash.engine import (
    ClusterMember,
    ClusterReport,
    DedupResult,
    DuplicateCluster,
    DuplicatePair,
    LeakageMatch,
    LeakageReport,
    RemovedDocument,
    check_leakage,
    deduplicate_documents,
    find_clusters,
)
from dedup_minhash.io import Document, LoadedCorpus, read_documents, write_documents
from dedup_minhash.lsh import LSHIndex, UnionFind
from dedup_minhash.minhash import (
    MERSENNE_PRIME,
    MinHashConfig,
    MinHasher,
    estimated_jaccard,
    exact_jaccard,
    lsh_hit_probability,
    optimal_lsh_params,
)
from dedup_minhash.shingling import (
    exact_text_digest,
    extract_shingles,
    hash_shingle,
    normalize_text,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MERSENNE_PRIME",
    "ClusterMember",
    "ClusterReport",
    "DedupResult",
    "Document",
    "DuplicateCluster",
    "DuplicatePair",
    "LSHIndex",
    "LeakageMatch",
    "LeakageReport",
    "LoadedCorpus",
    "MinHashConfig",
    "MinHasher",
    "RemovedDocument",
    "UnionFind",
    "check_leakage",
    "deduplicate_documents",
    "estimated_jaccard",
    "exact_jaccard",
    "exact_text_digest",
    "extract_shingles",
    "find_clusters",
    "hash_shingle",
    "lsh_hit_probability",
    "normalize_text",
    "optimal_lsh_params",
    "read_documents",
    "write_documents",
]
