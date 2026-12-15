"""Human-readable and JSON/JSONL formatting for deduplication, cluster, and leakage reports."""

from __future__ import annotations

import json
from typing import Any

from dedup_minhash.engine import ClusterReport, DedupResult, LeakageReport
from dedup_minhash.minhash import lsh_hit_probability


def dedup_result_to_dict(result: DedupResult) -> dict[str, Any]:
    """Serialize a DedupResult summary to a JSON-compatible dictionary."""
    return {
        "total_documents": result.total_documents,
        "kept_documents": result.kept_count,
        "removed_documents": result.removed_count,
        "duplicate_rate": round(result.duplicate_rate, 6),
        "exact_duplicates_removed": result.exact_duplicates_removed,
        "near_duplicates_removed": result.near_duplicates_removed,
        "clusters_found": len(result.clusters),
        "empty_documents": result.empty_documents,
        "candidate_pairs_evaluated": result.candidate_pairs_evaluated,
        "parameters": {
            "threshold": result.config.threshold,
            "ngram_size": result.config.ngram_size,
            "shingle_mode": result.config.shingle_mode,
            "num_perm": result.config.num_perm,
            "bands": result.bands,
            "rows": result.rows,
            "seed": result.config.seed,
            "verify_jaccard": result.config.verify_jaccard,
            "exact_only": result.config.exact_only,
        },
    }


def format_dedup_summary(result: DedupResult, *, output_path: str | None = None) -> str:
    """Format a concise text summary for the ``dedup`` command."""
    pct = result.duplicate_rate * 100.0
    lines = [
        "Deduplication Summary",
        f"  Total documents:       {result.total_documents}",
        f"  Kept documents:        {result.kept_count}",
        f"  Removed duplicates:    {result.removed_count} ({pct:.2f}%)",
        f"    Exact duplicates:    {result.exact_duplicates_removed}",
        f"    Near duplicates:     {result.near_duplicates_removed}",
        f"  Duplicate clusters:    {len(result.clusters)}",
        f"  Empty documents:       {result.empty_documents}",
        f"  LSH candidates tested: {result.candidate_pairs_evaluated}",
        f"  LSH configuration:     bands={result.bands}, rows={result.rows}, "
        f"num_perm={result.config.num_perm}, threshold={result.config.threshold}",
    ]
    if output_path is not None:
        lines.append(f"  Output written to:     {output_path}")
    return "\n".join(lines)


def cluster_report_to_dict(report: ClusterReport) -> dict[str, Any]:
    """Serialize a ClusterReport to a JSON-compatible dictionary."""
    return {
        "total_documents": report.total_documents,
        "empty_documents": report.empty_documents,
        "cluster_count": len(report.clusters),
        "clustered_documents": report.clustered_documents,
        "candidate_pairs_evaluated": report.candidate_pairs_evaluated,
        "verified_near_pairs": report.verified_near_pairs,
        "parameters": {
            "threshold": report.config.threshold,
            "ngram_size": report.config.ngram_size,
            "shingle_mode": report.config.shingle_mode,
            "num_perm": report.config.num_perm,
            "bands": report.bands,
            "rows": report.rows,
            "seed": report.config.seed,
            "verify_jaccard": report.config.verify_jaccard,
            "exact_only": report.config.exact_only,
        },
        "clusters": [
            {
                "cluster_id": cluster.cluster_id,
                "size": cluster.size,
                "representative_index": cluster.representative_index,
                "representative_id": cluster.representative_id,
                "members": [
                    {
                        "index": m.index,
                        "doc_id": m.doc_id,
                        "similarity": m.similarity,
                        "match_type": m.match_type,
                        "is_representative": m.is_representative,
                        **({"snippet": m.snippet} if m.snippet else {}),
                    }
                    for m in cluster.members
                ],
            }
            for cluster in report.clusters
        ],
    }


def format_cluster_report(report: ClusterReport, *, format_out: str = "text") -> str:
    """Render a ClusterReport as text, JSON, or JSONL."""
    if format_out == "json":
        return json.dumps(cluster_report_to_dict(report), indent=2, ensure_ascii=False)
    if format_out == "jsonl":
        payload = cluster_report_to_dict(report)["clusters"]
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in payload)

    lines = [
        "Duplicate Cluster Report",
        f"  Total documents:       {report.total_documents}",
        f"  Clusters found:        {len(report.clusters)}",
        f"  Clustered documents:   {report.clustered_documents}",
        f"  LSH candidates tested: {report.candidate_pairs_evaluated}",
        f"  LSH configuration:     bands={report.bands}, rows={report.rows}, "
        f"num_perm={report.config.num_perm}, threshold={report.config.threshold}",
    ]
    if not report.clusters:
        lines.append("\nNo duplicate clusters found.")
        return "\n".join(lines)

    for cluster in report.clusters:
        lines.append(
            f"\nCluster #{cluster.cluster_id} (size={cluster.size}, "
            f"rep={cluster.representative_id} [idx={cluster.representative_index}]):"
        )
        for member in cluster.members:
            role = "REP  " if member.is_representative else member.match_type.upper().ljust(5)
            entry = (
                f"  [{role}] idx={member.index} id={member.doc_id} jaccard={member.similarity:.4f}"
            )
            if member.snippet:
                entry += f" | {member.snippet}"
            lines.append(entry)
    return "\n".join(lines)


def leakage_report_to_dict(report: LeakageReport) -> dict[str, Any]:
    """Serialize a LeakageReport to a JSON-compatible dictionary."""
    return {
        "train_count": report.train_count,
        "eval_count": report.eval_count,
        "empty_train_count": report.empty_train_count,
        "empty_eval_count": report.empty_eval_count,
        "contaminated_eval_count": report.contaminated_eval_count,
        "exact_contaminated_count": report.exact_contaminated_count,
        "near_contaminated_count": report.near_contaminated_count,
        "clean_eval_count": len(report.clean_eval_indices),
        "contamination_rate": round(report.contamination_rate, 6),
        "candidate_pairs_evaluated": report.candidate_pairs_evaluated,
        "parameters": {
            "threshold": report.config.threshold,
            "ngram_size": report.config.ngram_size,
            "shingle_mode": report.config.shingle_mode,
            "num_perm": report.config.num_perm,
            "bands": report.bands,
            "rows": report.rows,
            "seed": report.config.seed,
            "verify_jaccard": report.config.verify_jaccard,
            "exact_only": report.config.exact_only,
        },
        "matches": [
            {
                "eval_index": m.eval_index,
                "eval_id": m.eval_id,
                "train_index": m.train_index,
                "train_id": m.train_id,
                "similarity": m.similarity,
                "match_type": m.match_type,
                **({"eval_snippet": m.eval_snippet} if m.eval_snippet else {}),
                **({"train_snippet": m.train_snippet} if m.train_snippet else {}),
            }
            for m in report.matches
        ],
    }


def format_leakage_report(report: LeakageReport, *, format_out: str = "text") -> str:
    """Render a LeakageReport as text, JSON, or JSONL."""
    if format_out == "json":
        return json.dumps(leakage_report_to_dict(report), indent=2, ensure_ascii=False)
    if format_out == "jsonl":
        payload = leakage_report_to_dict(report)["matches"]
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in payload)

    pct = report.contamination_rate * 100.0
    lines = [
        "Cross-Split Contamination Report",
        f"  Train documents:       {report.train_count}",
        f"  Eval documents:        {report.eval_count}",
        f"  Contaminated eval:     {report.contaminated_eval_count} ({pct:.2f}%)",
        f"    Exact matches:       {report.exact_contaminated_count}",
        f"    Near matches:        {report.near_contaminated_count}",
        f"  Clean eval documents:  {len(report.clean_eval_indices)}",
        f"  LSH candidates tested: {report.candidate_pairs_evaluated}",
        f"  LSH configuration:     bands={report.bands}, rows={report.rows}, "
        f"num_perm={report.config.num_perm}, threshold={report.config.threshold}",
    ]
    if not report.matches:
        lines.append("\nNo cross-split leakage detected above threshold.")
        return "\n".join(lines)

    lines.append("\nContamination Matches:")
    for match in report.matches:
        entry = (
            f"  [{match.match_type.upper():<5}] eval={match.eval_id} (idx={match.eval_index}) "
            f"<- train={match.train_id} (idx={match.train_index}) jaccard={match.similarity:.4f}"
        )
        if match.eval_snippet:
            entry += f"\n    eval : {match.eval_snippet}"
            entry += f"\n    train: {match.train_snippet}"
        lines.append(entry)
    return "\n".join(lines)


def format_lsh_curve(
    *,
    num_perm: int,
    threshold: float,
    bands: int,
    rows: int,
    format_out: str = "text",
) -> str:
    """Render LSH S-curve candidate recall probabilities across Jaccard similarities."""
    points = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    approx_inflection = (1.0 / bands) ** (1.0 / rows)
    curve = [
        {
            "jaccard": s,
            "hit_probability": round(lsh_hit_probability(s, bands, rows), 6),
        }
        for s in points
    ]
    if format_out == "json":
        return json.dumps(
            {
                "num_perm": num_perm,
                "used_perm": bands * rows,
                "threshold": threshold,
                "bands": bands,
                "rows": rows,
                "approx_inflection": round(approx_inflection, 6),
                "prob_at_threshold": round(lsh_hit_probability(threshold, bands, rows), 6),
                "curve": curve,
            },
            indent=2,
        )

    lines = [
        "LSH Banding Parameter Estimate",
        f"  Target threshold:  {threshold:.4f}",
        f"  Permutations:      {num_perm} (used: {bands * rows})",
        f"  Bands x Rows:      {bands} x {rows}",
        f"  Inflection (1/b)^(1/r): {approx_inflection:.4f}",
        f"  P(candidate | s={threshold:.2f}): {lsh_hit_probability(threshold, bands, rows):.4f}",
        "",
        "  Jaccard   P(candidate)   Curve",
    ]
    for point in curve:
        s = point["jaccard"]
        prob = point["hit_probability"]
        bar = "#" * int(round(prob * 24))
        lines.append(f"  {s:6.2f}    {prob:11.4f}    {bar}")
    return "\n".join(lines)
