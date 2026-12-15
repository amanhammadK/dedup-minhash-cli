"""Command-line interface for dedup-minhash."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from dedup_minhash import __version__
from dedup_minhash.engine import check_leakage, deduplicate_documents, find_clusters
from dedup_minhash.io import read_documents, write_documents
from dedup_minhash.minhash import MinHashConfig
from dedup_minhash.reporting import (
    dedup_result_to_dict,
    format_cluster_report,
    format_dedup_summary,
    format_leakage_report,
    format_lsh_curve,
)


def _add_minhash_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("MinHash & LSH options")
    group.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.8,
        help="Jaccard similarity threshold in (0, 1] (default: 0.8).",
    )
    group.add_argument(
        "-n",
        "--ngram-size",
        type=int,
        default=5,
        help="N-gram shingle length (default: 5).",
    )
    group.add_argument(
        "--shingle-mode",
        choices=("word", "char"),
        default="word",
        help="Shingle tokenization unit: word or char (default: word).",
    )
    group.add_argument(
        "-p",
        "--num-perm",
        type=int,
        default=128,
        help="Number of MinHash signature permutations (default: 128).",
    )
    group.add_argument(
        "--bands",
        type=int,
        default=None,
        help="Number of LSH bands (auto-optimized from threshold if omitted).",
    )
    group.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Rows per LSH band (auto-optimized from threshold if omitted).",
    )
    group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for hash permutations (default: 42).",
    )
    group.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable NFKC/lowercase/whitespace text normalization.",
    )
    group.add_argument(
        "--strip-punctuation",
        action="store_true",
        help="Strip punctuation during normalization and word shingling.",
    )
    group.add_argument(
        "--no-verify",
        action="store_true",
        help="Use MinHash estimated Jaccard instead of exact shingle Jaccard verification.",
    )
    group.add_argument(
        "--exact-only",
        action="store_true",
        help="Detect exact normalized duplicates only (skip MinHash LSH).",
    )


def _add_io_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Input options")
    group.add_argument(
        "-f",
        "--format",
        choices=("auto", "jsonl", "csv", "txt"),
        default="auto",
        help="Input corpus format (default: auto from file extension).",
    )
    group.add_argument(
        "--text-field",
        default="text",
        help="JSONL key (supports dot paths) or CSV column name containing text (default: text).",
    )
    group.add_argument(
        "--id-field",
        default=None,
        help="Optional JSONL key or CSV column name for document IDs (defaults to 'id' or index).",
    )
    group.add_argument(
        "--delimiter",
        default=None,
        help="Custom delimiter for CSV/TSV inputs (default: ',' for .csv, tab for .tsv).",
    )
    group.add_argument(
        "--skip-malformed",
        action="store_true",
        help="Skip malformed JSONL/CSV rows instead of aborting.",
    )


def _config_from_args(args: argparse.Namespace) -> MinHashConfig:
    return MinHashConfig(
        threshold=args.threshold,
        ngram_size=args.ngram_size,
        shingle_mode=args.shingle_mode,
        num_perm=args.num_perm,
        bands=args.bands,
        rows=args.rows,
        seed=args.seed,
        normalize=not args.no_normalize,
        strip_punctuation=args.strip_punctuation,
        verify_jaccard=not args.no_verify,
        exact_only=args.exact_only,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dedup-minhash",
        description=(
            "Deterministic pure-Python MinHash LSH near-duplicate text detector, "
            "deduplicator, and cross-split leakage checker for JSONL/CSV/TXT corpora."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # dedup
    p_dedup = subparsers.add_parser(
        "dedup",
        help="Deduplicate a corpus and write clean unique records.",
    )
    p_dedup.add_argument("input", help="Path to input corpus (.jsonl, .csv, .tsv, or .txt).")
    p_dedup.add_argument(
        "-o",
        "--output",
        required=True,
        help="Path to write deduplicated output corpus.",
    )
    p_dedup.add_argument(
        "--output-format",
        choices=("auto", "jsonl", "csv", "txt"),
        default="auto",
        help="Output corpus format (default: match input format).",
    )
    p_dedup.add_argument(
        "--keep",
        choices=("first", "longest", "shortest"),
        default="first",
        help="Which representative to keep from each duplicate cluster (default: first).",
    )
    p_dedup.add_argument(
        "--drop-empty",
        action="store_true",
        help="Drop records whose normalized text is empty.",
    )
    p_dedup.add_argument(
        "--removed-out",
        default=None,
        help="Optional JSONL path to log removed duplicate records and their kept representative.",
    )
    p_dedup.add_argument(
        "--stats-out",
        default=None,
        help="Optional JSON path to write deduplication statistics.",
    )
    p_dedup.add_argument(
        "--json",
        action="store_true",
        dest="json_summary",
        help="Print summary statistics to stdout as JSON.",
    )
    _add_io_args(p_dedup)
    _add_minhash_args(p_dedup)

    # clusters
    p_clusters = subparsers.add_parser(
        "clusters",
        help="Inspect exact and near-duplicate clusters without modifying the input file.",
    )
    p_clusters.add_argument("input", help="Path to input corpus (.jsonl, .csv, .tsv, or .txt).")
    p_clusters.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional path to write cluster report (defaults to stdout).",
    )
    p_clusters.add_argument(
        "--format-out",
        choices=("text", "json", "jsonl"),
        default="text",
        help="Report output format (default: text).",
    )
    p_clusters.add_argument(
        "--keep",
        choices=("first", "longest", "shortest"),
        default="first",
        help="Representative selection rule for each cluster (default: first).",
    )
    p_clusters.add_argument(
        "--min-cluster-size",
        type=int,
        default=2,
        help="Minimum cluster size to include in output (default: 2).",
    )
    p_clusters.add_argument(
        "--include-text",
        action="store_true",
        help="Include truncated text snippets in the cluster report.",
    )
    _add_io_args(p_clusters)
    _add_minhash_args(p_clusters)

    # check-leakage
    p_leak = subparsers.add_parser(
        "check-leakage",
        help="Detect exact and near-duplicate leakage from a train split into an eval split.",
    )
    p_leak.add_argument("train", help="Path to reference/training split file.")
    p_leak.add_argument("eval", help="Path to target/evaluation split file.")
    p_leak.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional path to write contamination report (defaults to stdout).",
    )
    p_leak.add_argument(
        "--format-out",
        choices=("text", "json", "jsonl"),
        default="text",
        help="Report output format (default: text).",
    )
    p_leak.add_argument(
        "--train-format",
        choices=("auto", "jsonl", "csv", "txt"),
        default="auto",
        help="Training split format (default: auto).",
    )
    p_leak.add_argument(
        "--eval-format",
        choices=("auto", "jsonl", "csv", "txt"),
        default="auto",
        help="Evaluation split format (default: auto).",
    )
    p_leak.add_argument(
        "--text-field",
        default="text",
        help="Shared text field/column name for both splits (default: text).",
    )
    p_leak.add_argument(
        "--train-text-field",
        default=None,
        help="Override text field/column name for the training split.",
    )
    p_leak.add_argument(
        "--eval-text-field",
        default=None,
        help="Override text field/column name for the evaluation split.",
    )
    p_leak.add_argument(
        "--id-field",
        default=None,
        help="Optional ID field/column name for both splits.",
    )
    p_leak.add_argument(
        "--delimiter",
        default=None,
        help="Custom delimiter for CSV/TSV inputs.",
    )
    p_leak.add_argument(
        "--skip-malformed",
        action="store_true",
        help="Skip malformed JSONL/CSV rows instead of aborting.",
    )
    p_leak.add_argument(
        "--max-matches-per-doc",
        type=int,
        default=5,
        help="Maximum training matches recorded per contaminated eval record (default: 5).",
    )
    p_leak.add_argument(
        "--include-text",
        action="store_true",
        help="Include truncated eval/train text snippets in the report.",
    )
    p_leak.add_argument(
        "--clean-eval-out",
        default=None,
        help="Optional output path to write the decontaminated evaluation split.",
    )
    p_leak.add_argument(
        "--fail-on-leakage",
        action="store_true",
        help="Exit with code 2 if any contamination is detected.",
    )
    p_leak.add_argument(
        "--max-leakage-rate",
        type=float,
        default=None,
        help="Exit with code 2 if contamination rate (0.0-1.0) exceeds this value.",
    )
    _add_minhash_args(p_leak)

    # estimate
    p_est = subparsers.add_parser(
        "estimate",
        help="Inspect optimal LSH (bands, rows) and theoretical S-curve recall probabilities.",
    )
    p_est.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.8,
        help="Target Jaccard similarity threshold in (0, 1] (default: 0.8).",
    )
    p_est.add_argument(
        "-p",
        "--num-perm",
        type=int,
        default=128,
        help="Number of MinHash signature permutations (default: 128).",
    )
    p_est.add_argument(
        "--bands",
        type=int,
        default=None,
        help="Explicit LSH band count.",
    )
    p_est.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Explicit rows per band.",
    )
    p_est.add_argument(
        "--format-out",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )

    return parser


def _write_text_or_stdout(content: str, output_path: str | None) -> None:
    if output_path is None:
        print(content)
        return
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def _handle_dedup(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    corpus = read_documents(
        args.input,
        file_format=args.format,
        text_field=args.text_field,
        id_field=args.id_field,
        delimiter=args.delimiter,
        skip_malformed=args.skip_malformed,
    )
    result = deduplicate_documents(
        corpus.documents,
        config,
        keep=args.keep,
        drop_empty=args.drop_empty,
    )

    out_format = corpus.detected_format if args.output_format == "auto" else args.output_format
    write_documents(
        args.output,
        result.kept_documents,
        file_format=out_format,
        fieldnames=corpus.fieldnames,
        delimiter=args.delimiter,
    )

    if args.removed_out is not None:
        removed_path = Path(args.removed_out)
        removed_path.parent.mkdir(parents=True, exist_ok=True)
        with removed_path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in result.removed_documents:
                record = {
                    "index": item.index,
                    "doc_id": item.doc_id,
                    "kept_index": item.kept_index,
                    "kept_id": item.kept_id,
                    "similarity": item.similarity,
                    "match_type": item.match_type,
                    "cluster_id": item.cluster_id,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary_dict = dedup_result_to_dict(result)
    if corpus.skipped_malformed:
        summary_dict["skipped_malformed"] = corpus.skipped_malformed

    if args.stats_out is not None:
        stats_path = Path(args.stats_out)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(
            json.dumps(summary_dict, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if args.json_summary:
        print(json.dumps(summary_dict, indent=2, ensure_ascii=False))
    else:
        print(format_dedup_summary(result, output_path=args.output))
        if corpus.skipped_malformed:
            print(f"  Skipped malformed rows:{corpus.skipped_malformed}")
    return 0


def _handle_clusters(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    corpus = read_documents(
        args.input,
        file_format=args.format,
        text_field=args.text_field,
        id_field=args.id_field,
        delimiter=args.delimiter,
        skip_malformed=args.skip_malformed,
    )
    report = find_clusters(
        corpus.documents,
        config,
        keep=args.keep,
        min_cluster_size=args.min_cluster_size,
        include_snippets=args.include_text,
    )
    rendered = format_cluster_report(report, format_out=args.format_out)
    _write_text_or_stdout(rendered, args.output)
    return 0


def _handle_check_leakage(args: argparse.Namespace) -> int:
    if args.max_leakage_rate is not None and not 0.0 <= args.max_leakage_rate <= 1.0:
        raise ValueError(
            f"--max-leakage-rate must be between 0.0 and 1.0, got {args.max_leakage_rate}"
        )

    config = _config_from_args(args)
    train_field = args.train_text_field or args.text_field
    eval_field = args.eval_text_field or args.text_field

    train_corpus = read_documents(
        args.train,
        file_format=args.train_format,
        text_field=train_field,
        id_field=args.id_field,
        delimiter=args.delimiter,
        skip_malformed=args.skip_malformed,
    )
    eval_corpus = read_documents(
        args.eval,
        file_format=args.eval_format,
        text_field=eval_field,
        id_field=args.id_field,
        delimiter=args.delimiter,
        skip_malformed=args.skip_malformed,
    )

    report = check_leakage(
        train_corpus.documents,
        eval_corpus.documents,
        config,
        max_matches_per_doc=args.max_matches_per_doc,
        include_snippets=args.include_text,
    )

    if args.clean_eval_out is not None:
        clean_set = set(report.clean_eval_indices)
        clean_docs = [doc for doc in eval_corpus.documents if doc.index in clean_set]
        write_documents(
            args.clean_eval_out,
            clean_docs,
            file_format=eval_corpus.detected_format,
            fieldnames=eval_corpus.fieldnames,
            delimiter=args.delimiter,
        )

    rendered = format_leakage_report(report, format_out=args.format_out)
    _write_text_or_stdout(rendered, args.output)

    if args.fail_on_leakage and report.contaminated_eval_count > 0:
        return 2
    if args.max_leakage_rate is not None and report.contamination_rate > args.max_leakage_rate:
        return 2
    return 0


def _handle_estimate(args: argparse.Namespace) -> int:
    config = MinHashConfig(
        threshold=args.threshold,
        num_perm=args.num_perm,
        bands=args.bands,
        rows=args.rows,
    )
    bands, rows = config.resolve_lsh_params()
    rendered = format_lsh_curve(
        num_perm=config.num_perm,
        threshold=config.threshold,
        bands=bands,
        rows=rows,
        format_out=args.format_out,
    )
    print(rendered)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "dedup":
            return _handle_dedup(args)
        if args.command == "clusters":
            return _handle_clusters(args)
        if args.command == "check-leakage":
            return _handle_check_leakage(args)
        if args.command == "estimate":
            return _handle_estimate(args)
        parser.error(f"Unknown command: {args.command}")
        return 1
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
