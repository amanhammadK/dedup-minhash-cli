"""Corpus readers and writers for JSONL, CSV, and TXT datasets."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

CorpusFormat = Literal["jsonl", "csv", "txt"]
InputFormatOption = Literal["auto", "jsonl", "csv", "txt"]


@dataclass(frozen=True)
class Document:
    """Single corpus record carrying extracted text and raw payload for lossless export."""

    index: int
    doc_id: str
    text: str
    raw: Any


@dataclass(frozen=True)
class LoadedCorpus:
    """Loaded corpus documents along with format metadata and parse diagnostics."""

    documents: list[Document]
    detected_format: CorpusFormat
    fieldnames: list[str] | None = None
    skipped_malformed: int = 0


def detect_format(path: Path, explicit_format: InputFormatOption = "auto") -> CorpusFormat:
    """Infer corpus file format from extension unless explicitly specified."""
    if explicit_format != "auto":
        return explicit_format
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson", ".json"):
        return "jsonl"
    if suffix in (".csv", ".tsv"):
        return "csv"
    if suffix in (".txt", ".text", ".lines"):
        return "txt"
    raise ValueError(
        f"Cannot infer format from file extension {suffix!r} for {path}; "
        "specify --format jsonl|csv|txt"
    )


def _extract_nested_field(record: dict[str, Any], field_path: str) -> Any:
    """Read either a top-level key or dot-delimited nested key from a JSON object."""
    if field_path in record:
        return record[field_path]
    current: Any = record
    for part in field_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def read_documents(
    path: str | Path,
    *,
    file_format: InputFormatOption = "auto",
    text_field: str = "text",
    id_field: str | None = None,
    delimiter: str | None = None,
    skip_malformed: bool = False,
) -> LoadedCorpus:
    """Read documents from a JSONL, CSV/TSV, or line-delimited TXT file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    resolved_format = detect_format(file_path, file_format)
    documents: list[Document] = []
    skipped_malformed = 0

    if resolved_format == "jsonl":
        with file_path.open("r", encoding="utf-8-sig") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    if skip_malformed:
                        skipped_malformed += 1
                        continue
                    raise ValueError(
                        f"Malformed JSON on line {line_num} of {file_path}: {exc.msg}"
                    ) from exc

                if not isinstance(payload, dict):
                    if skip_malformed:
                        skipped_malformed += 1
                        continue
                    raise ValueError(
                        f"Expected JSON object on line {line_num} of {file_path}, "
                        f"got {type(payload).__name__}"
                    )

                raw_text = _extract_nested_field(payload, text_field)
                if raw_text is None and text_field not in payload and "." not in text_field:
                    # Allow missing text field to coerce to empty string if skip_malformed,
                    # otherwise fail fast with a helpful message on the first missing key.
                    if not skip_malformed:
                        available = ", ".join(sorted(payload.keys()))
                        raise KeyError(
                            f"Field {text_field!r} not found on line {line_num} of {file_path} "
                            f"(available keys: {available})"
                        )
                    skipped_malformed += 1
                    continue

                idx = len(documents)
                if id_field is not None:
                    raw_id = _extract_nested_field(payload, id_field)
                    doc_id = str(raw_id) if raw_id is not None else str(idx)
                elif "id" in payload and payload["id"] is not None:
                    doc_id = str(payload["id"])
                else:
                    doc_id = str(idx)

                documents.append(
                    Document(
                        index=idx,
                        doc_id=doc_id,
                        text=_coerce_text(raw_text),
                        raw=payload,
                    )
                )
        return LoadedCorpus(
            documents=documents,
            detected_format="jsonl",
            fieldnames=None,
            skipped_malformed=skipped_malformed,
        )

    if resolved_format == "csv":
        csv_delim = (
            delimiter
            if delimiter is not None
            else ("\t" if file_path.suffix.lower() == ".tsv" else ",")
        )
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=csv_delim)
            if reader.fieldnames is None:
                return LoadedCorpus(documents=[], detected_format="csv", fieldnames=[])
            fieldnames = list(reader.fieldnames)
            if text_field not in fieldnames:
                raise KeyError(
                    f"Column {text_field!r} not found in {file_path} "
                    f"(available columns: {', '.join(fieldnames)})"
                )
            for row_num, row in enumerate(reader, start=2):
                if None in row and not skip_malformed:
                    raise ValueError(
                        f"Malformed CSV row {row_num} in {file_path}: extra columns found"
                    )
                if None in row:
                    skipped_malformed += 1
                    continue

                idx = len(documents)
                if id_field is not None and row.get(id_field):
                    doc_id = str(row[id_field])
                elif "id" in row and row["id"]:
                    doc_id = str(row["id"])
                else:
                    doc_id = str(idx)

                documents.append(
                    Document(
                        index=idx,
                        doc_id=doc_id,
                        text=_coerce_text(row.get(text_field)),
                        raw=dict(row),
                    )
                )
        return LoadedCorpus(
            documents=documents,
            detected_format="csv",
            fieldnames=fieldnames,
            skipped_malformed=skipped_malformed,
        )

    # Line-delimited plain text.
    with file_path.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            idx = len(documents)
            documents.append(
                Document(
                    index=idx,
                    doc_id=str(idx),
                    text=line,
                    raw=line,
                )
            )
    return LoadedCorpus(
        documents=documents,
        detected_format="txt",
        fieldnames=None,
        skipped_malformed=0,
    )


def write_documents(
    path: str | Path,
    documents: list[Document],
    *,
    file_format: CorpusFormat,
    fieldnames: list[str] | None = None,
    delimiter: str | None = None,
) -> None:
    """Write documents back to JSONL, CSV/TSV, or TXT format losslessly."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if file_format == "jsonl":
        with out_path.open("w", encoding="utf-8", newline="\n") as handle:
            for doc in documents:
                record = (
                    doc.raw if isinstance(doc.raw, dict) else {"id": doc.doc_id, "text": doc.text}
                )
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return

    if file_format == "csv":
        csv_delim = (
            delimiter
            if delimiter is not None
            else ("\t" if out_path.suffix.lower() == ".tsv" else ",")
        )
        cols = fieldnames
        if cols is None:
            if documents and isinstance(documents[0].raw, dict):
                cols = list(documents[0].raw.keys())
            else:
                cols = ["id", "text"]
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=cols, delimiter=csv_delim)
            writer.writeheader()
            for doc in documents:
                if isinstance(doc.raw, dict):
                    writer.writerow({k: doc.raw.get(k, "") for k in cols})
                else:
                    writer.writerow({"id": doc.doc_id, "text": doc.text})
        return

    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for doc in documents:
            handle.write(f"{doc.text}\n")
