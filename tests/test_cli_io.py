"""Integration tests for corpus I/O and CLI subcommands."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from dedup_minhash.cli import main
from dedup_minhash.io import read_documents


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )


def test_io_nested_jsonl_and_malformed_handling(tmp_path: Path) -> None:
    bad_file = tmp_path / "mixed.jsonl"
    bad_file.write_text(
        '{"id": "a", "meta": {"body": "hello world example text"}}\n'
        "not valid json\n"
        '{"id": "b", "meta": {"body": "another example record"}}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Malformed JSON"):
        read_documents(bad_file, text_field="meta.body")

    loaded = read_documents(bad_file, text_field="meta.body", skip_malformed=True)
    assert len(loaded.documents) == 2
    assert loaded.skipped_malformed == 1
    assert loaded.documents[0].text == "hello world example text"


def test_cli_dedup_jsonl_with_removed_and_stats_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = tmp_path / "corpus.jsonl"
    out = tmp_path / "clean.jsonl"
    removed = tmp_path / "removed.jsonl"
    stats = tmp_path / "stats.json"

    _write_jsonl(
        inp,
        [
            {
                "id": "r1",
                "text": (
                    "Fast deterministic MinHash LSH removes near duplicates "
                    "from large training sets cleanly."
                ),
                "source": "web",
            },
            {
                "id": "r2",
                "text": (
                    "Fast deterministic MinHash LSH removes near duplicates "
                    "from large training sets reliably."
                ),
                "source": "web",
            },
            {
                "id": "r3",
                "text": (
                    "Completely separate document describing Linux epoll event "
                    "loops and nonblocking sockets."
                ),
                "source": "docs",
            },
        ],
    )

    code = main(
        [
            "dedup",
            str(inp),
            "-o",
            str(out),
            "--threshold",
            "0.7",
            "--ngram-size",
            "3",
            "--removed-out",
            str(removed),
            "--stats-out",
            str(stats),
            "--json",
        ]
    )
    assert code == 0

    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["kept_documents"] == 2
    assert stdout_data["removed_documents"] == 1

    kept_rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in kept_rows] == ["r1", "r3"]
    assert kept_rows[0]["source"] == "web"

    removed_rows = [json.loads(line) for line in removed.read_text(encoding="utf-8").splitlines()]
    assert len(removed_rows) == 1
    assert removed_rows[0]["doc_id"] == "r2"
    assert removed_rows[0]["kept_id"] == "r1"
    assert removed_rows[0]["match_type"] == "near"

    stats_data = json.loads(stats.read_text(encoding="utf-8"))
    assert stats_data["near_duplicates_removed"] == 1


def test_cli_dedup_csv_and_txt_round_trip(tmp_path: Path) -> None:
    csv_in = tmp_path / "reviews.csv"
    csv_out = tmp_path / "reviews_clean.csv"
    with csv_in.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["review_id", "body", "rating"])
        writer.writeheader()
        writer.writerow(
            {"review_id": "1", "body": "great keyboard with tactile switches", "rating": "5"}
        )
        writer.writerow(
            {"review_id": "2", "body": "great keyboard with tactile switches", "rating": "5"}
        )
        writer.writerow(
            {"review_id": "3", "body": "battery drained quickly during travel", "rating": "2"}
        )

    code = main(
        [
            "dedup",
            str(csv_in),
            "-o",
            str(csv_out),
            "--text-field",
            "body",
            "--id-field",
            "review_id",
        ]
    )
    assert code == 0

    with csv_out.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["review_id"] for r in rows] == ["1", "3"]
    assert rows[1]["rating"] == "2"

    txt_in = tmp_path / "lines.txt"
    txt_out = tmp_path / "lines_clean.txt"
    txt_in.write_text("alpha beta gamma\nalpha beta gamma\ndelta epsilon zeta\n", encoding="utf-8")
    assert main(["dedup", str(txt_in), "-o", str(txt_out), "--ngram-size", "2"]) == 0
    assert txt_out.read_text(encoding="utf-8").splitlines() == [
        "alpha beta gamma",
        "delta epsilon zeta",
    ]


def test_cli_clusters_json_and_jsonl_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = tmp_path / "docs.jsonl"
    _write_jsonl(
        inp,
        [
            {"id": "d0", "text": "one two three four five six seven eight nine ten"},
            {"id": "d1", "text": "one two three four five six seven eight nine eleven"},
            {"id": "d2", "text": "completely different sentence about astronomy and telescopes"},
        ],
    )

    code = main(
        [
            "clusters",
            str(inp),
            "--threshold",
            "0.7",
            "--ngram-size",
            "3",
            "--format-out",
            "json",
            "--include-text",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cluster_count"] == 1
    assert payload["clusters"][0]["size"] == 2
    assert "snippet" in payload["clusters"][0]["members"][0]


def test_cli_check_leakage_exit_codes_and_clean_eval_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "test.jsonl"
    clean_eval = tmp_path / "test_clean.jsonl"

    _write_jsonl(
        train_path,
        [
            {
                "id": "tr1",
                "text": (
                    "Compute the eigenvalues of a real symmetric tridiagonal matrix efficiently."
                ),
            },
            {
                "id": "tr2",
                "text": (
                    "How does TCP congestion control adjust the congestion window on packet loss?"
                ),
            },
        ],
    )
    _write_jsonl(
        eval_path,
        [
            {
                "id": "ev1",
                "text": (
                    "Compute the eigenvalues of a real symmetric tridiagonal matrix accurately."
                ),
            },
            {
                "id": "ev2",
                "text": "Summarize the historical trade routes across the Mediterranean sea.",
            },
        ],
    )

    # Without --fail-on-leakage, exit code is 0 even when leakage exists.
    code_ok = main(
        [
            "check-leakage",
            str(train_path),
            str(eval_path),
            "--threshold",
            "0.65",
            "--ngram-size",
            "3",
            "--format-out",
            "json",
            "--clean-eval-out",
            str(clean_eval),
        ]
    )
    assert code_ok == 0
    report = json.loads(capsys.readouterr().out)
    assert report["contaminated_eval_count"] == 1
    assert report["clean_eval_count"] == 1
    assert report["matches"][0]["eval_id"] == "ev1"
    assert report["matches"][0]["train_id"] == "tr1"

    decontaminated = [
        json.loads(line) for line in clean_eval.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["id"] for row in decontaminated] == ["ev2"]

    # With --fail-on-leakage, exit code must be 2.
    code_fail = main(
        [
            "check-leakage",
            str(train_path),
            str(eval_path),
            "--threshold",
            "0.65",
            "--ngram-size",
            "3",
            "--fail-on-leakage",
        ]
    )
    assert code_fail == 2
    capsys.readouterr()

    # With --max-leakage-rate 0.25 (actual is 0.5), exit code must be 2.
    code_rate_fail = main(
        [
            "check-leakage",
            str(train_path),
            str(eval_path),
            "--threshold",
            "0.65",
            "--ngram-size",
            "3",
            "--max-leakage-rate",
            "0.25",
        ]
    )
    assert code_rate_fail == 2


def test_cli_estimate_and_error_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["estimate", "--threshold", "0.85", "--num-perm", "128", "--format-out", "json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["bands"] * data["rows"] <= 128
    assert len(data["curve"]) > 5

    missing_code = main(["clusters", str(tmp_path / "does_not_exist.jsonl")])
    assert missing_code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_char_shingles_and_jsonl_clusters_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = tmp_path / "char_docs.jsonl"
    _write_jsonl(
        inp,
        [
            {"id": "c0", "text": "internationalization_pipeline_config_v1"},
            {"id": "c1", "text": "internationalization_pipeline_config_v2"},
            {"id": "c2", "text": "completely_different_identifier_xyz"},
        ],
    )

    code = main(
        [
            "clusters",
            str(inp),
            "--shingle-mode",
            "char",
            "--ngram-size",
            "5",
            "--threshold",
            "0.75",
            "--no-verify",
            "--format-out",
            "jsonl",
        ]
    )
    assert code == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 1
    cluster = json.loads(lines[0])
    assert cluster["size"] == 2
    assert {m["doc_id"] for m in cluster["members"]} == {"c0", "c1"}
