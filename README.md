# dedup-minhash-cli

Pure-Python MinHash and Locality-Sensitive Hashing (LSH) CLI for exact and near-duplicate text deduplication, duplicate cluster inspection, and train/eval contamination detection on JSONL, CSV/TSV, and TXT datasets.

Runtime uses the Python 3.10+ standard library only (zero third-party runtime dependencies). Hashing uses BLAKE2b 64-bit shingle digests and seeded universal hash permutations over the Mersenne prime `2^61 - 1`, guaranteeing identical output across processes, machines, and Python runs.

## Architecture

```text
  JSONL / CSV / TXT Corpus
             |
             v
  +-------------------------+
  | Normalization & SHA-256 | ---> O(n) exact duplicate grouping
  +-------------------------+
             | unique normalized representatives
             v
  +-------------------------+
  | Word / Char n-gram      | ---> deterministic 64-bit BLAKE2b shingles
  | Shingling               |
  +-------------------------+
             |
             v
  +-------------------------+
  | Seeded MinHash          | ---> k universal-hash permutations (mod 2^61 - 1)
  +-------------------------+
             |
             v
  +-------------------------+
  | LSH Banding Index       | ---> auto-optimized (bands, rows) S-curve buckets
  +-------------------------+
             | candidate pairs
             v
  +-------------------------+
  | Exact Jaccard Check +   | ---> dedup output | cluster report | leakage gate
  | Union-Find Clustering   |
  +-------------------------+
```

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/amanhammadK/dedup-minhash-cli.git
```

For local development with lint and test tools:

```bash
git clone https://github.com/amanhammadK/dedup-minhash-cli.git
cd dedup-minhash-cli
pip install -e ".[dev]"
```

## Quick Start

### 1. Deduplicate a JSONL corpus

```bash
dedup-minhash dedup train_raw.jsonl -o train_clean.jsonl \
  --text-field text \
  --threshold 0.8 \
  --ngram-size 5 \
  --num-perm 128 \
  --keep longest \
  --removed-out removed.jsonl
```

Sample output:

```text
Deduplication Summary
  Total documents:       10000
  Kept documents:        8412
  Removed duplicates:    1588 (15.88%)
    Exact duplicates:    942
    Near duplicates:     646
  Duplicate clusters:    1124
  Empty documents:       0
  LSH candidates tested: 819
  LSH configuration:     bands=14, rows=9, num_perm=128, threshold=0.8
  Output written to:     train_clean.jsonl
```

### 2. Inspect duplicate clusters

```bash
dedup-minhash clusters corpus.jsonl --threshold 0.8 --include-text
```

Sample output:

```text
Duplicate Cluster Report
  Total documents:       500
  Clusters found:        2
  Clustered documents:   5
  LSH candidates tested: 4
  LSH configuration:     bands=14, rows=9, num_perm=128, threshold=0.8

Cluster #0 (size=3, rep=doc-12 [idx=12]):
  [REP  ] idx=12 id=doc-12 jaccard=1.0000 | Distributed transformer training on large web scrapes...
  [EXACT] idx=84 id=doc-84 jaccard=1.0000 | Distributed transformer training on large web scrapes...
  [NEAR ] idx=191 id=doc-191 jaccard=0.8636 | Distributed transformer training on large web scrapes...
```

### 3. Check train/eval split contamination (LLM benchmark hygiene)

Detect exact and near-duplicate overlap between a training split and an evaluation split, optionally writing a decontaminated eval file and failing CI with exit code `2` when contamination is found:

```bash
dedup-minhash check-leakage train.jsonl test.jsonl \
  --threshold 0.75 \
  --ngram-size 5 \
  --clean-eval-out test_decontaminated.jsonl \
  --fail-on-leakage
```

Sample output:

```text
Cross-Split Contamination Report
  Train documents:       50000
  Eval documents:        1000
  Contaminated eval:     14 (1.40%)
    Exact matches:       6
    Near matches:        8
  Clean eval documents:  986
  LSH candidates tested: 39
  LSH configuration:     bands=18, rows=7, num_perm=128, threshold=0.75

Contamination Matches:
  [EXACT] eval=q-042 (idx=42) <- train=tr-18904 (idx=18904) jaccard=1.0000
  [NEAR ] eval=q-117 (idx=117) <- train=tr-09412 (idx=9412) jaccard=0.8421
```

### 4. Inspect LSH banding S-curve probabilities

```bash
dedup-minhash estimate --threshold 0.8 --num-perm 128
```

Sample output:

```text
LSH Banding Parameter Estimate
  Target threshold:  0.8000
  Permutations:      128 (used: 126)
  Bands x Rows:      14 x 9
  Inflection (1/b)^(1/r): 0.7459
  P(candidate | s=0.80): 0.8670

  Jaccard   P(candidate)   Curve
    0.50         0.0270    #
    0.70         0.4382    ###########
    0.80         0.8670    #####################
    0.90         0.9990    ########################
```

## Subcommands and Flags

### Subcommands

| Subcommand | Purpose |
| --- | --- |
| `dedup INPUT -o OUTPUT` | Remove exact and near-duplicate records while preserving corpus order and schema. |
| `clusters INPUT` | Report connected duplicate clusters in `text`, `json`, or `jsonl` format. |
| `check-leakage TRAIN EVAL` | Check for exact and near-duplicate overlap from `TRAIN` into `EVAL`, with optional CI exit gate and clean eval export. |
| `estimate` | Compute optimal `(bands, rows)` and candidate hit probabilities across Jaccard similarities. |

### Key Options

| Flag | Default | Description |
| --- | --- | --- |
| `-t, --threshold FLOAT` | `0.8` | Jaccard similarity threshold in `(0, 1]`. |
| `-n, --ngram-size INT` | `5` | Word or character n-gram shingle length. |
| `--shingle-mode {word,char}` | `word` | Shingle tokenization unit. |
| `-p, --num-perm INT` | `128` | Number of MinHash permutations. |
| `--bands INT` / `--rows INT` | auto | Explicit LSH bands and rows (`bands * rows <= num_perm`). Auto-optimized if omitted. |
| `--seed INT` | `42` | Seed for deterministic universal hash permutations. |
| `--no-normalize` | off | Keep original casing, Unicode form, and internal spacing. |
| `--strip-punctuation` | off | Remove punctuation tokens during normalization and shingling. |
| `--no-verify` | off | Use MinHash estimated Jaccard instead of exact shingle Jaccard verification. |
| `--exact-only` | off | Skip MinHash LSH and match normalized SHA-256 digests only. |
| `-f, --format {auto,jsonl,csv,txt}` | `auto` | Input format (inferred from file extension by default). |
| `--text-field NAME` | `text` | JSONL key (supports dot paths like `meta.body`) or CSV column name. |
| `--id-field NAME` | `id`/index | Optional JSONL key or CSV column name for document identifiers. |
| `--skip-malformed` | off | Skip malformed JSONL/CSV rows instead of aborting. |
| `--keep {first,longest,shortest}` | `first` | Representative kept per cluster (`dedup` and `clusters`). |
| `--removed-out PATH` | none | Write removed duplicate audit records as JSONL (`dedup`). |
| `--clean-eval-out PATH` | none | Write decontaminated evaluation split (`check-leakage`). |
| `--fail-on-leakage` | off | Exit with code `2` if any eval contamination is detected (`check-leakage`). |
| `--max-leakage-rate FLOAT` | none | Exit with code `2` if contamination rate exceeds the threshold (`check-leakage`). |

### Exit Codes

- `0`: Success (and within any configured leakage limit).
- `1`: Invalid arguments, missing file, schema mismatch, or malformed input.
- `2`: Contamination detected above limit in `check-leakage`.

## Python API

```python
from dedup_minhash import Document, MinHashConfig, check_leakage, deduplicate_documents

docs = [
    Document(index=0, doc_id="a", text="deterministic minhash deduplication for llm corpora", raw={}),
    Document(index=1, doc_id="b", text="deterministic minhash deduplication for llm datasets", raw={}),
]
config = MinHashConfig(threshold=0.6, ngram_size=3, num_perm=128, seed=42)
result = deduplicate_documents(docs, config, keep="first")
print(result.kept_count, result.removed_count)
```

## Development and Testing

```bash
ruff format --check src tests
ruff check src tests
pytest -q
python -m dedup_minhash --help
```

## License

MIT License. See [LICENSE](LICENSE).
