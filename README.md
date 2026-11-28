# Hybrid RAG Search Engine

Local hybrid BM25 and vector retrieval with rank fusion, persistent indexing and grounded extracts.

## Architecture

```text
Text files → overlapping chunks → SQLite → BM25 postings + normalized vector matrix → reciprocal rank fusion → LRU cache → cited extracts
```

## Run locally (Python 3.11–3.13 recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python cli.py index examples
python cli.py query "What is BM25 retrieval?"
python benchmark.py
```

Optional neural retrieval: `pip install -r requirements-neural.txt`, then pass `--neural` before the subcommand. Use a separate database when experimenting. Real evaluation option: [BEIR](https://github.com/beir-cellar/beir). No dataset download is needed for the demo.

## Design and results

- [High- and low-level design](docs/design.md)
- [Interview walkthrough](docs/interview.md)
- [Local benchmark output](reports/benchmark.json)
- [Unit test output](reports/tests.txt)
- [Benchmark environment](reports/environment.json)

Benchmark scope: 1000 synthetic chunks, 100 exact-identifier queries; warm cache benchmark; Python allocations only, excludes native arrays and index construction.

## Limitations

Default hash vectors are lexical, not neural semantic embeddings. The optional sentence-transformers adapter requires a separate model download and was not exercised. Retrieval is exact, not HNSW/FAISS. Answers are cited extracts, not generated LLM answers or hallucination detection. Updates rebuild the full in-memory index; no multi-process or network service. Synthetic identifier queries are deliberately easy and do not establish real-world retrieval quality.

Docker and GitHub Actions configuration are supplied but have not been executed in this environment. Benchmark timings depend on hardware and workload; rerun locally before drawing conclusions. This is an educational reference implementation; understand and modify it before representing it as your own work.
