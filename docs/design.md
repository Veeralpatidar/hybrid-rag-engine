# High-level and low-level design

## High-level design

Text files → overlapping chunks → SQLite → BM25 postings + normalized vector matrix → reciprocal rank fusion → LRU cache → cited extracts

## Low-level design

SearchEngine owns the SQLite connection and in-memory indexes. HashEncoder maps tokens to deterministic normalized vectors. NeuralEncoder optionally uses SentenceTransformer. Ingestion replaces chunks from a source transactionally, then rebuilds indexes and invalidates cached queries. Search fuses the top candidates with reciprocal rank fusion.

## Complexity and trade-offs

For N chunks, d vector dimensions, P matching postings, and M matching lexical documents, vector scoring is O(Nd) plus O(N log N) sorting; BM25 is O(P + M log M). Dense vectors use O(Nd) memory; the inverted index uses O(total distinct chunk-term pairs). LRU lookup is amortized O(1).

## Failure modes and scope

Default hash vectors are lexical, not neural semantic embeddings. The optional sentence-transformers adapter requires a separate model download and was not exercised. Retrieval is exact, not HNSW/FAISS. Answers are cited extracts, not generated LLM answers or hallucination detection. Updates rebuild the full in-memory index; no multi-process or network service. Synthetic identifier queries are deliberately easy and do not establish real-world retrieval quality.

## Reproducing tests and benchmarks

Run `python -m pytest -q` and `python benchmark.py`. See `reports/` for local output. Memory measurements are Python allocation peaks, not whole-process RSS.
