# Interview preparation

## Project introduction (adapt after studying the code)

This project explores local hybrid bm25 and vector retrieval with rank fusion, persistent indexing and grounded extracts. SearchEngine owns the SQLite connection and in-memory indexes. HashEncoder maps tokens to deterministic normalized vectors. NeuralEncoder optionally uses SentenceTransformer. Ingestion replaces chunks from a source transactionally, then rebuilds indexes and invalidates cached queries. Search fuses the top candidates with reciprocal rank fusion. The benchmark compares local configurations under a documented workload. I would not generalize those results to production traffic.

## Questions and answers

**Why use BM25 and vectors?**

BM25 rewards exact rare terms; vectors can help match related terms when a neural encoder is used. Rank fusion avoids comparing raw scores from different scales.

**What is reciprocal rank fusion?**

Add 1/(60 + rank) for each retrieved candidate in each ranking.

**Why clear the cache after updates?**

Cached hits can contain outdated text or rankings.

**Why SQLite?**

Local durable storage and transactions without a database server.

**How would you scale?**

Persist embeddings, add approximate nearest-neighbor indexes, and shard only after measuring workload needs.

## Learn and explain

For N chunks, d vector dimensions, P matching postings, and M matching lexical documents, vector scoring is O(Nd) plus O(N log N) sorting; BM25 is O(P + M log M). Dense vectors use O(Nd) memory; the inverted index uses O(total distinct chunk-term pairs). LRU lookup is amortized O(1).

Default hash vectors are lexical, not neural semantic embeddings. The optional sentence-transformers adapter requires a separate model download and was not exercised. Retrieval is exact, not HNSW/FAISS. Answers are cited extracts, not generated LLM answers or hallucination detection. Updates rebuild the full in-memory index; no multi-process or network service. Synthetic identifier queries are deliberately easy and do not establish real-world retrieval quality.
