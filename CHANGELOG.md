# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2026-12-23

### Added
- `GET /documents` and `DELETE /documents` endpoints to list and remove indexed documents.
- `docsage list` and `docsage remove` CLI commands.
- `docsage --version` flag.

### Fixed
- `docsage ingest` skips unreadable or corrupt PDFs with a message instead of aborting the run.
- `docsage ingest` summary no longer counts skipped files as indexed and now reports them.
- `docsage ask` reports an unknown `--llm` or a missing provider extra as an error instead of a traceback.

## [0.1.0] - 2026-12-04

### Added
- Markdown, HTML and PDF loaders that keep source metadata.
- Fixed-size, heading-aware and sentence-window chunking strategies.
- Embedding interface with a deterministic hashing embedder, an optional
  sentence-transformers backend, an embedding cache and incremental ingestion.
- BM25 index with persistence, hybrid retrieval with reciprocal rank fusion and
  optional cross-encoder reranking.
- Query rewriting and multi-query expansion.
- LLM provider interface (OpenAI, Anthropic, Ollama) with a scripted fake.
- Grounded answers with inline citations and an answer faithfulness check.
- CLI (`ingest`, `ask`, `stats`, `eval`) and a FastAPI service.
- Retrieval evaluation metrics (recall@k, MRR, nDCG).
- Dockerfile and docker-compose for the API.
- Synthetic benchmark comparing chunkers and retrieval modes.
- Typer documentation example with a labelled question set.
- LanceDB vector store with upsert, delete and metadata filters.
