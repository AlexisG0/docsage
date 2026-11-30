"""Benchmark chunking and retrieval configurations on a synthetic, seeded dataset.

Usage: uv run python benchmarks/run.py [--docs 40] [--seed 7] [--k 5]

Everything is generated locally and embedded with the hashing embedder, so the run is offline
and the numbers are reproducible. Prints a Markdown table.
"""

from __future__ import annotations

import argparse
import random

from docsage.chunking import (
    Chunker,
    FixedSizeChunker,
    RecursiveChunker,
    SentenceWindowChunker,
    chunk_documents,
)
from docsage.embeddings import load_embedder
from docsage.eval import EvalExample, evaluate
from docsage.keyword import BM25Index
from docsage.loaders.base import Document
from docsage.retrieval import HybridRetriever
from docsage.vectorstore import InMemoryVectorStore

FILLER = [
    "the",
    "service",
    "configuration",
    "option",
    "value",
    "default",
    "when",
    "enabled",
    "request",
    "server",
    "client",
    "this",
    "to",
    "set",
    "use",
    "for",
    "and",
    "in",
    "is",
    "of",
    "a",
    "can",
    "be",
    "with",
    "must",
    "by",
    "on",
    "an",
    "if",
    "it",
    "are",
    "as",
]
SYLLABLES = [
    "ba",
    "ko",
    "ri",
    "tu",
    "ve",
    "mo",
    "la",
    "zen",
    "dra",
    "pli",
    "sko",
    "hu",
    "qui",
    "nor",
    "fel",
    "ty",
    "ar",
    "ex",
]


def _word(rng: random.Random) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(3))


def _pool(rng: random.Random, size: int = 30) -> list[str]:
    return sorted({_word(rng) for _ in range(size)})


def _sentence(rng: random.Random, terms: list[str]) -> str:
    words = [rng.choice(FILLER) for _ in range(14)]
    for term in terms:
        words.insert(rng.randrange(len(words)), term)
    return " ".join(words).capitalize() + "."


def make_corpus(n_docs: int, seed: int) -> tuple[list[Document], list[EvalExample]]:
    """Each document has 6 sections; one sentence per document carries the question terms."""
    rng = random.Random(seed)
    pool = _pool(rng)
    docs: list[Document] = []
    examples: list[EvalExample] = []
    for i in range(n_docs):
        path = f"doc{i:03d}.md"
        topic = _word(rng)
        answer_section = rng.randrange(2, 6)
        key_terms = rng.sample(pool, 3)
        parts = [f"# {topic.capitalize()} guide\n"]
        for s in range(6):
            parts.append(f"## Section {s}\n")
            sents = [_sentence(rng, rng.sample(pool, 2)) for _ in range(6)]
            if s == answer_section:
                sents[2] = _sentence(rng, key_terms)
            parts.append(" ".join(sents) + "\n")
        docs.append(Document(text="\n".join(parts), path=path, title=f"{topic} guide"))
        question = f"how does {key_terms[0]} relate to {key_terms[1]} and {key_terms[2]}"
        examples.append(EvalExample(question=question, relevant=[path]))
    return docs, examples


CHUNKERS: dict[str, Chunker] = {
    "fixed-400/50": FixedSizeChunker(400, 50),
    "fixed-1200/150": FixedSizeChunker(1200, 150),
    "recursive-800": RecursiveChunker(800),
    "sentence-window-1": SentenceWindowChunker(1),
}
RETRIEVAL = {
    "bm25": (1.0, 0.0),
    "vector": (0.0, 1.0),
    "hybrid (1:1)": (1.0, 1.0),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    docs, examples = make_corpus(args.docs, args.seed)
    embedder = load_embedder("hashing")
    print(f"{args.docs} documents, {len(examples)} questions, seed {args.seed}, k={args.k}\n")
    print(f"| chunking | retrieval | chunks | recall@{args.k} | MRR | nDCG@{args.k} |")
    print("|---|---|---:|---:|---:|---:|")
    for cname, chunker in CHUNKERS.items():
        chunks = chunk_documents(docs, chunker)
        index = BM25Index()
        index.add(chunks)
        store = InMemoryVectorStore(embedder.dimension)
        store.upsert(chunks, embedder.embed([c.text for c in chunks]))
        for rname, (kw, vec) in RETRIEVAL.items():
            retriever = HybridRetriever(
                store, index, embedder, keyword_weight=kw, vector_weight=vec
            )
            r = evaluate(retriever, examples, k=args.k)
            print(
                f"| {cname} | {rname} | {len(chunks)} | "
                f"{r.recall:.3f} | {r.mrr:.3f} | {r.ndcg:.3f} |"
            )


if __name__ == "__main__":
    main()
