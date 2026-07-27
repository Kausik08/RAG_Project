"""
vector_store.py
----------------
Stage 2 of the RAG pipeline: turn text chunks into embeddings and store
them in a FAISS index for fast similarity search.

We use 'all-MiniLM-L6-v2' (sentence-transformers) because it's small,
fast on CPU, and a common, defensible baseline choice in interviews.
"""

import os
import pickle
from typing import List, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from ingest import Chunk


class VectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index: faiss.Index | None = None
        self.chunks: List[Chunk] = []

    def build(self, chunks: List[Chunk]) -> None:
        """Embed all chunks and build a FAISS index (cosine similarity via inner product on normalized vectors)."""
        self.chunks = chunks
        texts = [c.text for c in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

        # Normalize so inner product == cosine similarity
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 4) -> List[Tuple[Chunk, float]]:
        """Return the top_k most similar chunks to the query, with similarity scores."""
        if self.index is None:
            raise RuntimeError("Index not built yet. Call build() or load() first.")

        query_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_emb)

        scores, indices = self.index.search(query_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def save(self, dirpath: str) -> None:
        os.makedirs(dirpath, exist_ok=True)
        faiss.write_index(self.index, os.path.join(dirpath, "index.faiss"))
        with open(os.path.join(dirpath, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self, dirpath: str) -> None:
        self.index = faiss.read_index(os.path.join(dirpath, "index.faiss"))
        with open(os.path.join(dirpath, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)


if __name__ == "__main__":
    from ingest import load_and_chunk_directory

    chunks = load_and_chunk_directory("data")
    store = VectorStore()
    store.build(chunks)
    store.save("vector_index")
    print(f"Built and saved index with {len(chunks)} chunks.")

    results = store.search("What is this document about?", top_k=3)
    for chunk, score in results:
        print(f"\n[score={score:.3f}] {chunk.source}\n{chunk.text[:200]}")
