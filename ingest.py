"""
ingest.py
---------
Stage 1 of the RAG pipeline: load raw documents (PDF or TXT) and split
them into overlapping text chunks suitable for embedding.

Why chunking matters:
- Embedding models have a limited context window and work best on
  short, semantically coherent passages.
- Overlap between chunks prevents losing context that straddles a
  chunk boundary (e.g. a sentence cut in half).
"""

import os
import re
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


def load_text_from_file(filepath: str) -> str:
    """Load raw text from a .pdf or .txt file."""
    if filepath.lower().endswith(".pdf"):
        reader = PdfReader(filepath)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    elif filepath.lower().endswith(".txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {filepath}")


def clean_text(text: str) -> str:
    """Collapse excessive whitespace/newlines produced by PDF extraction."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """
    Split text into overlapping chunks by character count.

    chunk_size: target number of characters per chunk
    overlap: number of characters repeated between consecutive chunks
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        # try not to cut mid-sentence: extend to the next period if close by
        if end < text_len:
            next_period = text.find(".", end, end + 100)
            if next_period != -1:
                end = next_period + 1
        chunks.append(text[start:end].strip())
        start = end - overlap if end - overlap > start else end

    return [c for c in chunks if c]


def load_and_chunk_directory(data_dir: str, chunk_size: int = 800, overlap: int = 150) -> List[Chunk]:
    """Process every PDF/TXT file in a directory into a flat list of Chunks."""
    all_chunks: List[Chunk] = []
    for filename in sorted(os.listdir(data_dir)):
        filepath = os.path.join(data_dir, filename)
        if not (filename.lower().endswith(".pdf") or filename.lower().endswith(".txt")):
            continue
        raw_text = load_text_from_file(filepath)
        cleaned = clean_text(raw_text)
        pieces = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append(Chunk(chunk_id=f"{filename}::chunk{i}", source=filename, text=piece))
    return all_chunks


if __name__ == "__main__":
    chunks = load_and_chunk_directory("data")
    print(f"Loaded {len(chunks)} chunks from data/")
    if chunks:
        print("\nSample chunk:\n", chunks[0].text[:300])
