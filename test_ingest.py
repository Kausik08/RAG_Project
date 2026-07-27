"""
test_ingest.py
---------------
Basic unit tests for the chunking logic. Run with:
    pytest tests/test_ingest.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ingest import chunk_text, clean_text


def test_clean_text_collapses_whitespace():
    raw = "Hello   \n\n  world.\t\tThis is   a test."
    cleaned = clean_text(raw)
    assert "  " not in cleaned
    assert cleaned == "Hello world. This is a test."


def test_chunk_text_respects_overlap():
    text = "A" * 1000
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    # consecutive chunks should overlap by roughly `overlap` characters
    for i in range(len(chunks) - 1):
        assert len(chunks[i]) <= 350


def test_chunk_text_no_empty_chunks():
    text = "Sentence one. Sentence two. Sentence three."
    chunks = chunk_text(text, chunk_size=20, overlap=5)
    assert all(c.strip() for c in chunks)


def test_chunk_text_invalid_overlap_raises():
    try:
        chunk_text("some text", chunk_size=10, overlap=10)
        assert False, "expected ValueError"
    except ValueError:
        pass
