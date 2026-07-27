# Document Q&A — Retrieval-Augmented Generation (RAG) Pipeline

An end-to-end RAG system that lets you ask natural-language questions
over your own documents (PDF or TXT) and get grounded answers with
source citations — built from scratch (no LangChain/LlamaIndex) so
every stage is interview-defensible.

## Why this project

Most fresher ML portfolios stop at "trained a classifier on Kaggle."
This project demonstrates the architecture behind real-world LLM
applications (the same pattern used in customer-support bots, internal
knowledge assistants, and search copilots), and shows engineering
beyond modeling: chunking strategy, vector search, prompt grounding,
an API layer, and a demo UI.

## Architecture

```
PDFs/TXT files
      │
      ▼
[1] ingest.py        → load files, clean text, split into overlapping chunks
      │
      ▼
[2] vector_store.py  → embed chunks (MiniLM) and index them in FAISS
      │
      ▼
[3] rag_pipeline.py  → embed the user's question, retrieve top-k similar
      │                  chunks, pass them as context to an LLM (Claude)
      ▼
[4] app.py            → FastAPI endpoint (POST /ask) wrapping the pipeline
      │
      ▼
[5] streamlit_app.py → simple chat UI for a live demo
```

## Project structure

```
rag_project/
├── data/                  # put your source PDFs/TXT files here
│   └── sample_policy.txt  # sample doc for testing
├── src/
│   ├── ingest.py          # Stage 1: load + chunk documents
│   ├── vector_store.py    # Stage 2: embeddings + FAISS index
│   ├── rag_pipeline.py    # Stage 3: retrieval + LLM generation
│   ├── app.py              # Stage 4: FastAPI backend
│   └── streamlit_app.py   # Stage 5: demo UI
├── tests/
│   └── test_ingest.py     # unit tests for chunking logic
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"   # only needed for the generation stage
```

## Running it

```bash
# 1. Build the vector index from documents in data/
cd src
python vector_store.py          # builds vector_index/ from data/sample_policy.txt

# 2. Start the API
uvicorn app:app --reload --port 8000

# 3. (optional) Start the demo UI in a second terminal
streamlit run streamlit_app.py
```

Test the API directly:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do employees get?"}'
```

## Key design decisions (for your interview script)

**Why chunk with overlap?**
Embedding models work best on short, coherent passages. Overlap
(150 chars by default) prevents a sentence that straddles a chunk
boundary from losing context — e.g. a clause split between two chunks
would otherwise be poorly represented in both embeddings.

**Why FAISS with `IndexFlatIP` on normalized vectors?**
Normalizing embeddings to unit length and using inner product is
mathematically equivalent to cosine similarity, which is the standard
metric for semantic similarity. `IndexFlatIP` is an exact (not
approximate) search — appropriate for small-to-medium corpora; for
millions of chunks you'd switch to an approximate index like `IVF` or
`HNSW` to trade a little accuracy for speed.

**Why pass only retrieved chunks to the LLM, not the whole document?**
This is the "retrieval" half of RAG — it keeps the prompt small
(lower cost/latency), keeps the model focused on relevant content, and
is what makes RAG scale to corpora far larger than any model's context
window.

**How do you reduce hallucination?**
The system prompt explicitly instructs the model to say "I don't have
enough information" if the answer isn't in the retrieved context, and
the API response includes the raw retrieved chunks and similarity
scores so you can verify groundedness — a basic but real guardrail.

**What would you improve for production?**
- Hybrid search (BM25 keyword + embedding similarity) for queries with
  exact terms/codes that embeddings alone miss.
- Re-ranking retrieved chunks with a cross-encoder before generation.
- Persisting the vector index in a managed vector DB (Pinecone,
  Weaviate, pgvector) instead of a local FAISS file for multi-user use.
- Chunk-level metadata filtering (e.g. by document date or department).
- Streaming responses and conversation memory for multi-turn chat.

## Testing

```bash
pytest tests/ -v
```

Covers the chunking logic (whitespace cleaning, overlap behavior, no
empty chunks, invalid-parameter handling) — the part of the pipeline
most prone to subtle bugs.

## Extending it

- Swap `all-MiniLM-L6-v2` for a larger embedding model if accuracy
  matters more than speed.
- Add more documents to `data/` and re-run `vector_store.py` to
  rebuild the index.
- Containerize with Docker and deploy the FastAPI service (this is a
  natural next project — see the "Deployed ML App" project idea).
