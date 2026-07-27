"""
app.py
------
Stage 4: expose the RAG pipeline as a REST API using FastAPI.

Run with:
    uvicorn app:app --reload --port 8000

Then POST to /ask with JSON: {"question": "..."}
"""

from fastapi import FastAPI
from pydantic import BaseModel

from vector_store import VectorStore
from rag_pipeline import RAGPipeline

app = FastAPI(title="Document Q&A RAG API", version="1.0")

store = VectorStore()
store.load("vector_index")
pipeline = RAGPipeline(store)


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 4


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    result = pipeline.answer(request.question, top_k=request.top_k)
    return result
