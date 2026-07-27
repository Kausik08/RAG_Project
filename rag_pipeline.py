"""
rag_pipeline.py
----------------
Stage 3: combine retrieval (VectorStore) with generation (an LLM) to
produce a grounded answer with citations back to source chunks.

Design notes for interviews:
- We pass ONLY the retrieved chunks to the LLM as context (not the
  whole corpus) -> keeps cost/latency low and reduces hallucination.
- The prompt explicitly instructs the model to say "I don't know" if
  the answer isn't in the provided context -> a basic but important
  grounding/guardrail technique.
"""

import os
from typing import List, Tuple

from anthropic import Anthropic

from ingest import Chunk
from vector_store import VectorStore

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the
provided context. If the answer is not contained in the context, say
"I don't have enough information in the provided documents to answer that."
Always mention which source file(s) you used."""


def build_context_block(results: List[Tuple[Chunk, float]]) -> str:
    blocks = []
    for chunk, score in results:
        blocks.append(f"[Source: {chunk.source} | relevance: {score:.2f}]\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


class RAGPipeline:
    def __init__(self, vector_store: VectorStore, model: str = "claude-sonnet-4-6"):
        self.store = vector_store
        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model

    def answer(self, question: str, top_k: int = 4) -> dict:
        results = self.store.search(question, top_k=top_k)
        context = build_context_block(results)

        user_message = f"Context:\n{context}\n\nQuestion: {question}"

        response = self.client.messages.create(
            model=self.model,
            max_tokens=500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        answer_text = "".join(
            block.text for block in response.content if block.type == "text"
        )

        return {
            "question": question,
            "answer": answer_text,
            "sources": [c.source for c, _ in results],
            "retrieved_chunks": [
                {"source": c.source, "score": round(score, 3), "text": c.text[:200]}
                for c, score in results
            ],
        }


if __name__ == "__main__":
    store = VectorStore()
    store.load("vector_index")

    pipeline = RAGPipeline(store)
    result = pipeline.answer("Summarize the key points of the document.")

    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:", result["sources"])
