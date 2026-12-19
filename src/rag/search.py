"""Retrieval and answer generation (the "R" and "G" in RAG)."""

from __future__ import annotations

import os
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage

from .embedding import EmbeddingManager
from .vectorstore import VectorStore

DEFAULT_LLM_MODEL = "llama-3.1-8b-instant"

PROMPT_TEMPLATE = """You are a helpful assistant. Answer ONLY using the context below.
If the answer is not in the context, reply exactly: "I could not find this in the provided documents."

Context:
{context}

Question: {question}

Answer:"""


class RAGRetriever:
    """Finds the chunks most similar to a query."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager) -> None:
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.generate_embeddings([query], show_progress=False)[0]
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )

        retrieved: List[Dict[str, Any]] = []
        if not results["documents"] or not results["documents"][0]:
            return retrieved

        rows = zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
        for rank, (doc_id, content, metadata, distance) in enumerate(rows, start=1):
            similarity = 1 / (1 + distance)
            if similarity >= score_threshold:
                retrieved.append(
                    {
                        "id": doc_id,
                        "content": content,
                        "metadata": metadata,
                        "similarity_score": similarity,
                        "distance": distance,
                        "rank": rank,
                    }
                )
        return retrieved


def get_llm(model_name: str = DEFAULT_LLM_MODEL, temperature: float = 0.1, max_tokens: int = 1024):
    """Create a Groq chat model. Requires ``GROQ_API_KEY`` in the environment or ``.env``."""
    from dotenv import load_dotenv
    from langchain_groq import ChatGroq

    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    model_name = os.getenv("GROQ_MODEL", model_name)
    return ChatGroq(api_key=api_key, model=model_name, temperature=temperature, max_tokens=max_tokens)


def answer_question(
    query: str,
    retriever: RAGRetriever,
    llm,
    top_k: int = 5,
    min_score: float = 0.1,
) -> Dict[str, Any]:
    """Retrieve context for ``query`` and generate a grounded answer with sources."""
    results = retriever.retrieve(query, top_k=top_k, score_threshold=min_score)
    if not results:
        return {"answer": "No relevant context found.", "sources": [], "confidence": 0.0}

    context = "\n\n".join(doc["content"] for doc in results)
    prompt = PROMPT_TEMPLATE.format(context=context, question=query)
    response = llm.invoke([HumanMessage(content=prompt)])

    sources = [
        {
            "source": doc["metadata"].get("source_file", doc["metadata"].get("source", "unknown")),
            "page": doc["metadata"].get("page", "-"),
            "score": round(doc["similarity_score"], 3),
        }
        for doc in results
    ]
    return {
        "answer": response.content,
        "sources": sources,
        "confidence": max(doc["similarity_score"] for doc in results),
    }
