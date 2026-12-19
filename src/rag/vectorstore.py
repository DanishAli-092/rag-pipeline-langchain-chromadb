"""Persistent ChromaDB vector store."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, List

import chromadb
import numpy as np
from langchain_core.documents import Document


class VectorStore:
    """Stores document chunks and their embeddings in a persistent ChromaDB collection."""

    def __init__(
        self,
        collection_name: str = "pdf_documents",
        persist_directory: str | Path = "data/vector_store",
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Document embeddings for RAG"},
        )
        print(f"Vector store ready. Collection '{collection_name}' has {self.count()} documents")

    def count(self) -> int:
        return self.collection.count()

    def add_documents(self, documents: List[Document], embeddings: np.ndarray) -> None:
        """Add documents with their pre-computed embeddings."""
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        if not documents:
            return

        ids, metadatas, texts = [], [], []
        for i, doc in enumerate(documents):
            ids.append(f"doc_{uuid.uuid4().hex[:8]}_{i}")
            metadata: dict[str, Any] = dict(doc.metadata)
            metadata["doc_index"] = i
            metadata["content_length"] = len(doc.page_content)
            metadatas.append(metadata)
            texts.append(doc.page_content)

        self.collection.add(
            ids=ids,
            embeddings=[e.tolist() for e in embeddings],
            metadatas=metadatas,
            documents=texts,
        )
        print(f"Added {len(documents)} documents. Total in collection: {self.count()}")

    def reset(self) -> None:
        """Delete and recreate the collection (useful before re-ingesting)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
