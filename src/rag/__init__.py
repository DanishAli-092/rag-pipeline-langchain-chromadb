"""RAG pipeline: load documents, embed them into ChromaDB and answer questions with a Groq LLM.

Command-line usage::

    rag ingest                 # load ./data, chunk, embed and store in ChromaDB
    rag ask "What is supervised learning?"
"""

from __future__ import annotations

import argparse

__version__ = "0.1.0"


def ingest(data_dir: str, store_dir: str, reset: bool = False) -> None:
    from .data_loader import load_all_documents, split_documents
    from .embedding import EmbeddingManager
    from .vectorstore import VectorStore

    store = VectorStore(persist_directory=store_dir)
    if reset:
        store.reset()
    chunks = split_documents(load_all_documents(data_dir))
    embeddings = EmbeddingManager().generate_embeddings([c.page_content for c in chunks])
    store.add_documents(chunks, embeddings)


def ask(question: str, store_dir: str, top_k: int) -> None:
    from .embedding import EmbeddingManager
    from .search import RAGRetriever, answer_question, get_llm
    from .vectorstore import VectorStore

    retriever = RAGRetriever(VectorStore(persist_directory=store_dir), EmbeddingManager())
    result = answer_question(question, retriever, get_llm(), top_k=top_k)

    print("\nAnswer:\n" + result["answer"])
    if result["sources"]:
        print("\nSources:")
        for src in result["sources"]:
            print(f"  - {src['source']} (page {src['page']}, score {src['score']})")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Retrieval-Augmented Generation over your documents")
    parser.add_argument("--store", default="data/vector_store", help="ChromaDB persist directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Load, chunk and embed documents")
    p_ingest.add_argument("--data", default="data", help="Folder containing PDF/TXT/CSV files")
    p_ingest.add_argument("--reset", action="store_true", help="Clear the collection before ingesting")

    p_ask = sub.add_parser("ask", help="Ask a question about the ingested documents")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(args.data, args.store, args.reset)
    else:
        ask(args.question, args.store, args.top_k)


if __name__ == "__main__":
    main()
