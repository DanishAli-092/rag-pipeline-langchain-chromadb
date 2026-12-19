"""Document loading and chunking utilities.

Loads PDF, TXT and CSV files from a directory into LangChain ``Document``
objects and splits them into overlapping chunks ready for embedding.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdfs(directory: str | Path) -> List[Document]:
    """Load every PDF found (recursively) under ``directory``."""
    documents: List[Document] = []
    pdf_files = sorted(Path(directory).glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files to process")

    for pdf_file in pdf_files:
        try:
            pages = PyPDFLoader(str(pdf_file)).load()
            for page in pages:
                page.metadata["source_file"] = pdf_file.name
                page.metadata["file_type"] = "pdf"
            documents.extend(pages)
            print(f"  ✓ {pdf_file.name}: {len(pages)} pages")
        except Exception as exc:  # noqa: BLE001 - keep processing other files
            print(f"  ✗ {pdf_file.name}: {exc}")

    return documents


def load_text_files(directory: str | Path) -> List[Document]:
    """Load every ``.txt`` file (recursively) under ``directory``."""
    documents: List[Document] = []
    for txt_file in sorted(Path(directory).glob("**/*.txt")):
        docs = TextLoader(str(txt_file), encoding="utf-8").load()
        for doc in docs:
            doc.metadata["source_file"] = txt_file.name
            doc.metadata["file_type"] = "txt"
        documents.extend(docs)
    return documents


def load_csv_files(directory: str | Path) -> List[Document]:
    """Load every ``.csv`` file (recursively) under ``directory``; one document per row."""
    documents: List[Document] = []
    for csv_file in sorted(Path(directory).glob("**/*.csv")):
        docs = CSVLoader(str(csv_file), encoding="utf-8").load()
        for doc in docs:
            doc.metadata["source_file"] = csv_file.name
            doc.metadata["file_type"] = "csv"
        documents.extend(docs)
    return documents


def load_all_documents(data_dir: str | Path = "data") -> List[Document]:
    """Load PDF, TXT and CSV documents from ``data_dir``."""
    documents = load_pdfs(data_dir) + load_text_files(data_dir) + load_csv_files(data_dir)
    print(f"Total documents loaded: {len(documents)}")
    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks
