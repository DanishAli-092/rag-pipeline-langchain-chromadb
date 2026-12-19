# RAG Pipeline — LangChain · ChromaDB · Groq

A complete **Retrieval-Augmented Generation (RAG)** pipeline that lets you ask questions about your own documents. It loads PDF, TXT and CSV files, splits them into chunks, embeds them with Sentence-Transformers, stores them in a persistent ChromaDB vector database, and generates grounded answers with a Groq-hosted LLM, citing its sources.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-FF6F00)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![License](https://img.shields.io/badge/License-MIT-green)

---

## How it works

```
 ┌──────────────┐   ┌────────────┐   ┌──────────────────┐   ┌────────────┐
 │ PDF/TXT/CSV  │──▶│  Chunking  │──▶│    Embeddings    │──▶│  ChromaDB  │
 │  (data/)     │   │ 1000 / 200 │   │ all-MiniLM-L6-v2 │   │ (persisted)│
 └──────────────┘   └────────────┘   └──────────────────┘   └─────┬──────┘
                                                                  │ top-k similar chunks
 ┌──────────────┐   ┌──────────────────────────────┐              │
 │   Answer +   │◀──│  Groq LLM (context + query)  │◀─────────────┘
 │   sources    │   └──────────────────────────────┘
 └──────────────┘
```

1. **Ingestion** — `PyPDFLoader`, `TextLoader` and `CSVLoader` read every file under `data/`.
2. **Chunking** — `RecursiveCharacterTextSplitter` (1000 characters, 200 overlap).
3. **Embedding** — `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional vectors).
4. **Storage** — a persistent ChromaDB collection in `data/vector_store/`.
5. **Retrieval** — the query is embedded and the top-k most similar chunks are fetched.
6. **Generation** — a Groq LLM answers **only** from the retrieved context and returns sources with similarity scores.

## Features

- Multi-format ingestion: PDF, plain text and CSV
- Persistent local vector store (no external DB needed)
- Grounded answers with source file, page and similarity score
- Command-line interface (`rag ingest`, `rag ask`)
- Step-by-step Jupyter notebooks covering loaders, embeddings, retrieval, simple, enhanced and advanced RAG (streaming, history, summarisation)

## Project structure

```
.
├── data/
│   ├── pdf/              # Sample ML study notes (4 PDFs)
│   ├── text_files/       # Sample .txt documents
│   └── excel/            # Sample CSV data
├── notebook/
│   ├── document.ipynb    # Document loaders: Text, Directory, PDF, CSV
│   └── pdf_loader.ipynb  # End-to-end pipeline: chunk → embed → store → retrieve → generate
├── src/rag/
│   ├── __init__.py       # CLI entry point (rag ingest / rag ask)
│   ├── data_loader.py    # Loading and chunking
│   ├── embedding.py      # EmbeddingManager (Sentence-Transformers)
│   ├── vectorstore.py    # VectorStore (ChromaDB)
│   └── search.py         # RAGRetriever, Groq LLM and answer generation
├── .env.example
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Getting started

### Prerequisites

- Python **3.12+**
- A free Groq API key from [console.groq.com/keys](https://console.groq.com/keys)

### Installation

**With [uv](https://docs.astral.sh/uv/) (recommended):**

```bash
git clone https://github.com/DanishAli-092/rag-pipeline-langchain-chromadb.git
cd rag-pipeline-langchain-chromadb
uv sync
```

**With pip:**

```bash
git clone https://github.com/DanishAli-092/rag-pipeline-langchain-chromadb.git
cd rag-pipeline-langchain-chromadb
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Configuration

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Open `.env` and set your key:

```
GROQ_API_KEY=your_groq_api_key_here
```

> `.env` is listed in `.gitignore` — never commit your API key.

## Usage

### Command line

```bash
# 1. Build the vector store from everything in ./data
uv run rag ingest            # add --reset to rebuild from scratch

# 2. Ask questions
uv run rag ask "What is supervised learning?"
uv run rag ask "Explain positional encoding in transformers" --top-k 3
```

Example output:

```
Answer:
Unsupervised learning works with unlabeled data to find hidden structure, such as
groups of similar observations, directions of greatest variation or unusual points.

Sources:
  - ml_02_unsupervised_learning.pdf (page 0, score 0.62)
  ...
```

### Python

```python
from rag.embedding import EmbeddingManager
from rag.vectorstore import VectorStore
from rag.search import RAGRetriever, answer_question, get_llm

retriever = RAGRetriever(VectorStore(), EmbeddingManager())
result = answer_question("What is a CNN?", retriever, get_llm(), top_k=3)
print(result["answer"])
print(result["sources"])
```

### Notebooks

```bash
uv run jupyter notebook notebook/
```

Start with `document.ipynb` for the loaders, then `pdf_loader.ipynb` for the full pipeline.

### Using your own documents

Drop your PDF, TXT or CSV files into `data/` (any sub-folder) and run `rag ingest --reset`.

## Tech stack

| Layer          | Tool                                         |
| -------------- | -------------------------------------------- |
| Orchestration  | LangChain                                    |
| Loaders        | PyPDF, PyMuPDF, LangChain community loaders  |
| Embeddings     | Sentence-Transformers (`all-MiniLM-L6-v2`)   |
| Vector store   | ChromaDB                                     |
| LLM            | Groq (default `llama-3.1-8b-instant`, set `GROQ_MODEL` to change) |
| Packaging      | uv                                           |

## Roadmap

- [ ] Web UI (Streamlit / Gradio)
- [ ] FAISS backend as an alternative vector store
- [ ] Hybrid search (BM25 + dense) and re-ranking
- [ ] Evaluation with RAGAS

## License

Released under the [MIT License](LICENSE).

## Author

**Danish Ali** — [@DanishAli-092](https://github.com/DanishAli-092)
