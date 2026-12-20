# Advanced RAG and AI Agent System

A local question-answering system over PDF documents. It combines several retrieval
techniques (hybrid search, metadata filtering, rank fusion, and cross-encoder reranking)
and answers with a local LLM served by [Ollama](https://ollama.com). No paid API is needed.

The sample PDFs are about **Doraemon**, **Shin-chan** and **Pokémon**.

## How it works

```
                ┌──────────────┐
  Question ───► │ Query rewrite│  (Llama 3.2)
                └──────┬───────┘
          ┌────────────┴────────────┐
          ▼                         ▼
   BM25 keyword search      Vector search (ChromaDB)
          │   (both filtered to the chosen PDF)
          └────────────┬────────────┘
                       ▼
          Reciprocal Rank Fusion (RRF)
                       ▼
        Cross-encoder reranking (MiniLM)
                       ▼
       Grounded answer from context (Llama 3.2)
```

| Technique | What it does |
|---|---|
| **Chunking with overlap** | Splits PDF text into 100-word chunks with a 20-word overlap so no sentence is lost at a boundary. |
| **Persistent vector store** | Embeddings are saved in ChromaDB (`chroma_db/`), so PDFs are only processed once. |
| **Metadata filtering** | Every chunk is tagged with its source PDF; searches only look at the PDF you pick. |
| **Query rewriting** | The LLM rewrites your question into a clearer search query. |
| **Hybrid search** | BM25 catches exact keywords; embeddings catch meaning. |
| **Reciprocal Rank Fusion** | Merges both result lists: `score = Σ 1 / (60 + rank)`. |
| **Cross-encoder reranking** | Rescores each (query, chunk) pair for a more accurate final order. |
| **Grounded generation** | The LLM is told to answer only from the retrieved context. |

## Project structure

```
├── data/
│   ├── doraemon.pdf
│   ├── shinchan.pdf
│   └── pokemon.pdf
├── config.py             # All settings: file names, models, chunk size, top-k
├── ingest_documents.py   # Step 1: read PDFs → chunk → embed → save to ChromaDB
├── rag_chat.py           # Step 2: interactive question answering
├── requirements.txt
└── README.md
```

## Setup

1. **Install Python packages** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Install Ollama** and pull the model:
   ```bash
   ollama pull llama3.2
   ```

## Usage

```bash
# 1. Build the vector database (run again only if the PDFs change)
python ingest_documents.py

# 2. Start asking questions
python rag_chat.py
```

Example session:

```
  1. doraemon.pdf
  2. shinchan.pdf
  3. pokemon.pdf
Which PDF do you want to use (1-3): 1

Question: Who created Doraemon?
...
Answer:
<answer generated from the Doraemon PDF>
```

## Configuration

Edit `config.py` to change chunk size, the number of retrieved chunks (`TOP_K`, `FINAL_TOP_K`),
the embedding/reranking models, or the Ollama model. To use your own documents, put the PDFs
in the `data/` folder, list them in `PDF_FILES`, and run `python ingest_documents.py` again.

## Tech stack

Python · pypdf · Sentence-Transformers · ChromaDB · rank-bm25 · Ollama (Llama 3.2)
