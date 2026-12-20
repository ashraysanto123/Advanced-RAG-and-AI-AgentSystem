"""Shared settings for the RAG pipeline (used by ingest_documents.py and rag_chat.py)."""

from pathlib import Path

# --- Documents ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"          # PDFs live here
PDF_FILES = ["doraemon.pdf", "shinchan.pdf", "pokemon.pdf"]

# --- Chunking ----------------------------------------------------------------
CHUNK_SIZE = 100      # words per chunk
CHUNK_OVERLAP = 20    # words shared between consecutive chunks

# --- Models ------------------------------------------------------------------
EMBED_MODEL = "all-MiniLM-L6-v2"                       # bi-encoder for embeddings
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"   # cross-encoder for reranking
LLM_MODEL = "llama3.2"                                 # served locally by Ollama

# --- Vector store ------------------------------------------------------------
CHROMA_DIR = str(PROJECT_DIR / "chroma_db")
COLLECTION_NAME = "my_documents"

# --- Retrieval ---------------------------------------------------------------
TOP_K = 3          # results taken from each retriever (BM25 and vector)
RRF_K = 60         # constant in Reciprocal Rank Fusion: 1 / (RRF_K + rank)
FINAL_TOP_K = 5    # chunks kept after cross-encoder reranking
