"""
ingest_documents.py - Build the vector store from the PDF files.

Steps:
    1. Extract text from every PDF.
    2. Split the text into overlapping word chunks.
    3. Embed each chunk with a SentenceTransformer model.
    4. Store chunks, embeddings and metadata (source file) in a persistent ChromaDB.

Run this once (or whenever the PDFs change) before running rag_chat.py:
    python ingest_documents.py
"""

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    EMBED_MODEL,
    PDF_FILES,
)


def extract_text(pdf_path) -> str:
    """Return all extractable text from a PDF, one page per line block."""
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(p for p in pages if p.strip())


def chunk_words(words: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Split a list of words into overlapping chunks of `chunk_size` words."""
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("Overlap must be smaller than chunk size.")

    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), step)
        if words[i:i + chunk_size]
    ]


def main() -> None:
    embedder = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Rebuild from scratch so re-running never creates duplicate chunks.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection did not exist yet
    collection = client.create_collection(COLLECTION_NAME)

    for pdf_name in PDF_FILES:
        text = extract_text(DATA_DIR / pdf_name)
        chunks = chunk_words(text.split(), CHUNK_SIZE, CHUNK_OVERLAP)

        if not chunks:
            print(f"[skip] {pdf_name}: no text found")
            continue

        embeddings = embedder.encode(chunks, show_progress_bar=False)

        collection.add(
            ids=[f"{pdf_name}-{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings.tolist(),
            metadatas=[{"source": pdf_name, "chunk": i} for i in range(len(chunks))],
        )
        print(f"[ok]   {pdf_name}: {len(chunks)} chunks stored")

    print(f"\nDone. {collection.count()} chunks saved to '{CHROMA_DIR}'.")


if __name__ == "__main__":
    main()
