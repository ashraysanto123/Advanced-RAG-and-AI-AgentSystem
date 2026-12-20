"""
rag_chat.py - Ask questions about a chosen PDF using an advanced RAG pipeline.

Pipeline for every question:
    1. Query rewriting      - the LLM turns the question into a clear search query.
    2. Hybrid retrieval     - BM25 (keyword) + ChromaDB (semantic) search,
                              both filtered to the selected PDF (metadata filtering).
    3. Rank fusion          - Reciprocal Rank Fusion (RRF) merges the two result lists.
    4. Reranking            - a cross-encoder rescores every (query, chunk) pair.
    5. Grounded answering   - the LLM answers using only the retrieved context.

Run ingest_documents.py first, then:
    python rag_chat.py
"""

import chromadb
from ollama import chat
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    FINAL_TOP_K,
    LLM_MODEL,
    PDF_FILES,
    RERANK_MODEL,
    RRF_K,
    TOP_K,
)

REWRITE_PROMPT = """Rewrite the following user question into a clear and specific
search query for retrieving relevant information.

Do not answer the question.
Only return the rewritten query.

User question:
{question}

Rewritten query:"""

ANSWER_PROMPT = """You are a question answering system.

Answer the question based only on the context below.
If the context contains a direct or partial answer, use that information to answer.
Do not add information that is not present in the context.
If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{question}"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ask_llm(prompt: str) -> str:
    """Send a single prompt to the local Ollama model and return its reply."""
    response = chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"].strip()


def choose_pdf() -> str:
    """Let the user pick one of the PDFs by number."""
    for i, name in enumerate(PDF_FILES, start=1):
        print(f"  {i}. {name}")
    while True:
        choice = input(f"Which PDF do you want to use (1-{len(PDF_FILES)}): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(PDF_FILES):
            return PDF_FILES[int(choice) - 1]
        print("Please enter a valid number.")


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

class HybridRetriever:
    """BM25 + vector search over one PDF, fused with RRF and reranked."""

    def __init__(self, collection, source: str, embedder, reranker):
        self.collection = collection
        self.source = source
        self.embedder = embedder
        self.reranker = reranker

        # Build the BM25 index from the chunks already stored in ChromaDB,
        # restricted to the selected PDF.
        stored = collection.get(where={"source": source}, include=["documents"])
        self.chunks: list[str] = stored["documents"]
        if not self.chunks:
            raise RuntimeError(f"No chunks found for '{source}'. Run ingest_documents.py first.")
        self.bm25 = BM25Okapi([c.lower().split() for c in self.chunks])

    def keyword_search(self, query: str) -> list[str]:
        scores = self.bm25.get_scores(query.lower().split())
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in best[:TOP_K]]

    def vector_search(self, query: str) -> list[str]:
        result = self.collection.query(
            query_embeddings=[self.embedder.encode(query).tolist()],
            n_results=TOP_K,
            where={"source": self.source},
        )
        return result["documents"][0]

    @staticmethod
    def reciprocal_rank_fusion(*ranked_lists: list[str]) -> list[str]:
        """Merge ranked lists: score(chunk) = sum of 1 / (RRF_K + rank)."""
        scores: dict[str, float] = {}
        for ranked in ranked_lists:
            for rank, chunk in enumerate(ranked, start=1):
                scores[chunk] = scores.get(chunk, 0.0) + 1 / (RRF_K + rank)
        return sorted(scores, key=scores.get, reverse=True)

    def rerank(self, query: str, chunks: list[str]) -> list[tuple[str, float]]:
        if not chunks:
            return []
        scores = self.reranker.predict([[query, c] for c in chunks])
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return ranked[:FINAL_TOP_K]

    def retrieve(self, query: str) -> list[tuple[str, float]]:
        fused = self.reciprocal_rank_fusion(
            self.keyword_search(query),
            self.vector_search(query),
        )
        return self.rerank(query, fused)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def answer_question(question: str, retriever: HybridRetriever, verbose: bool = True) -> str:
    search_query = ask_llm(REWRITE_PROMPT.format(question=question))
    if verbose:
        print(f"\n[rewritten query] {search_query}")

    results = retriever.retrieve(search_query)
    if not results:
        return "I don't have enough information to answer this question."

    if verbose:
        for i, (chunk, score) in enumerate(results, start=1):
            print(f"\n--- rank {i} (score {score:.3f}) ---\n{chunk}")

    context = "\n\n---\n\n".join(chunk for chunk, _ in results)
    return ask_llm(ANSWER_PROMPT.format(context=context, question=question))


def main() -> None:
    print("Loading models...")
    embedder = SentenceTransformer(EMBED_MODEL)
    reranker = CrossEncoder(RERANK_MODEL)
    collection = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION_NAME)

    source = choose_pdf()
    retriever = HybridRetriever(collection, source, embedder, reranker)
    print(f"\nReady! Ask questions about {source} (press Enter or type 'exit' to quit).")

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"", "exit", "quit"}:
            break
        print(f"\nAnswer:\n{answer_question(question, retriever)}")


if __name__ == "__main__":
    main()
