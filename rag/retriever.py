"""Lazy Chroma access and relevance-filtered vector retrieval."""

from pathlib import Path

import chromadb
import ollama


BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "circuit_doctor_knowledge"
EMBEDDING_MODEL = "nomic-embed-text"
TOP_K = 5
MAX_COSINE_DISTANCE = 0.72


def get_collection():
    """Open the collection if indexed; otherwise return an empty new collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def generate_query_embedding(query):
    response = ollama.embed(model=EMBEDDING_MODEL, input=query)
    return response["embeddings"][0]


def retrieve_documents(query, top_k=TOP_K, max_distance=MAX_COSINE_DISTANCE):
    if not query or not query.strip() or top_k <= 0:
        return []
    collection = get_collection()
    count = collection.count()
    if not count:
        return []
    results = collection.query(
        query_embeddings=[generate_query_embedding(query.strip())],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    retrieved = []
    for document, metadata, distance in zip(
        results["documents"][0] or [],
        results["metadatas"][0] or [],
        results["distances"][0] or [],
    ):
        if max_distance is not None and distance > max_distance:
            continue
        retrieved.append({
            "content": document,
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", "Unknown"),
            "category": metadata.get("category", "Unknown"),
            "distance": float(distance),
        })
    return retrieved


def search_knowledge_base(query, top_k=TOP_K):
    results = retrieve_documents(query, top_k=top_k)
    for index, result in enumerate(results, start=1):
        print(f"\n{index}. {result['source']} (p. {result['page']}, distance {result['distance']:.3f})")
        print(result["content"])
    if not results:
        print("No relevant documents found (or the index is empty).")
    return results


if __name__ == "__main__":
    collection = get_collection()
    print(f"Database contains {collection.count()} chunks.")
    search_knowledge_base("Explain the operation and voltage limitations of an LM358.")
