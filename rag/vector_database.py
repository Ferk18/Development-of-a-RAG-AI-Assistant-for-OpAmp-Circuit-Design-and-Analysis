"""Build or rebuild the persistent Chroma index from local PDF sources."""

from pathlib import Path

import chromadb
import ollama

from rag.document_processor import process_documents


BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "circuit_doctor_knowledge"
EMBEDDING_MODEL = "nomic-embed-text"
BATCH_SIZE = 50


def build_vector_database():
    chunks, metadata, ids = process_documents()
    if not chunks:
        raise RuntimeError("No text chunks found. Check the PDFs in knowledge_base/raw_docs.")

    print(f"Generating embeddings for {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    embeddings = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        result = ollama.embed(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend(result["embeddings"])
        print(f"Embedded {min(start + len(batch), len(chunks))}/{len(chunks)}")

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    # Only replace the prior index after extraction and embedding succeeded.
    collection.delete(where={"source": {"$ne": ""}})
    for start in range(0, len(chunks), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(chunks))
        collection.add(
            ids=ids[start:end],
            documents=chunks[start:end],
            metadatas=metadata[start:end],
            embeddings=embeddings[start:end],
        )
    print(f"Indexed {collection.count()} chunks in {COLLECTION_NAME}.")


if __name__ == "__main__":
    build_vector_database()
