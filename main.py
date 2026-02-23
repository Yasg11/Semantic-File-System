from utils.file_parser import extract_text
from utils.chunker import chunk_text
from inference.embedder import Embedder
from storage.vector_store import VectorStore
import numpy as np

if __name__ == "__main__":

    # Step 1: Extract text
    text = extract_text("test/report.pdf")

    # Step 2: Chunk
    chunks = chunk_text(text)

    print(f"Total chunks: {len(chunks)}")

    # Step 3: Embed
    embedder = Embedder()
    embeddings = embedder.embed_texts(chunks)

    # Step 4: Prepare metadata
    metadata = []
    for i, chunk in enumerate(chunks):
        metadata.append({
            "file_path": "test/report.pdf",
            "chunk_index": i,
            "chunk_text": chunk
        })

    # Step 5: Create vector store
    vector_store = VectorStore(dimension=embeddings.shape[1])

    # Step 6: Add embeddings
    vector_store.add(embeddings, metadata)

    # Step 7: Save index
    vector_store.save()

    print("\nIndex saved successfully!")

    # Step 8: Test search
    query = "project timeline discussion"
    query_embedding = embedder.embed_texts([query])

    results = vector_store.search(query_embedding, top_k=3)

    print("\nSearch Results:\n")

    for r in results:
        print(f"Score: {r['score']}")
        print(f"File: {r['file_path']}")
        print(f"Snippet: {r['chunk_text'][:200]}")
        print("------")