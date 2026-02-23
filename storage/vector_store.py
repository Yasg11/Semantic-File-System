import os
import json
import faiss
import numpy as np


class VectorStore:
    def __init__(self, dimension: int, index_path: str = "data/index.faiss", metadata_path: str = "data/metadata.json"):
        self.dimension = dimension
        self.index_path = index_path
        self.metadata_path = metadata_path

        os.makedirs("data", exist_ok=True)

        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            self.metadata = self._load_metadata()
        else:
            # Inner Product index (since we normalized embeddings)
            self.index = faiss.IndexFlatIP(dimension)
            self.metadata = []

    def add(self, embeddings: np.ndarray, metadata_list: list):
        """
        Add embeddings + metadata.
        metadata_list must match embeddings row count.
        """
        if len(embeddings) != len(metadata_list):
            raise ValueError("Embeddings and metadata size mismatch.")

        self.index.add(embeddings)

        self.metadata.extend(metadata_list)

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        """
        Returns top_k results.
        """
        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.metadata):
                result = self.metadata[idx].copy()
                result["score"] = float(score)
                results.append(result)

        return results

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=4)

    def _load_metadata(self):
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []