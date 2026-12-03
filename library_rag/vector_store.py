import numpy as np

from abbreviations import Abbreviations
from document_loader import Passage

try:
    import faiss
except (ImportError, OSError):
    faiss = None


class VectorStore:
    def __init__(self, passages: list[Passage], embedder):
        self.passages = tuple(passages)
        self.embedder = embedder
        self.abbreviations = Abbreviations(self.passages)
        vectors = self.encode([self.abbreviations.expand(passage.text) for passage in passages])
        self.index = None
        self.vectors = None
        if faiss is None:
            self.vectors = vectors
        else:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    @property
    def backend(self) -> str:
        return "FAISS" if self.index is not None else "NumPy"

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.ascontiguousarray(self.embedder.encode(texts), dtype=np.float32)

    def retrieve(self, query: str, limit: int = 5) -> list[tuple[Passage, float]]:
        query_vector = self.encode([self.abbreviations.expand(query)])
        limit = min(limit, len(self.passages))
        if self.index is None:
            scores = self.vectors @ query_vector[0]
            indices = np.argsort(-scores, kind="stable")[:limit]
            return [(self.passages[index], float(scores[index])) for index in indices]
        scores, ids = self.index.search(query_vector, limit)
        return [(self.passages[index], float(score)) for index, score in zip(ids[0], scores[0])]
