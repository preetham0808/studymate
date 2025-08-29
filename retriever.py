from typing import List, Dict
from .embeddings_index import EmbeddingIndex

class Retriever:
    def __init__(self, docs: List[Dict]):
        self.docs = docs
        self.index = EmbeddingIndex()
        texts = [d["text"] for d in docs]
        self.index.build(texts, docs)

    def retrieve(self, query: str, k: int = 3) -> List[Dict]:
        return self.index.search(query, k)
