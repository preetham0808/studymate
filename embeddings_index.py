from typing import List, Dict
import numpy as np
try:
    import faiss
    _FAISS_AVAILABLE = True
except Exception:
    faiss = None
    _FAISS_AVAILABLE = False
from sentence_transformers import SentenceTransformer

class EmbeddingIndex:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.embeddings = None
        self.meta = None
        self.dim = None

    def build(self, chunk_texts: List[str], metadata_list: List[Dict]) -> None:
        vectors = self.model.encode(chunk_texts, convert_to_numpy=True, normalize_embeddings=True)
        vectors = vectors.astype("float32")
        self.dim = vectors.shape[1]
        self.embeddings = vectors
        self.meta = metadata_list
        if _FAISS_AVAILABLE:
            # build an IndexFlatIP for cosine-sim via normalized vectors
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(vectors)
        else:
            # fallback: keep numpy arrays and do brute-force inner product
            self.index = None

    def search(self, query: str, k: int = 3) -> List[Dict]:
        qvec = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        results = []
        if self.index is not None:
            D, I = self.index.search(qvec, k)
            for rank, idx in enumerate(I[0]):
                if idx < 0:
                    continue
                item = dict(self.meta[idx])
                item.update({"score": float(D[0][rank])})
                results.append(item)
            return results
        else:
            # numpy brute force
            scores = (self.embeddings @ qvec[0]).astype(float)
            topk_idx = np.argsort(scores)[::-1][:k]
            for rank, idx in enumerate(topk_idx):
                item = dict(self.meta[int(idx)])
                item.update({"score": float(scores[int(idx)])})
                results.append(item)
            return results
