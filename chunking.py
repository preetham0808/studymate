from typing import List, Dict

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[Dict]:
    """Split text into word-based chunks with overlap for better context continuity.

    Returns a list of {"id": int, "text": str, "start": int, "end": int} entries.
    """
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0
    n = len(words)
    while start < n:
        end = min(start + chunk_size, n)
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words).strip()
        if chunk:
            chunks.append({"id": chunk_id, "text": chunk, "start": start, "end": end})
            chunk_id += 1
        if end >= n:
            break
        # move start forward but keep overlap
        start = max(end - overlap, end) if overlap >= chunk_size else end - overlap
        if start <= end:  # ensure progress
            start = end - overlap if (end - overlap) > start else start + 1
    return chunks
