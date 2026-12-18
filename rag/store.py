"""store.py: keep the chunk vectors and find the ones closest to a question.

VECTOR_STORE in .env chooses how:

    numpy  (default) all vectors in one array; a search multiplies the question vector by every chunk vector.
           Instant for a handbook of a few dozen chunks, and fine up to tens of thousands.
    faiss  the same search through FAISS's exact inner-product index (pip install faiss-cpu). Worth it for big
           collections; here it shows how a real vector library is plugged in.

The index folder holds chunks.json, vectors.npy and info.json (which embedder, which settings, and a fingerprint of
the handbook, so ask.py can tell you when the index is out of date).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorStore:
    kind = 'numpy'

    def __init__(self, vectors: np.ndarray, chunks: list[dict]):
        if len(vectors) != len(chunks):
            raise ValueError(f'{len(vectors)} vectors for {len(chunks)} chunks')
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.chunks = chunks

    def search(self, query: np.ndarray, k: int = 4) -> list[tuple[float, dict]]:
        """The k chunks most similar to the query vector, best first, with their cosine scores."""
        scores = self.vectors @ np.asarray(query, dtype=np.float32).reshape(-1)
        order = np.argsort(-scores, kind='stable')[:k]
        return [(round(float(scores[i]), 4), self.chunks[i]) for i in order]

    def save(self, folder: Path, info: dict) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'vectors.npy', self.vectors)
        (folder / 'chunks.json').write_text(json.dumps(self.chunks, indent=1, ensure_ascii=False) + '\n',
                                            encoding='utf-8', newline='\n')
        (folder / 'info.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n',
                                          encoding='utf-8', newline='\n')


class FaissStore(VectorStore):
    kind = 'faiss'

    def __init__(self, vectors: np.ndarray, chunks: list[dict]):
        super().__init__(vectors, chunks)
        try:
            import faiss
        except ImportError:
            raise SystemExit('VECTOR_STORE=faiss needs: pip install faiss-cpu') from None
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def search(self, query: np.ndarray, k: int = 4) -> list[tuple[float, dict]]:
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [(round(float(s), 4), self.chunks[i]) for s, i in zip(scores[0], ids[0]) if i >= 0]


def make_store(vectors: np.ndarray, chunks: list[dict], kind: str = 'numpy') -> VectorStore:
    kind = (kind or 'numpy').strip().lower()
    if kind == 'numpy':
        return VectorStore(vectors, chunks)
    if kind == 'faiss':
        return FaissStore(vectors, chunks)
    raise SystemExit(f'VECTOR_STORE must be numpy or faiss, not "{kind}"')


def load_index(folder: Path) -> tuple[np.ndarray, list[dict], dict]:
    folder = Path(folder)
    if not (folder / 'info.json').exists():
        raise SystemExit(f'No index in {folder}/. Run: python build_index.py')
    vectors = np.load(folder / 'vectors.npy')
    chunks = json.loads((folder / 'chunks.json').read_text(encoding='utf-8'))
    info = json.loads((folder / 'info.json').read_text(encoding='utf-8'))
    return vectors, chunks, info
