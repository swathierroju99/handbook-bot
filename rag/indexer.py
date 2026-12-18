"""indexer.py: build the index (chunks, vectors, info) from the handbook, and tell whether a saved index is stale."""
from __future__ import annotations

import hashlib
import time
from datetime import datetime

from .chunking import make_chunks
from .embeddings import make_embedder
from .settings import Settings
from .store import VectorStore


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.replace('\r\n', '\n').encode('utf-8')).hexdigest()[:16]


def build_index(settings: Settings, log=print) -> dict:
    text = settings.handbook.read_text(encoding='utf-8')
    chunks = make_chunks(text, settings.chunking, settings.chunk_words, settings.chunk_overlap)
    start = time.perf_counter()
    embedder = make_embedder(settings.embed_provider, settings.embed_model or None)
    if settings.embed_provider == 'tfidf':
        embedder.fit([c['text'] for c in chunks])
    vectors = embedder.embed([c['text'] for c in chunks], kind='document')
    info = {
        'built_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'handbook': settings.handbook.name,
        'handbook_fingerprint': fingerprint(text),
        'settings': settings.index_settings(),
        'embedder': embedder.name,
        'dimensions': int(vectors.shape[1]),
        'chunks': len(chunks),
        'average_words': round(sum(c['words'] for c in chunks) / max(1, len(chunks)), 1),
        'seconds': round(time.perf_counter() - start, 2),
    }
    if settings.embed_provider == 'tfidf':
        info['tfidf'] = embedder.state()
    VectorStore(vectors, chunks).save(settings.index_dir, info)
    log(f'Index built: {len(chunks)} chunks (about {info["average_words"]} words each), {embedder.name}, '
        f'{info["dimensions"]} numbers per vector, {info["seconds"]} s. Saved in {settings.index_dir.name}/')
    return info


def stale_reason(info: dict, settings: Settings) -> str | None:
    """Why the saved index no longer matches the handbook or the settings, or None if it still matches."""
    text = settings.handbook.read_text(encoding='utf-8')
    if info.get('handbook_fingerprint') != fingerprint(text):
        return 'the handbook has changed since the index was built'
    saved, now = info.get('settings', {}), settings.index_settings()
    changed = [k for k in now if saved.get(k) != now[k]]
    if changed:
        return 'these settings changed since the index was built: ' + ', '.join(
            f'{k.upper()} {saved.get(k)!r} -> {now[k]!r}' for k in changed)
    return None
