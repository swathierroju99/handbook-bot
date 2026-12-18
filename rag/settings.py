"""settings.py: every setting the bot uses, read from .env (or the environment) with sensible defaults.

    CHUNKING=blocks        blocks, section or fixed (see chunking.py)
    CHUNK_WORDS=80         about how many words per chunk (blocks and fixed)
    CHUNK_OVERLAP=1        blocks repeated from the end of one chunk at the start of the next (blocks)
    EMBED_PROVIDER=tfidf   tfidf, gemini, ollama, lmstudio, openai or sentence-transformers
    EMBED_MODEL=           the embedding model, if the provider needs one
    VECTOR_STORE=numpy     numpy or faiss
    TOP_K=4                how many chunks go into the prompt
    MIN_SCORE=             below this best score the bot says "I don't know" without asking the model.
                           Empty: 0.02 for tfidf, and off (0) for the others until you measure a value (guide).
    MAX_QUESTION_CHARS=300 longer questions are refused
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

from aikit import load_env

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MIN_SCORE = {'tfidf': 0.02}


def _int(name: str, default: int) -> int:
    value = os.environ.get(name, '').strip()
    try:
        return int(value) if value else default
    except ValueError:
        raise SystemExit(f'{name} must be a whole number, not "{value}"') from None


@dataclass
class Settings:
    handbook: Path
    index_dir: Path
    chunking: str = 'blocks'
    chunk_words: int = 80
    chunk_overlap: int = 1
    embed_provider: str = 'tfidf'
    embed_model: str = ''
    vector_store: str = 'numpy'
    top_k: int = 4
    min_score: float = 0.02
    max_question_chars: int = 300

    def index_settings(self) -> dict:
        """The settings that change the index: if any differ from the saved index, it must be rebuilt."""
        keep = ('chunking', 'chunk_words', 'chunk_overlap', 'embed_provider', 'embed_model')
        return {k: v for k, v in asdict(self).items() if k in keep}


def load_settings(root: Path | None = None) -> Settings:
    root = Path(root or ROOT)
    load_env(root / '.env')
    provider = os.environ.get('EMBED_PROVIDER', '').strip().lower() or 'tfidf'
    raw_min = os.environ.get('MIN_SCORE', '').strip()
    try:
        min_score = float(raw_min) if raw_min else DEFAULT_MIN_SCORE.get(provider, 0.0)
    except ValueError:
        raise SystemExit(f'MIN_SCORE must be a number such as 0.25, not "{raw_min}"') from None
    return Settings(
        handbook=root / os.environ.get('HANDBOOK', 'data/riverbend-handbook.md'),
        index_dir=root / os.environ.get('INDEX_DIR', 'index'),
        chunking=os.environ.get('CHUNKING', '').strip().lower() or 'blocks',
        chunk_words=_int('CHUNK_WORDS', 80),
        chunk_overlap=_int('CHUNK_OVERLAP', 1),
        embed_provider=provider,
        embed_model=os.environ.get('EMBED_MODEL', '').strip(),
        vector_store=os.environ.get('VECTOR_STORE', '').strip().lower() or 'numpy',
        top_k=_int('TOP_K', 4),
        min_score=min_score,
        max_question_chars=_int('MAX_QUESTION_CHARS', 300),
    )
