"""embeddings.py: turn text into vectors (lists of numbers) so that similar texts get similar vectors.

EMBED_PROVIDER in .env chooses one:

    tfidf                  (default) counts words, weighting rare words more. No model, no internet, no key. It
                           matches words, not meanings: "cost" will not find "fee" unless both words appear.
    gemini                 Google's gemini-embedding-001 (free tier). Needs GEMINI_API_KEY.
    ollama                 a local embedding model, for example embeddinggemma (run: ollama pull embeddinggemma).
    lmstudio / openai      an OpenAI-style /embeddings endpoint. Set EMBED_MODEL.
    sentence-transformers  a local model through the sentence-transformers library (pip install sentence-transformers;
                           the first run downloads the model, about 90 MB for all-MiniLM-L6-v2).

Every embedder returns vectors scaled to length 1, so a dot product is the cosine similarity (1 = same direction).
Change the embedder, then run build_index.py again: vectors from different embedders cannot be mixed.
"""
from __future__ import annotations

import math
import re

import numpy as np

STOP = set('a an the and or but if of to in on at by for with from is are was were be been am do does did can could '
           'will would should may might must i you he she it we they me my your our their this that these those what '
           'which who whom when where why how there here as so not no any all each per than then too very just about '
           'into out up down over under again also only own same such both few more most other some get got have has '
           'had please tell know want need section'.split())
TOKEN = re.compile(r"[a-z0-9\u20b9]+(?:[-'][a-z0-9]+)*")


def tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN.findall(text.lower().replace(',', '')):
        if t in STOP or len(t) < 2 and not t.isdigit():
            continue
        if len(t) > 4 and t.endswith('ies'):
            t = t[:-3] + 'y'
        elif len(t) > 3 and t.endswith('s') and not t.endswith('ss'):
            t = t[:-1]
        out.append(t)
    return out


def normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class TfidfEmbedder:
    """Word counts weighted by rarity (TF-IDF), with word pairs (bigrams) too. Fit once on the chunks."""
    name = 'tfidf'

    def __init__(self, vocab: dict | None = None, idf: list | None = None):
        self.vocab = vocab or {}
        self.idf = np.array(idf or [], dtype=np.float32)

    @staticmethod
    def _terms(text: str) -> list[str]:
        words = tokens(text)
        return words + [f'{a} {b}' for a, b in zip(words, words[1:])]

    def fit(self, texts: list[str]) -> 'TfidfEmbedder':
        docs = [set(self._terms(t)) for t in texts]
        df: dict[str, int] = {}
        for terms in docs:
            for term in terms:
                df[term] = df.get(term, 0) + 1
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in sorted(df)], dtype=np.float32)
        return self

    def embed(self, texts: list[str], kind: str = 'document') -> np.ndarray:
        matrix = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            for term in self._terms(text):
                col = self.vocab.get(term)
                if col is not None:
                    matrix[row, col] += 1.0
        matrix = np.log1p(matrix) * self.idf
        return normalise(matrix)

    def state(self) -> dict:
        return {'vocab': self.vocab, 'idf': [round(float(x), 6) for x in self.idf]}


class ModelEmbedder:
    """Embeddings from a provider through aikit (Gemini, Ollama, LM Studio or an OpenAI-style server)."""

    def __init__(self, provider: str, model: str | None = None):
        from aikit import Model
        from aikit.llm import DEFAULT_EMBED_MODEL
        self.model_name = model or DEFAULT_EMBED_MODEL.get(provider, '')
        self.client = Model(provider=provider, model=self.model_name or None)
        self.name = f'{provider}:{self.model_name or "default"}'

    def embed(self, texts: list[str], kind: str = 'document') -> np.ndarray:
        vectors = self.client.embed(texts, kind=kind, model=self.model_name or None)
        return normalise(np.array(vectors, dtype=np.float32))


class SentenceTransformerEmbedder:
    def __init__(self, model: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit('EMBED_PROVIDER=sentence-transformers needs: pip install sentence-transformers') from None
        self.model_name = model or 'all-MiniLM-L6-v2'
        self.model = SentenceTransformer(self.model_name)
        self.name = f'sentence-transformers:{self.model_name}'

    def embed(self, texts: list[str], kind: str = 'document') -> np.ndarray:
        return normalise(np.asarray(self.model.encode(list(texts)), dtype=np.float32))


def make_embedder(provider: str, model: str | None = None, state: dict | None = None):
    """state: the saved TF-IDF vocabulary, when loading an index."""
    provider = (provider or 'tfidf').strip().lower()
    if provider == 'tfidf':
        return TfidfEmbedder(**(state or {}))
    if provider == 'sentence-transformers':
        return SentenceTransformerEmbedder(model)
    if provider in ('gemini', 'ollama', 'lmstudio', 'openai'):
        return ModelEmbedder(provider, model)
    if provider == 'groq':
        raise SystemExit('Groq has no embedding models. Groq can still write the answers (LLM_PROVIDER=groq), but set '
                         'EMBED_PROVIDER to tfidf, gemini, ollama or lmstudio.')
    raise SystemExit(f'EMBED_PROVIDER "{provider}" is not one of: tfidf, gemini, ollama, lmstudio, openai, '
                     'sentence-transformers')
