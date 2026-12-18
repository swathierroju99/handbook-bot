"""build_index.py: split the handbook into chunks, turn them into vectors, and save the index in index/.

    python build_index.py                        uses the settings in .env
    python build_index.py --show                 also prints every chunk, so you can see how the handbook was split
    python build_index.py --chunking section     try a setting without editing .env (then put it in .env to keep it)

Run it again whenever you change the handbook, CHUNKING, CHUNK_WORDS, CHUNK_OVERLAP, EMBED_PROVIDER or EMBED_MODEL.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aikit import LLMError  # noqa: E402
from rag.indexer import build_index  # noqa: E402
from rag.settings import load_settings  # noqa: E402
from rag.store import load_index  # noqa: E402

OVERRIDES = (('chunking', 'CHUNKING'), ('words', 'CHUNK_WORDS'), ('overlap', 'CHUNK_OVERLAP'), ('embed', 'EMBED_PROVIDER'))


def main(argv=None) -> int:
    if (sys.stdout.encoding or '').lower().replace('-', '') != 'utf8':
        sys.stdout.reconfigure(errors='replace')
    p = argparse.ArgumentParser(description='Build the handbook index.')
    p.add_argument('--chunking', choices=['blocks', 'section', 'fixed'])
    p.add_argument('--words', type=int, help='about how many words per chunk')
    p.add_argument('--overlap', type=int, help='blocks repeated between neighbouring chunks')
    p.add_argument('--embed', help='tfidf, gemini, ollama, lmstudio, openai or sentence-transformers')
    p.add_argument('--show', action='store_true', help='print every chunk')
    args = p.parse_args(argv)
    for attr, name in OVERRIDES:
        value = getattr(args, attr)
        if value is not None:
            os.environ[name] = str(value)
    settings = load_settings(HERE)
    try:
        build_index(settings)
    except LLMError as err:
        print(f'Model problem ({err.kind}): {err}')
        return 1
    used = [name for attr, name in OVERRIDES if getattr(args, attr) is not None]
    if used:
        print(f'Note: {", ".join(used)} came from the command line. Put them in .env too, or ask.py and the app will '
              'say the index is out of date.')
    if args.show:
        _, chunks, _ = load_index(settings.index_dir)
        for chunk in chunks:
            print(f'\n--- {chunk["id"]} ({chunk["words"]} words)\n{chunk["text"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
