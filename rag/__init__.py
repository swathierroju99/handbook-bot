"""rag: a small retrieval-augmented question-answering bot over one Markdown document.

    from rag import Bot
    bot = Bot.load()                       # reads .env and the index built by build_index.py
    result = bot.ask('When does the library close on Saturdays?')
    print(result['answer'], result['sources'])

chunking.py   split the document into chunks
embeddings.py turn text into vectors (TF-IDF, Gemini, Ollama, LM Studio or sentence-transformers)
store.py      keep the vectors and find the closest ones (numpy or FAISS)
indexer.py    build the index and notice when it is out of date
answer.py     the bot: retrieve, prompt, answer, check the citations, say "I don't know"
settings.py   every setting, read from .env
"""
from .answer import DONT_KNOW, Bot, is_refusal
from .chunking import make_chunks
from .indexer import build_index
from .settings import load_settings

__all__ = ['Bot', 'DONT_KNOW', 'is_refusal', 'make_chunks', 'build_index', 'load_settings']
