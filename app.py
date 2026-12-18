"""app.py: a chat page for the handbook bot.

    pip install -r requirements.txt
    streamlit run app.py

On your computer the settings come from .env. On Streamlit Community Cloud, put them in the app's Secrets instead
(guides/streamlit-app.md). The index is built on first start if it is missing or out of date.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Streamlit Community Cloud keeps keys in the app's Secrets. Copy the simple ones into the environment, where aikit
# looks for them (Streamlit usually does this itself for top-level secrets; this makes sure). On your own computer
# there is usually no secrets file, and .env is used instead. load_if_toml_exists() checks quietly, without the
# "No secrets found" message that reading st.secrets shows when there is no file.
try:
    if st.secrets.load_if_toml_exists():
        for _name, _value in st.secrets.items():
            if _name.isupper() and isinstance(_value, (str, int, float)):
                os.environ.setdefault(_name, str(_value))
except Exception:  # an older or newer Streamlit without this method, or an unreadable secrets file
    pass

from aikit import LLMError  # noqa: E402
from rag import Bot  # noqa: E402

st.set_page_config(page_title='Riverbend handbook helper')
st.title('Riverbend handbook helper')
st.caption('Answers come from an AI model reading the fictional Riverbend Student Help Handbook. AI can be wrong: '
           'check the section it names. Do not type personal information.')


@st.cache_resource(show_spinner='Loading the handbook index...')
def get_bot() -> Bot:
    return Bot.load(rebuild=True, log=lambda *_: None)


try:
    bot = get_bot()
except (SystemExit, LLMError) as err:
    st.error(f'The bot could not start: {err}')
    st.stop()

if 'history' not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader('How it works')
    st.write(f'Model: {bot.model.name}')
    st.write(f'Embeddings: {bot.info["embedder"]}, {bot.info["chunks"]} chunks')
    st.write(f'Uses the {bot.settings.top_k} closest chunks. Says "I don\'t know" below a score of '
             f'{bot.settings.min_score:.2f}.')
    if bot.model.provider == 'offline':
        st.warning('Practice stand-in: not an AI. Set LLM_PROVIDER for real answers.')
    if st.button('Clear the chat'):
        st.session_state.history = []
        st.rerun()


def show(entry: dict) -> None:
    with st.chat_message('user'):
        st.markdown(entry['question'])
    with st.chat_message('assistant'):
        st.markdown(entry['answer'])
        if entry.get('sources'):
            with st.expander('Sections it read'):
                for s in entry['sources']:
                    st.write(f'Section {s["section_no"]}: {s["section_title"]} (chunk {s["chunk_id"]}, score {s["score"]:.2f})')
        for warning in entry.get('warnings', []):
            st.caption(f'Check: {warning}')


for item in st.session_state.history:
    show(item)

question = st.chat_input('Ask about fees, the library, the hostel...', max_chars=bot.settings.max_question_chars)
if question:
    try:
        with st.spinner('Reading the handbook...'):
            result = bot.ask(question)
    except LLMError as err:
        result = {'question': question, 'sources': [], 'warnings': [],
                  'answer': f'Sorry, the model could not answer just now ({err.kind}). Please try again in a minute.'}
    st.session_state.history.append(result)
    show(result)
