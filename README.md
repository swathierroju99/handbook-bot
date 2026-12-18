# Riverbend handbook bot

A chatbot that answers questions about the fictional Riverbend Student Help Handbook (`data/riverbend-handbook.md`)
With retrieval-augmented generation: it finds the closest parts of the handbook, answers only from them, names the
section it used, and says it does not know when the handbook has no answer.

## How to run it

```
pip install -r requirements.txt
python -m unittest discover -s tests -v      # the tests (no key needed)
copy .env.example .env                        # Windows; on macOS or Linux: cp .env.example .env
python -m aikit                               # choose a model in .env first; this checks the set-up
python build_index.py                         # split, embed and store the handbook in index/
python ask.py "When does the library close on Saturdays?"
python run_questions.py                       # the 10 test questions -> results/answers.md
streamlit run app.py                          # the web page (optional)
```

I used Python 3.14.5 on Windows. The model that writes the answers is openai/gpt-oss-20b through Groq (LLM_PROVIDER=groq, LLM_MODEL=openai/gpt-oss-20b in .env). The embedder is TF-IDF, so no embedding key is needed.

## How it works

The handbook is split with CHUNKING=blocks, CHUNK_WORDS=80 and CHUNK_OVERLAP=1, so each chunk keeps its section heading.
The embedder is TF-IDF (EMBED_PROVIDER=tfidf) and the vectors are stored with numpy in index/.
For a question, the TOP_K=4 closest chunks go into the prompt.
If the best score is below MIN_SCORE=0.02, the bot says it does not know instead of guessing. I kept 0.02 because the uncovered question was refused and all 9 covered questions were found.
The prompt tells the model to answer only from the chunks, name the section, and say it does not know when the answer is not there.
## The 10 test questions
| # | Question | Covered? | Bot answer (shortened) | Expected | Correct | Grounded |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 | What time does the library close on Saturday? | yes, section 6 | 6:00 pm (Section 6) | 6:00 pm | 2 | 2 |
| Q2 | What car does the principal drive? | no | I don't know, ask the Help Desk | Refusal | 2 | 2 |
| Q3 | What CGPA do I need for the merit scholarship? | yes, section 5 | 8.5 or higher (Section 5) | 8.5 or higher | 2 | 2 |
| Q4 | How many books can I borrow, and for how long? | yes, section 6 | 4 books for 14 days (Section 6) | 4 books, 14 days | 2 | 2 |
| Q5 | What time does the hostel gate close? | yes, section 7 | 10:00 pm (Section 7) | 10:00 pm | 2 | 2 |
| Q6 | What is the pass mark? | yes, section 8 | 40% (Section 8) | 40% | 2 | 2 |
| Q7 | What shoes must I wear in the lab? | yes, section 9 | Closed shoes (Section 9) | Closed shoes | 2 | 2 |
| Q8 | What is the student Wi-Fi name and daily limit? | yes, section 10 | RIT-Student, 10 GB per day (Section 10) | RIT-Student, 10 GB per day | 2 | 2 |
| Q9 | How many clubs are there? | yes, section 11 | 18 clubs (Section 11) | 18 clubs | 2 | 2 |
| Q10 | How long is the internship? | yes, section 12 | 4 to 8 weeks (Section 12) | 4 to 8 weeks | 2 | 2 |

Totals: covered questions answered correctly 9 of 9, uncovered questions refused 1 of 1, total score 40 out of 40.
## What went wrong, and what I changed

First, the Gemini embedding key failed with a 429 quota error, so no index could be built. This was not a retrieval or answer problem, the embedding step itself failed. I changed EMBED_PROVIDER to tfidf, rebuilt the index, and then all 9 covered questions were found.
Next, the Groq model llama-3.3-70b-versatile was decommissioned and returned an error, so the bot could not write answers. I changed LLM_MODEL to openai/gpt-oss-20b. On the next run all 10 questions were answered, 9 covered correctly and the uncovered question was refused.
I also rebuilt the index after changing settings, because an old index does not match new chunking or embedding settings.

## Experiments

I compared two embedders: Gemini failed with a 429 quota error and built no index, while TF-IDF built the index and found all 9 covered questions.
I also compared two answer models: llama-3.3-70b-versatile was decommissioned and gave an error, while openai/gpt-oss-20b answered all 10 questions correctly, including refusing the uncovered question.
I did not compare chunking settings. I kept CHUNKING=blocks, CHUNK_WORDS=80, CHUNK_OVERLAP=1, TOP_K=4 and MIN_SCORE=0.02.
## The web page

I did not deploy a web page. The bot runs locally with python -m rag ask and python -m rag chat.
## Limits

TF-IDF matches words, not meaning, so a question using very different words from the handbook may not find the right section. The 10 test questions are only a small set, with just 1 uncovered question, so they cannot show how the bot handles tricky, multi-part or badly worded questions.
For a real handbook of 300 pages that changes every term, I would use a proper embedding model, rebuild the index every term, test with many more questions, and keep old and new versions separate so answers do not mix.

## Safety
- No API key is written in the code or in this README. The key is only in my local .env file, which I do not share.
- The handbook is fictional and has no personal information about real people.
- I did not upload any real student records or private documents.
- The bot only answers from the handbook and refuses questions the handbook does not cover.

## Files

- `rag/`: chunking, embeddings, vector store, index and the bot
- `build_index.py`, `ask.py`, `run_questions.py`, `app.py`: the commands
- `questions.csv`: the 10 test questions with expected answers
- `results/answers.md` and `results/answers.csv`: the bot's answers and the checks
- `docs/chatbot-record.xlsx`: the workbook with the scores
