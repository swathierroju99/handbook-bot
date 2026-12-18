"""ask.py: ask the handbook bot from the terminal.

    python ask.py "When does the library close on Saturdays?"
    python ask.py "..." --show-chunks      also print the chunks it found, with their scores
    python ask.py "..." --show-prompt      also print the exact messages sent to the model
    python ask.py                          keeps asking until you press Enter on an empty line
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aikit import LLMError  # noqa: E402
from rag import Bot  # noqa: E402


def show(bot: Bot, question: str, chunks: bool, prompt: bool) -> None:
    result = bot.ask(question)
    print(f'\n{result["answer"]}\n')
    if result['reason'] == 'low_score':
        print(f'(Answered without the model: the best chunk scored {result["best_score"]:.2f}, below MIN_SCORE '
              f'{bot.settings.min_score:.2f}.)')
    found = ', '.join(f'{s["section_no"]} ({s["score"]:.2f})' for s in result['sources'])
    if found:
        print(f'Sections found (score): {found}')
    for warning in result['warnings']:
        print(f'Check: {warning}')
    print(f'{result["model"]}, {result["seconds"]:.1f} s')
    if bot.model.provider == 'offline':
        print('Practice stand-in, not an AI: set LLM_PROVIDER in .env for real answers.')
    hits = bot.retrieve(result['question']) if (chunks or prompt) and result['question'] else []
    if chunks:
        for score, chunk in hits:
            print(f'\n--- {chunk["id"]} score {score:.3f}\n{chunk["text"]}')
    if prompt and hits:
        for m in bot.messages(result['question'], hits):
            print(f'\n=== {m["role"]} ===\n{m["content"]}')


def main(argv=None) -> int:
    if (sys.stdout.encoding or '').lower().replace('-', '') != 'utf8':
        sys.stdout.reconfigure(errors='replace')
    p = argparse.ArgumentParser(description='Ask the handbook bot.')
    p.add_argument('question', nargs='*')
    p.add_argument('--show-chunks', action='store_true')
    p.add_argument('--show-prompt', action='store_true')
    args = p.parse_args(argv)
    try:
        bot = Bot.load()
        if args.question:
            show(bot, ' '.join(args.question), args.show_chunks, args.show_prompt)
            return 0
        print(f'Ask about the Riverbend handbook ({bot.model.name}). Press Enter on an empty line to stop.')
        while True:
            try:
                question = input('\nYou: ').strip()
            except EOFError:
                break
            if not question:
                break
            show(bot, question, args.show_chunks, args.show_prompt)
        return 0
    except LLMError as err:
        print(f'Model problem ({err.kind}): {err}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
