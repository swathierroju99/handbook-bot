"""run_questions.py: ask the bot every question in questions.csv and keep the answers as evidence.

    python run_questions.py                          questions.csv -> results/answers.csv and results/answers.md
    python run_questions.py --questions extra.csv    another question file with the same columns

questions.csv columns: id, question, covered (yes or no), expected_answer, expected_section (a number; empty if not
covered). For each question it saves the answer, the sections found and named, and three checks:

    found     the expected section was among the chunks found (covered questions only)
    named     the answer names the expected section (covered questions only)
    behaviour it answered a covered question, and said "I don't know" to one the handbook does not cover

The checks cannot tell whether an answer is right. Read every answer and mark it in the workbook.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aikit import LLMError  # noqa: E402
from rag import Bot  # noqa: E402

PAUSE = {'gemini': 4.5, 'groq': 2.5}
COLUMNS = ['id', 'question', 'covered', 'expected_answer', 'expected_section']


def read_questions(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in COLUMNS if rows and c not in rows[0]]
    if missing:
        raise SystemExit(f'{path.name} needs the columns {", ".join(COLUMNS)} (missing: {", ".join(missing)})')
    questions = []
    for row in rows:
        if not (row.get('question') or '').strip():
            continue
        covered = (row.get('covered') or '').strip().lower()
        if covered not in ('yes', 'no'):
            raise SystemExit(f'Question {row.get("id")}: covered must be yes or no, not "{covered}"')
        section = (row.get('expected_section') or '').strip()
        questions.append({**row, 'covered': covered == 'yes', 'expected_section': int(section) if section.isdigit() else None})
    return questions


def checks(q: dict, result: dict) -> dict:
    found_sections = [s['section_no'] for s in result['sources']]
    if q['covered']:
        found = q['expected_section'] in found_sections if q['expected_section'] else None
        named = q['expected_section'] in result['cited'] if q['expected_section'] else None
        behaviour = not result['refused']
    else:
        found = named = None
        behaviour = result['refused']
    return {'found': found, 'named': named, 'behaviour': behaviour}


def mark(value) -> str:
    return '-' if value is None else ('yes' if value else 'NO')


def main(argv=None) -> int:
    if (sys.stdout.encoding or '').lower().replace('-', '') != 'utf8':
        sys.stdout.reconfigure(errors='replace')
    p = argparse.ArgumentParser(description='Run the bot on a question file.')
    p.add_argument('--questions', default='questions.csv')
    p.add_argument('--pause', type=float, help='seconds between model calls (default: 4.5 Gemini, 2.5 Groq, 0 local)')
    args = p.parse_args(argv)
    path = HERE / args.questions
    if not path.exists():
        raise SystemExit(f'No {args.questions} here. Write your questions in a CSV file with the columns {", ".join(COLUMNS)}.')
    questions = read_questions(path)
    if not questions:
        raise SystemExit(f'{args.questions} has no questions yet.')
    try:
        bot = Bot.load()
    except LLMError as err:
        print(f'Model problem ({err.kind}): {err}')
        return 1
    pause = args.pause if args.pause is not None else float(os.environ.get('LLM_PAUSE', PAUSE.get(bot.model.provider, 0)))
    rows, called = [], 0
    for q in questions:
        if called and pause:
            time.sleep(pause)
        try:
            result = bot.ask(q['question'])
        except LLMError as err:
            print(f'Model problem ({err.kind}) on question {q["id"]}: {err}')
            print('Answers so far are not saved. Fix the problem (or wait for the limit) and run again.')
            return 1
        called += result['reason'] in ('answered', 'model_refused')
        c = checks(q, result)
        rows.append((q, result, c))
        said = "I don't know" if result['refused'] else 'answered'
        print(f'{q["id"]}: {said} | found {mark(c["found"])} | named {mark(c["named"])} | behaviour {mark(c["behaviour"])}')
    out = HERE / 'results'
    out.mkdir(exist_ok=True)
    with (out / 'answers.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'question', 'covered', 'expected_section', 'answer', 'refused', 'sections_found',
                         'sections_named', 'best_score', 'found', 'named', 'behaviour', 'warnings', 'seconds', 'model'])
        for q, r, c in rows:
            writer.writerow([q['id'], q['question'], 'yes' if q['covered'] else 'no', q['expected_section'] or '',
                             r['answer'], 'yes' if r['refused'] else 'no',
                             ' '.join(str(s['section_no']) for s in r['sources']), ' '.join(map(str, r['cited'])),
                             f'{r["best_score"]:.3f}', mark(c['found']), mark(c['named']), mark(c['behaviour']),
                             '; '.join(r['warnings']), f'{r["seconds"]:.2f}', r['model']])
    (out / 'answers.md').write_text(report(rows, bot), encoding='utf-8', newline='\n')
    print('Saved results/answers.csv and results/answers.md')
    return 0


def report(rows, bot) -> str:
    covered = [x for x in rows if x[0]['covered']]
    uncovered = [x for x in rows if not x[0]['covered']]

    def count(items, key):
        values = [c[key] for _, _, c in items if c[key] is not None]
        return f'{sum(values)} of {len(values)}' if values else '-'
    lines = ['# Test questions and answers', '']
    if bot.model.provider == 'offline':
        lines += ['> PRACTICE RUN: these answers came from the offline stand-in, which is not an AI. Set LLM_PROVIDER to '
                  'a real model and run again before you report anything.', '']
    info = bot.info
    lines += [f'Run on {datetime.now().strftime("%Y-%m-%d %H:%M")} with {bot.model.name}. Index: {info["chunks"]} chunks '
              f'({info["settings"]["chunking"]}, about {info["settings"]["chunk_words"]} words), {info["embedder"]}, '
              f'top {bot.settings.top_k}, MIN_SCORE {bot.settings.min_score:.2f}.', '',
              '| Check | Result |', '|---|---|',
              f'| Covered questions: expected section found | {count(covered, "found")} |',
              f'| Covered questions: expected section named in the answer | {count(covered, "named")} |',
              f'| Covered questions answered (not "I don\'t know") | {count(covered, "behaviour")} |',
              f'| Uncovered questions answered "I don\'t know" | {count(uncovered, "behaviour")} |', '',
              'These checks do not judge whether an answer is right: read each one below.', '']
    for q, r, c in rows:
        lines += [f'## {q["id"]}. {q["question"]}', '',
                  f'Covered: {"yes, section " + str(q["expected_section"]) if q["covered"] else "no"}. '
                  f'Found: {mark(c["found"])}. Named: {mark(c["named"])}. Behaviour: {mark(c["behaviour"])}.', '',
                  '> ' + r['answer'].replace('\n', '\n> '), '']
        if q.get('expected_answer'):
            lines += [f'Expected: {q["expected_answer"]}', '']
        found = ', '.join(f'{s["section_no"]} ({s["score"]:.2f})' for s in r['sources'])
        lines += [f'Sections found (score): {found or "none"}' + ('; ' + '; '.join(r['warnings']) if r['warnings'] else ''), '']
    return '\n'.join(lines)


if __name__ == '__main__':
    sys.exit(main())
