"""chunking.py: split the handbook into chunks that each make sense on their own.

Three ways to split, so you can compare them on the same questions:

    blocks   (default) keeps each section's bullets, paragraphs and tables whole, packs them into chunks of about
             CHUNK_WORDS words, and starts every chunk with its section name. A table that has to be split repeats
             its header row in every part, so "15 July" still sits next to "Semester tuition fee".
    section  one chunk per numbered section, however long.
    fixed    plain windows of CHUNK_WORDS words with no regard for sections or tables. Use it only to see why
             structure matters: its chunks often cut a rule in half.

Every chunk is a dict: id, section_no, section_title, text, words.
"""
from __future__ import annotations

import re

SECTION = re.compile(r'^##\s+(\d+)\.\s+(.+?)\s*$')


def read_sections(markdown: str) -> list[dict]:
    """The numbered '## N. Title' sections, each with its blocks (a bullet, a paragraph or a whole table)."""
    sections, current = [], None
    for line in markdown.replace('\r\n', '\n').split('\n'):
        m = SECTION.match(line)
        if m:
            current = {'no': int(m.group(1)), 'title': m.group(2).strip(), 'blocks': []}
            sections.append(current)
            continue
        if current is None or line.startswith('#'):
            continue
        current['blocks'].append(line)
    for section in sections:
        section['blocks'] = _blocks(section['blocks'])
    return sections


def _blocks(lines: list[str]) -> list[dict]:
    """Groups lines into blocks: one per bullet, one per paragraph, one per table (kind 'table' keeps its rows)."""
    blocks, para, table = [], [], []

    def flush():
        if para:
            blocks.append({'kind': 'text', 'text': ' '.join(para)})
            para.clear()
        if table:
            blocks.append({'kind': 'table', 'header': table[:2], 'rows': table[2:]})
            table.clear()

    for raw in lines:
        line = raw.strip()
        if not line or line == '---':
            flush()
        elif line.startswith('|'):
            if para:
                flush()
            table.append(line)
        elif line.startswith(('- ', '* ')):
            flush()
            blocks.append({'kind': 'text', 'text': line})
        else:
            if table:
                flush()
            para.append(line)
    flush()
    return blocks


def _words(text: str) -> int:
    return len(text.split())


def _label(section: dict) -> str:
    return f'Section {section["no"]}: {section["title"]}'


def chunk_blocks(markdown: str, size: int = 80, overlap: int = 1) -> list[dict]:
    """Packs whole blocks into chunks of about `size` words. `overlap` repeats the last N blocks of a chunk at the
    start of the next one in the same section, so a rule that spans two bullets is not lost at the edge."""
    chunks = []
    for section in read_sections(markdown):
        pieces = []
        for block in section['blocks']:
            if block['kind'] == 'table':
                pieces += _table_parts(block, size)
            else:
                pieces.append(block['text'])
        current: list[str] = []
        for piece in pieces:
            if current and _words(' '.join(current + [piece])) > size:
                chunks.append(_chunk(section, current, len(chunks)))
                current = current[-overlap:] if overlap else []
                if current and _words(' '.join(current + [piece])) > size:
                    current = []
            current.append(piece)
        if current:
            chunks.append(_chunk(section, current, len(chunks)))
    return _renumber(chunks)


def _table_parts(block: dict, size: int) -> list[str]:
    header = '\n'.join(block['header'])
    parts, rows = [], []
    for row in block['rows']:
        if rows and _words(header + ' ' + ' '.join(rows + [row])) > size:
            parts.append(header + '\n' + '\n'.join(rows))
            rows = []
        rows.append(row)
    if rows or not parts:
        parts.append(header + ('\n' + '\n'.join(rows) if rows else ''))
    return parts


def _chunk(section: dict, pieces: list[str], index: int) -> dict:
    body = '\n'.join(pieces)
    return {'id': '', 'section_no': section['no'], 'section_title': section['title'],
            'text': f'{_label(section)}\n{body}', 'words': _words(body)}


def _renumber(chunks: list[dict]) -> list[dict]:
    counts: dict[int, int] = {}
    for chunk in chunks:
        counts[chunk['section_no']] = counts.get(chunk['section_no'], 0) + 1
        chunk['id'] = f's{chunk["section_no"]:02d}-c{counts[chunk["section_no"]]}'
    return chunks


def chunk_sections(markdown: str) -> list[dict]:
    chunks = []
    for section in read_sections(markdown):
        pieces = []
        for block in section['blocks']:
            pieces.append('\n'.join(block['header'] + block['rows']) if block['kind'] == 'table' else block['text'])
        chunks.append(_chunk(section, pieces, len(chunks)))
    return _renumber(chunks)


def chunk_fixed(markdown: str, size: int = 80, overlap_words: int = 0) -> list[dict]:
    """Plain word windows over the whole text. Each chunk is labelled with the section its first word came from."""
    words, owners = [], []
    for section in read_sections(markdown):
        for block in section['blocks']:
            text = '\n'.join(block['header'] + block['rows']) if block['kind'] == 'table' else block['text']
            for w in text.split():
                words.append(w)
                owners.append(section)
    chunks, step = [], max(1, size - overlap_words)
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if not piece:
            break
        owner = owners[start]
        chunks.append({'id': '', 'section_no': owner['no'], 'section_title': owner['title'],
                       'text': f'{_label(owner)}\n' + ' '.join(piece), 'words': len(piece)})
        if start + size >= len(words):
            break
    return _renumber(chunks)


def make_chunks(markdown: str, method: str = 'blocks', size: int = 80, overlap: int = 1) -> list[dict]:
    if method == 'blocks':
        return chunk_blocks(markdown, size, overlap)
    if method == 'section':
        return chunk_sections(markdown)
    if method == 'fixed':
        return chunk_fixed(markdown, size, overlap * 10)
    raise ValueError(f'CHUNKING must be blocks, section or fixed, not "{method}"')
