"""Tests for the handbook bot. Run them from the handbook-bot folder:  python -m unittest discover -s tests -v

They use TF-IDF embeddings and the offline stand-in, so they need no key and no internet (numpy is needed).
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from aikit import Model, Reply  # noqa: E402
from rag import DONT_KNOW, Bot, build_index, is_refusal, load_settings, make_chunks  # noqa: E402
from rag.chunking import read_sections  # noqa: E402

HANDBOOK = (HERE / 'data' / 'riverbend-handbook.md').read_text(encoding='utf-8')
BASE_ENV = {'LLM_PROVIDER': 'offline', 'EMBED_PROVIDER': 'tfidf', 'CHUNKING': 'blocks', 'CHUNK_WORDS': '80',
            'CHUNK_OVERLAP': '1', 'TOP_K': '4', 'MIN_SCORE': '0.02', 'VECTOR_STORE': 'numpy', 'EMBED_MODEL': '',
            'INDEX_DIR': 'index', 'HANDBOOK': 'data/riverbend-handbook.md'}


class Chunking(unittest.TestCase):
    def test_all_fourteen_sections_are_read(self):
        sections = read_sections(HANDBOOK)
        self.assertEqual([s['no'] for s in sections], list(range(1, 15)))
        self.assertEqual(sections[3]['title'], 'Fees and deadlines')

    def test_every_chunk_starts_with_its_section(self):
        for method in ('blocks', 'section', 'fixed'):
            for chunk in make_chunks(HANDBOOK, method, 80, 1):
                self.assertTrue(chunk['text'].startswith(f'Section {chunk["section_no"]}: '), (method, chunk['id']))

    def test_blocks_stay_near_the_size_and_keep_bullets_whole(self):
        chunks = make_chunks(HANDBOOK, 'blocks', 80, 1)
        self.assertTrue(all(c['words'] <= 80 for c in chunks), max(c['words'] for c in chunks))
        bullet = '- A replacement card costs \u20b9250 and is ready in 3 working days.'
        self.assertTrue(any(bullet in c['text'] for c in chunks))

    def test_a_split_table_repeats_its_header(self):
        chunks = [c for c in make_chunks(HANDBOOK, 'blocks', 30, 0) if '| Hostel fee' in c['text'] or '| Exam fee' in c['text']]
        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertIn('| Item | Amount | Due date |', chunk['text'])

    def test_overlap_repeats_the_last_block(self):
        text = '## 1. Test\n' + '\n'.join(f'- rule {i} ' + 'word ' * 8 for i in range(6))
        with_overlap = make_chunks(text, 'blocks', 30, 1)
        self.assertGreater(len(with_overlap), 2)
        for first, second in zip(with_overlap, with_overlap[1:]):
            self.assertEqual(first['text'].split('\n')[-1], second['text'].split('\n')[1])
        without = make_chunks(text, 'blocks', 30, 0)
        self.assertEqual(sum(c['text'].count('- rule') for c in without), 6)

    def test_section_method_gives_one_chunk_per_section(self):
        self.assertEqual(len(make_chunks(HANDBOOK, 'section')), 14)

    def test_unknown_method_is_refused(self):
        with self.assertRaises(ValueError):
            make_chunks(HANDBOOK, 'sentences')


class WithIndex(unittest.TestCase):
    """Each test gets its own copy of the bot folder, so the real index/ is never touched."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        shutil.copytree(HERE / 'data', self.root / 'data')
        self.env = mock.patch.dict(os.environ, BASE_ENV)
        self.env.start()
        build_index(load_settings(self.root), log=lambda *_: None)

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.root, ignore_errors=True)

    def bot(self, model=None):
        return Bot.load(self.root, model=model)

    def top_section(self, question):
        return self.bot().retrieve(question)[0][1]['section_no']

    def test_questions_find_their_section(self):
        cases = {
            'How much does a replacement ID card cost?': 2,
            'What is the late fee if I pay my fees after the due date?': 4,
            'When is the hostel fee due?': 4,
            'When does the library close on weekends?': 6,
            'How many devices can I connect to the Wi-Fi?': 10,
            'How long does the grievance committee take to reply?': 13,
            'What are the bus routes?': 14,
        }
        for question, section in cases.items():
            self.assertEqual(self.top_section(question), section, question)

    def test_a_covered_question_is_answered_with_its_section(self):
        result = self.bot().ask('How much does a replacement ID card cost?')
        self.assertFalse(result['refused'])
        self.assertIn('\u20b9250', result['answer'])
        self.assertEqual(result['cited'], [2])
        self.assertEqual(result['warnings'], [])

    def test_an_uncovered_topic_gets_i_dont_know(self):
        result = self.bot().ask('What are the bus routes?')
        self.assertTrue(result['refused'])
        self.assertEqual(result['reason'], 'model_refused')

    def test_an_unrelated_question_is_refused_without_calling_the_model(self):
        model = Model('offline')
        with mock.patch.object(model, 'chat', side_effect=AssertionError('the model was called')):
            result = self.bot(model).ask('Who won the cricket world cup in 2011?')
        self.assertEqual((result['refused'], result['reason'], result['answer']), (True, 'low_score', DONT_KNOW))

    def test_empty_and_too_long_questions(self):
        bot = self.bot()
        self.assertEqual(bot.ask('   ')['reason'], 'empty')
        self.assertEqual(bot.ask('library ' * 60)['reason'], 'too_long')

    def test_the_prompt_holds_the_rules_the_extracts_and_the_question(self):
        bot = self.bot()
        question = 'When does the library close on weekends?'
        system, user = bot.messages(question, bot.retrieve(question))
        self.assertIn(DONT_KNOW, system['content'])
        self.assertIn('<extract section="6" title="Library">', user['content'])
        self.assertTrue(user['content'].rstrip().endswith(f'Question: {question}'))

    def test_a_section_the_model_was_not_given_is_flagged(self):
        model = Model('offline')
        reply = Reply('Labs are open 8:30 am to 8:00 pm. (Section 9: Labs and safety)', 'offline', 'x')
        with mock.patch.object(model, 'chat', return_value=reply):
            result = self.bot(model).ask('How much does a replacement ID card cost?')
        self.assertTrue(any('not given: 9' in w for w in result['warnings']), result['warnings'])

    def test_an_answer_without_a_section_is_flagged(self):
        model = Model('offline')
        with mock.patch.object(model, 'chat', return_value=Reply('It costs 250 rupees.', 'offline', 'x')):
            result = self.bot(model).ask('How much does a replacement ID card cost?')
        self.assertIn('the answer does not name a section', result['warnings'])

    def test_a_changed_setting_makes_the_index_stale(self):
        with mock.patch.dict(os.environ, {'CHUNK_WORDS': '50'}):
            with self.assertRaises(SystemExit):
                self.bot()
            bot = Bot.load(self.root, rebuild=True, log=lambda *_: None)
            self.assertEqual(bot.info['settings']['chunk_words'], 50)

    def test_a_changed_handbook_makes_the_index_stale(self):
        path = self.root / 'data' / 'riverbend-handbook.md'
        path.write_text(path.read_text(encoding='utf-8') + '\n- A new rule.\n', encoding='utf-8')
        with self.assertRaises(SystemExit):
            self.bot()

    def test_faiss_gives_the_same_order_as_numpy(self):
        try:
            import faiss  # noqa: F401
        except ImportError:
            self.skipTest('faiss-cpu is not installed (optional)')
        question = 'When is the hostel fee due?'
        plain = [c['id'] for _, c in self.bot().retrieve(question)]
        with mock.patch.dict(os.environ, {'VECTOR_STORE': 'faiss'}):
            self.assertEqual([c['id'] for _, c in self.bot().retrieve(question)], plain)


class Settings(unittest.TestCase):
    def test_env_notes_and_empty_values(self):
        from aikit.envfile import parse_env
        text = 'MIN_SCORE=          # empty: the default\nTOP_K=6   # more chunks\nEMBED_MODEL="a #b"\n# CHUNKING=fixed\n'
        self.assertEqual(parse_env(text), {'MIN_SCORE': '', 'TOP_K': '6', 'EMBED_MODEL': 'a #b'})

    def test_empty_min_score_uses_the_embedder_default(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {**BASE_ENV, 'MIN_SCORE': ''}):
            self.assertEqual(load_settings(Path(folder)).min_score, 0.02)
            os.environ['EMBED_PROVIDER'] = 'gemini'
            self.assertEqual(load_settings(Path(folder)).min_score, 0.0)


class Refusals(unittest.TestCase):
    def test_refusal_wording(self):
        self.assertTrue(is_refusal(DONT_KNOW))
        self.assertTrue(is_refusal('I do not know. The handbook does not say.'))
        self.assertFalse(is_refusal('The library is open until 10:00 pm. (Section 6: Library)'))


if __name__ == '__main__':
    unittest.main()
