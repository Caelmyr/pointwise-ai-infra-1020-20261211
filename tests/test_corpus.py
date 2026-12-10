from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from factory import full, prefix, sentence
from tokenloom.corpus.service import Shelf, compile_report
from tokenloom.lexicon.service import DEFAULTS


class TestCorpus(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.db = Path(root.name) / 'corpus.db'
        self.shelf = Shelf(self.db)
        self.data = full()

    def test_report_reopens_byte_split_import(self):
        expected = self.shelf.add('epoch', [self.data], DEFAULTS, 6)
        replay = self.shelf.add('epoch', (bytes((value,)) for value in self.data), DEFAULTS, 6)
        self.assertEqual(replay['digest'], expected['digest'])
        new = Shelf(self.db)
        self.assertEqual(new.get('epoch')['digest'], expected['digest'])
        self.assertEqual(new.get('epoch')['report']['targets'], 4)
        self.assertEqual(new.take('epoch', 0)['batch']['occupied'], 6)

    def test_compilation_separates_wire_and_vocabulary_errors(self):
        row1 = sentence('wrong', (2, 1024), '01')
        row2 = sentence('malformed', (2, 3), '1')
        row3 = sentence('valid', (2, 3), '01')
        sample = compile_report([prefix(row1, row2, row3)], DEFAULTS, 6)
        self.assertEqual(sample['transport']['faults'], {'tokens and mask length differ': 1})
        self.assertEqual(sample['vocabulary']['issues'], {'token_beyond_vocab': 1})
        self.assertEqual(sample['targets'], 1)
        self.assertEqual(len(sample['batches'][0]['portions']), 1)

    def test_compare_reports_changed_source_and_graph(self):
        self.shelf.add('first', [self.data], DEFAULTS, 6)
        tiny = prefix(sentence('tail', (6, 7), '11'))
        self.shelf.add('second', [tiny], DEFAULTS, 4)
        delta = self.shelf.compare('first', 'second')
        self.assertEqual(delta['target_delta'], -2)
        self.assertEqual(delta['widths'], [6, 4])
        self.assertEqual(delta['changes'], [{'sample': 'head', 'part': 0, 'fence': 1, 'old': True, 'new': False}])
        self.assertEqual(self.shelf.validate('second')['positions'], 1)

    def test_corpus_window_remembers_source_byte_ranges(self):
        self.shelf.add('words', [self.data], DEFAULTS, 6)
        located = self.shelf.trace('words', 'tail')
        self.assertEqual(len(located['batches']), 1)
        tail = located['batches'][0]['boundaries'][0]
        self.assertEqual((tail['low'], tail['high']), (4, 6))
        self.assertEqual(tail['end'], len(self.data))
        selection = self.shelf.inspect_batch('words', 0, 4, 6)
        self.assertEqual(selection['sections'][0]['source'], [tail['begin'], tail['end']])
        self.assertEqual(selection['targets'], 2)

    def test_corpus_checks_written_digest(self):
        self.shelf.add('broken', [self.data], DEFAULTS, 4)
        with self.shelf.db.open() as conn, conn:
            stored = conn.execute('SELECT manifest FROM corpus_set WHERE name=?', ('broken',)).fetchone()[0]
            changed = stored.replace(b'\"occupied\":4', b'\"occupied\":5')
            self.assertNotEqual(changed, stored)
            conn.execute('UPDATE corpus_set SET manifest=? WHERE name=?', (changed, 'broken'))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.shelf.get('broken')

    def test_storage_lists_lexical_prefix_without_like_wildcards(self):
        for name in ('west-a', 'west-b', 'east'):
            self.shelf.add(name, [self.data], DEFAULTS, 6)
        self.assertEqual(self.shelf.listing(prefix='west', cap=1), {'corpora': ['west-a']})
        self.assertEqual(self.shelf.listing(prefix='w%'), {'corpora': []})
        self.assertEqual(self.shelf.listing()['corpora'], ['east', 'west-a', 'west-b'])
        result = self.shelf.summarize('west-a')
        self.assertEqual((result['positions'], result['targets'], result['padding']), (6, 4, 0))
