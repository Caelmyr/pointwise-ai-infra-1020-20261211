from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from factory import full, prefix, sentence
from tokenloom.corpus.service import Shelf
from tokenloom.lexicon.service import DEFAULTS
from tokenloom.loader.contracts import Step
from tokenloom.loader.service import Loader


class TestLoader(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.shelf = Shelf(self.root / 'corpus.db')
        self.shelf.add('ready', [full()], DEFAULTS, 4)
        self.loader = self.open()
        self.step = Step('training', 9)

    def open(self):
        return Loader(self.shelf, self.root / 'steps.db')

    def test_issue_reopens_and_then_consumes(self):
        initial = self.loader.issue(self.step, 'ready', 0, DEFAULTS.signature())
        self.assertEqual(initial['attempt'], 1)
        self.assertEqual(initial['state'], 'issued')
        self.assertEqual(self.loader.total_for(self.step)['counted_targets'], 0)
        second = self.open()
        self.assertEqual(second.get(self.step), initial)
        committed = second.consume(self.step)
        self.assertEqual(committed['state'], 'consumed')
        self.assertEqual(second.consume(self.step), committed)
        self.assertEqual(second.total_for(self.step)['counted_targets'], 2)

    def test_wrong_vocabulary_never_creates_step(self):
        with self.assertRaisesRegex(ValueError, 'vocabulary differs'):
            self.loader.issue(self.step, 'ready', 0, 'a' * 64)
        with self.assertRaises(KeyError):
            self.loader.get(self.step)
        self.assertEqual(self.loader.progress('training'), {'training': 'training', 'latest_step': None, 'states': {}})

    def test_new_attempt_after_cancellation(self):
        first = self.loader.issue(self.step, 'ready', 0)
        cancelled = self.open().cancel(self.step)
        self.assertEqual(cancelled['attempt'], first['attempt'])
        self.assertEqual(cancelled['state'], 'cancelled')
        second = self.open().issue(self.step, 'ready', 1)
        self.assertGreater(second['attempt'], first['attempt'])
        self.assertEqual(second['payload']['batch']['sequence'], 1)
        self.assertEqual(second['state'], 'issued')

    def test_original_source_can_be_read_after_reimport(self):
        first = self.loader.issue(self.step, 'ready', 0)
        self.shelf.add('ready', [prefix(sentence('short', (2,), '1'))], DEFAULTS, 4)
        loaded = self.loader.get(self.step)
        self.assertEqual(loaded, first)
        identity = self.loader.receipt_matches(self.step)
        self.assertFalse(identity['active_origin'])
        self.assertEqual(identity['uploaded_digest'], first['payload']['corpus_digest'])
        self.assertNotEqual(identity['current_digest'], identity['uploaded_digest'])
        with self.assertRaisesRegex(ValueError, 'already issued'):
            self.loader.issue(self.step, 'ready', 0)

    def test_steps_use_pagination_and_count_commits_only(self):
        for number in (1, 7, 16):
            self.loader.issue(Step('training', number), 'ready', 0)
        self.loader.consume(Step('training', 1))
        self.loader.cancel(Step('training', 7))
        latest = self.loader.steps('training', after=7)
        self.assertEqual([row['step'] for row in latest['steps']], [16])
        self.assertEqual(latest['after'], 16)
        audit = self.loader.inspect_run('training')
        self.assertEqual(audit['state_counts'], {'issued': 1, 'consumed': 1, 'cancelled': 1})
        self.assertEqual(audit['applied_targets'], 2)

    def test_consumed_batch_is_immutable_across_retries(self):
        self.loader.issue(self.step, 'ready', 0)
        consumed = self.loader.consume(self.step)
        self.assertEqual(self.open().issue(self.step, 'ready', 0), consumed)
        with self.assertRaisesRegex(ValueError, 'no longer awaiting'):
            self.open().cancel(self.step)
        with self.assertRaisesRegex(ValueError, 'another training batch'):
            self.loader.issue(self.step, 'ready', 1)
        self.assertEqual(self.loader.get(self.step), consumed)
