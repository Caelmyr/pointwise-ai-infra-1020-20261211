from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from factory import fragment
from tokenloom.lexicon.contracts import Vocab
from tokenloom.lexicon.service import DEFAULTS, compare_eligibility, compatibility, histogram, inspect_tokens
from tokenloom.lexicon.service import manifest, match_report, read_vocab, target_budget


class TestLexicon(TestCase):
    def test_matches_name_width_mask_and_exclusion(self):
        source = [fragment('a'), fragment('b', tokens=(2, 1024)), fragment('c', tokens=(2, 0)),
                  fragment('d', tokens=(1, 3)), fragment('e', vocab='june')]
        accepted, stats = match_report(map(asdict, source), DEFAULTS)
        self.assertEqual(accepted, [source[0]])
        self.assertEqual(stats['issues'], {'token_beyond_vocab': 1, 'supervised_padding': 1,
                                           'excluded_token': 1, 'vocab_name': 1})
        self.assertEqual(stats['targets'], 1)
        self.assertEqual(stats['slots'], 2)

    def test_signature_uses_actual_policy_fields(self):
        previous = DEFAULTS
        current = Vocab('train', 1024, 0, (1, 3))
        comparison = compatibility(previous, current)
        self.assertFalse(comparison['stable'])
        self.assertNotEqual(comparison['left'], comparison['right'])
        self.assertEqual(comparison['delta'], {'forbidden': [(1,), (1, 3)]})
        self.assertEqual(manifest(current)['signature'], current.signature())

    def test_loading_vocab_checks_exclusion_canonical_order(self):
        with TemporaryDirectory() as root:
            file = Path(root) / 'dictionary.json'
            file.write_text('{"name":"week", "ceiling":100, "padding":5, "forbidden":[8, 9]}')
            table = read_vocab(file)
            self.assertEqual(table, Vocab('week', 100, 5, (8, 9)))
            file.write_text('{"name":"week", "ceiling":100, "padding":5, "forbidden":[9, 8]}')
            with self.assertRaisesRegex(ValueError, 'canonical'):
                read_vocab(file)

    def test_target_histogram_never_counts_context(self):
        source = [asdict(fragment(tokens=(5, 5, 8), mask=(0, 1, 1))),
                  asdict(fragment('context', tokens=(0, 5), mask=(0, 0)))]
        raw = histogram(source, DEFAULTS)
        targets = histogram(source, DEFAULTS, only_targets=True)
        self.assertEqual(raw['histogram'], [(0, 1), (5, 3), (8, 1)])
        self.assertEqual(targets['histogram'], [(5, 1), (8, 1)])
        self.assertEqual(target_budget(source, DEFAULTS), 2)

    def test_inspection_cap_preserves_counts(self):
        source = [asdict(fragment(tokens=(0, 1, 5, 1024), mask=(0, 0, 1, 1)))]
        results = inspect_tokens(source, DEFAULTS, 'row', limit=3)
        self.assertEqual(results['total'], 4)
        self.assertEqual(len(results['visible']), 3)
        self.assertEqual([x['state'] for x in results['visible']], ['padding_context', 'forbidden', 'supervised'])
        self.assertTrue(all(x['source'] == 5 for x in results['visible']))

    def test_eligibility_change_uses_source_identity(self):
        data = [asdict(fragment('unchanged', tokens=(2, 3))), asdict(fragment('changed', tokens=(4, 9), begin=30))]
        compared = compare_eligibility(data, DEFAULTS, Vocab('train', 8, 0, (1,)))
        self.assertEqual(compared['changes'], [
            {'sample': 'changed', 'part': 0, 'from': None, 'to': 'token_beyond_vocab', 'source': 30}])
        self.assertIn('ceiling', compared['delta'])
        self.assertTrue(compatibility(DEFAULTS, DEFAULTS)['stable'])
