from unittest import TestCase

from factory import fragment
from tokenloom.lexicon.service import DEFAULTS
from tokenloom.packing.service import batches_for_sample, loss_view, make_batches, unpack, validate_plan


class TestPacking(TestCase):
    def test_packs_reset_boundaries_and_masks(self):
        rows = [fragment('first', tokens=(2, 4, 5), mask=(0, 1, 1)),
                fragment('second', tokens=(6, 7), mask=(1, 0), begin=11)]
        report = make_batches(rows, DEFAULTS, 7)
        [batch] = report['batches']
        self.assertEqual(batch['resets'], (0, 3))
        self.assertEqual(batch['ids'], (2, 4, 5, 6, 7, 0, 0))
        self.assertEqual(batch['mask'], (0, 1, 1, 1, 0, 0, 0))
        self.assertEqual(validate_plan(report), {'positions': 2, 'targets': 3, 'padding': 2})

    def test_all_context_allowed_with_zero_loss(self):
        report = make_batches([fragment(mask=(0, 0))], DEFAULTS, 5)
        [b] = report['batches']
        self.assertEqual(b['targets'], 0)
        self.assertEqual(b['occupied'], 2)
        self.assertEqual(b['mask'], (0,) * 5)
        self.assertEqual(report['padding'], 3)
        self.assertEqual(report['targets'], 0)

    def test_oversize_fragment_skipped_with_source_identity(self):
        rows = [fragment('big', tokens=(2, 5, 6), mask=(1, 1, 1)), fragment('small')]
        report = make_batches(rows, DEFAULTS, 2)
        self.assertEqual(report['skipped'], [{'sample': 'big', 'part': 0, 'cost': 3,
                                               'reason': 'length_exceeds_graph'}])
        self.assertEqual(report['targets'], 1)
        self.assertEqual(report['batches'][0]['portions'][0]['sample'], 'small')
        self.assertEqual(batches_for_sample(report, 'big'), [])

    def test_first_fit_does_not_drop_unfilled_tail(self):
        rows = [fragment('a'), fragment('b'), fragment('c')]
        result = make_batches(rows, DEFAULTS, 4)
        self.assertEqual([b['occupied'] for b in result['batches']], [4, 2])
        self.assertEqual([b['targets'] for b in result['batches']], [2, 1])
        self.assertEqual([b['sequence'] for b in result['batches']], [0, 1])
        self.assertEqual(result['padding'], 2)
        self.assertEqual(batches_for_sample(result, 'c')[0]['sequence'], 1)

    def test_tampering_token_id_fails_digest_validation(self):
        original = make_batches([fragment()], DEFAULTS, 3)['batches'][0]
        loaded = unpack(original)
        self.assertEqual(loaded.ids, (2, 9, 0))
        altered = {**original, 'ids': (4, 9, 0)}
        with self.assertRaisesRegex(ValueError, 'integrity'):
            unpack(altered)
        with self.assertRaisesRegex(ValueError, 'padding mask'):
            unpack({**original, 'mask': (0, 1, 1)})

    def test_loss_view_has_no_target_in_padding(self):
        rows = [fragment('a', tokens=(2, 3), mask=(0, 1)), fragment('b', begin=12)]
        packed = make_batches(rows, DEFAULTS, 5)['batches'][0]
        detail = loss_view(packed, 1, 5)
        self.assertEqual(detail['targets'], 2)
        self.assertEqual(detail['sections'], [
            {'sample': 'a', 'part': 0, 'first': 1, 'last': 2, 'supervised': 1, 'source': [5, 9]},
            {'sample': 'b', 'part': 0, 'first': 2, 'last': 4, 'supervised': 1, 'source': [12, 16]}])
        with self.assertRaisesRegex(ValueError, 'outside graph'):
            loss_view(packed, 1, 6)
