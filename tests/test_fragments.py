from unittest import TestCase

from factory import prefix, sentence
from tokenloom.codec.service import encode
from tokenloom.fragments.service import gaps, scan, select_rows, spans_by_source


class TestFragments(TestCase):
    def test_replay_idempotent_only_in_current_fence(self):
        a = sentence('alpha', (2, 3), '01')
        data = prefix(a, a, encode('F'), a)
        report = scan([data])
        self.assertEqual(report['replays'], 1)
        self.assertEqual(report['faults'], {})
        records = select_rows(report, 'alpha')
        self.assertEqual([x['fence'] for x in records], [1, 2])
        self.assertEqual([x['part'] for x in records], [0, 0])
        self.assertEqual(records[1]['end'], len(data))

    def test_conflicting_fragment_retains_original_source(self):
        a = sentence('alpha', (2, 3), '01')
        b = sentence('alpha', (2, 4), '01')
        report = scan([prefix(a, b)])
        self.assertEqual(report['faults'], {'conflicting fragment replay': 1})
        self.assertEqual(len(report['segments']), 1)
        self.assertEqual(report['segments'][0]['token_ids'], (2, 3))
        self.assertEqual(report['sampled_faults'][0]['begin'], len(prefix(a)))

    def test_grammar_fault_requires_new_vocabulary(self):
        unknown = b'X\x1e'
        row = sentence('alpha', (2, 3), '01')
        payload = prefix(unknown, row, encode('V', 'other'), row)
        report = scan([payload])
        self.assertEqual(report['faults'], {'flag': 1, 'sample has no vocabulary': 1})
        [accepted] = report['segments']
        self.assertEqual(accepted['fence'], 3)
        self.assertEqual(accepted['vocab'], 'other')
        self.assertEqual(accepted['end'], len(payload))

    def test_blank_and_bad_masks_do_not_tear_down_scope(self):
        report = scan([prefix(sentence('bad', (2,), ''), sentence('bad', (2, 3), '1'),
                              sentence('fine', (3,), '1'))])
        self.assertEqual(report['faults'], {'invalid loss mask digits': 1, 'tokens and mask length differ': 1})
        [accepted] = report['segments']
        self.assertEqual(accepted['sample'], 'fine')
        self.assertEqual(accepted['fence'], 1)

    def test_missing_part_intervals_are_half_open_and_per_scope(self):
        rows = (sentence('name', (3,), '1', part=4), sentence('name', (2,), '0', part=1),
                encode('F'), sentence('name', (2,), '1', part=0))
        captured = scan([prefix(*rows)])
        result = gaps(captured, 'name')['scopes']
        self.assertEqual([part['missing'] for part in result], [[[0, 1], [2, 4]], []])
        self.assertEqual([part['fence'] for part in result], [1, 2])
        self.assertEqual([part['targets'] for part in spans_by_source(captured)], [1, 1])

    def test_sample_cap_does_not_hide_error_count(self):
        report = scan([prefix(sentence('bad', (2,), '9') * 8)], sample_limit=2)
        self.assertEqual(len(report['sampled_faults']), 2)
        self.assertEqual(report['faults'], {'invalid loss mask digits': 8})
        self.assertEqual(report['segments'], [])
        self.assertEqual(report['replays'], 0)
