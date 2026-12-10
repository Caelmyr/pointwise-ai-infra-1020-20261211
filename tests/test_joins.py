import sys
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))

from factory import fragment, prefix, sentence  # noqa: E402
from tokenloom.codec.contracts import Damage, Flag
from tokenloom.codec.service import audit_wire, encode, records
from tokenloom.corpus.service import compile_report
from tokenloom.fragments.service import join_report, scan
from tokenloom.lexicon.service import DEFAULTS
from tokenloom.packing.service import make_batches, validate_plan
from tokenloom.replay.fixtures import chunked, v2_sample

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def example_bytes(name):
    return (EXAMPLES / f'{name}.tokens').read_bytes()


def compile_all_cuts(data, width=4):
    whole = compile_report([data], DEFAULTS, width)
    bytewise = compile_report((bytes((byte,)) for byte in data), DEFAULTS, width)
    assert bytewise == whole
    for cut in range(len(data) + 1):
        split = compile_report([data[:cut], data[cut:]], DEFAULTS, width)
        assert split == whole, f'block cut at {cut} changed compilation'
    for seed in range(12):
        sliced = compile_report(chunked(data, 17, seed + 3), DEFAULTS, width)
        assert sliced == whole, f'random chunk seed {seed} changed compilation'
    return whole


class TestJoinWireAndParity(TestCase):
    def test_j_tag_is_a_three_field_record(self):
        data = example_bytes('joined')
        audit = audit_wire([data])
        self.assertEqual(audit['tags'], {'V': 1, 'S': 3, 'J': 1})
        self.assertEqual(audit['wire_faults'], {})
        events = list(records([data]))
        joins = [event for event in events if getattr(event, 'head', None) == Flag.JOIN]
        self.assertEqual(len(joins), 1)
        join = joins[0]
        self.assertEqual(join.fields, ('head', '0', '1'))
        self.assertEqual((join.begin, join.end), (47, 58))

    def test_v2_fixture_matches_shipped_examples_byte_for_byte(self):
        self.assertEqual(b''.join(v2_sample(b'J\thead\t0\t1\x1e')), example_bytes('joined'))
        self.assertEqual(b''.join(v2_sample(b'F\x1e')), example_bytes('reset'))

    def test_examples_match_whole_block_byte_split_and_random_chunks(self):
        for name in ('joined', 'reset', 'normal'):
            with self.subTest(name=name):
                report = compile_all_cuts(example_bytes(name), 4)
                self.assertEqual(report['transport']['faults'], {})
        wide = compile_all_cuts(example_bytes('joined'), 6)
        self.assertEqual(wide['targets'], 4)

    def test_chunk_cuts_inside_escape_field_and_utf8_half_char(self):
        # Every single-byte cut of the joined stream must compile identically;
        # the loop above covers cuts inside 0x10 0x3e escapes and the Chinese
        # gloss UTF-8 sequences as well as field/tab boundaries.
        data = example_bytes('joined')
        report = compile_report([data], DEFAULTS, 4)
        gloss_cut = data.index('目标'.encode('utf-8')) + 1  # split a 3-byte char
        split = compile_report([data[:gloss_cut], data[gloss_cut:]], DEFAULTS, 4)
        self.assertEqual(split['batches'], report['batches'])


class TestJoinSemantics(TestCase):
    def test_effective_join_merges_context_without_mid_reset_width4(self):
        report = compile_report([example_bytes('joined')], DEFAULTS, 4)
        transport = report['transport']
        self.assertEqual(transport['join_replays'], 0)
        self.assertEqual(len(transport['joins']), 1)
        join = transport['joins'][0]
        self.assertEqual((join['sample'], join['front'], join['back'], join['state']),
                         ('head', 0, 1, 'effective'))
        self.assertIsNone(join['reason'])
        self.assertEqual((join['begin'], join['end']), (47, 58))

        head = report['batches'][0]
        self.assertEqual(head['ids'], (2, 3, 4, 5))
        self.assertEqual(head['mask'], (0, 0, 1, 1))
        self.assertEqual(head['resets'], (0,))
        self.assertEqual(head['targets'], 2)
        flags = [(p['part'], p['reset'], p['join_front']) for p in head['portions']]
        self.assertEqual(flags, [(0, True, None), (1, False, ('head', 0))])
        edge = head['join_contexts'][0]
        self.assertEqual((edge['sample'], edge['part'], edge['front_part']), ('head', 1, 0))
        self.assertEqual((edge['low'], edge['front_low']), (2, 0))
        self.assertEqual((edge['begin'], edge['end']), (58, 81))
        self.assertEqual(edge['front_source'], [8, 47])

        tail = report['batches'][1]
        self.assertEqual(tail['ids'], (6, 7, 0, 0))
        self.assertEqual(tail['mask'], (1, 1, 0, 0))
        self.assertEqual(tail['resets'], (0,))
        self.assertEqual(tail['join_contexts'], [])

        overview = join_report(report)
        self.assertEqual(overview['states'], {'effective': 1})
        self.assertEqual([e['back_part'] for e in overview['graph_connections']], [1])
        self.assertEqual(overview['shared_context']['head'][0]['positions'], [0, 2])

    def test_effective_join_in_width6_keeps_tail_reset(self):
        report = compile_report([example_bytes('joined')], DEFAULTS, 6)
        batch = report['batches'][0]
        self.assertEqual(batch['ids'], (2, 3, 4, 5, 6, 7))
        self.assertEqual(batch['mask'], (0, 0, 1, 1, 1, 1))
        self.assertEqual(batch['resets'], (0, 4))
        self.assertEqual([p['reset'] for p in batch['portions']], [True, False, True])
        self.assertEqual(batch['targets'], 4)

    def test_reset_example_has_no_real_join_and_keeps_every_reset(self):
        report = compile_report([example_bytes('reset')], DEFAULTS, 4)
        self.assertEqual(report['transport']['joins'], [])
        self.assertEqual(audit_wire([example_bytes('reset')])['tags'],
                         {'V': 1, 'S': 3, 'F': 1})
        head = report['batches'][0]
        # Same token/mask content as joined width 4, but the fence between the
        # two head fragments forces a fresh reset at position 2.
        self.assertEqual(head['ids'], (2, 3, 4, 5))
        self.assertEqual(head['mask'], (0, 0, 1, 1))
        self.assertEqual(head['resets'], (0, 2))
        self.assertTrue(all(p['reset'] for p in head['portions']))
        self.assertEqual(head['join_contexts'], [])

    def test_escaped_join_like_payload_in_gloss_creates_no_link(self):
        normal_scan = scan([example_bytes('normal')])
        self.assertEqual(normal_scan['joins'], [])
        # joined.tokens contains the same escaped JOIN-looking gloss text plus
        # exactly one real J record (the standalone frame at offset 47).
        joined_scan = scan([example_bytes('joined')])
        self.assertEqual([(j['begin'], j['end'], j['state']) for j in joined_scan['joins']],
                         [(47, 58, 'effective')])
        normal = compile_report([example_bytes('normal')], DEFAULTS, 6)
        self.assertEqual(normal['transport']['joins'], [])
        for batch in normal['batches']:
            self.assertEqual(batch['join_contexts'], [])
            self.assertTrue(all(p['reset'] for p in batch['portions']))
        gloss_record = [e for e in records([example_bytes('normal')])
                        if getattr(e, 'head', None) == Flag.SAMPLE][0]
        self.assertIn('\x1eJOIN(head,0,1)', gloss_record.fields[-1])

    def test_fence_between_join_and_back_revokes_authorization(self):
        data = b''.join([
            encode('V', 'train'),
            encode('S', 'head', 0, '2,3', '00', '前文'),
            encode('J', 'head', '0', '1'),
            encode('F'),
            encode('S', 'head', 1, '4,5', '11', '目标'),
            encode('S', 'tail', 0, '6,7', '11', '尾'),
        ])
        report = compile_report([data], DEFAULTS, 4)
        join = report['transport']['joins'][0]
        self.assertEqual(join['state'], 'broken')
        self.assertEqual(join['reason'], 'fence')
        head = report['batches'][0]
        self.assertEqual(head['resets'], (0, 2))
        self.assertEqual(head['join_contexts'], [])

    def test_vocabulary_change_and_bad_frame_revoke_join(self):
        h0 = encode('S', 'head', 0, '2,3', '00', '前文')
        join = encode('J', 'head', '0', '1')
        h1 = encode('S', 'head', 1, '4,5', '11', '目标')
        # Vocabulary generation change (a new V scope) between J and successor.
        vocab_change = b''.join([encode('V', 'train'), h0, join, encode('V', 'other'), h1])
        report = scan([vocab_change])
        self.assertEqual(report['joins'][0]['state'], 'broken')
        self.assertEqual(report['joins'][0]['reason'], 'vocabulary_change')
        # A bad wire frame quarantines the scope; a fresh V reopens it.
        bad_frame = b''.join([encode('V', 'train'), h0, join, b'\x10\x1e',
                              encode('V', 'train'), h1])
        report = compile_report([bad_frame], DEFAULTS, 4)
        self.assertEqual(report['transport']['faults'], {'bad_escape': 1})
        self.assertEqual(report['transport']['joins'][0]['state'], 'broken')
        self.assertEqual(report['transport']['joins'][0]['reason'], 'bad_frame')
        self.assertEqual(report['batches'][0]['resets'], (0, 2))

    def test_join_before_successor_appears_is_not_evidence(self):
        data = b''.join([encode('V', 'train'),
                         encode('S', 'head', 0, '2,3', '00', '前文'),
                         encode('J', 'head', '0', '5')])
        report = compile_report([data], DEFAULTS, 4)
        self.assertEqual(report['transport']['joins'][0]['state'], 'pending')
        self.assertEqual(report['transport']['joins'][0]['reason'], 'successor_not_seen')
        self.assertEqual(report['batches'][0]['resets'], (0,))
        self.assertEqual(report['batches'][0]['join_contexts'], [])

    def test_join_referencing_unseen_front_is_a_fault(self):
        data = prefix(encode('J', 'head', '0', '1'),
                      sentence('head', (2, 3), '00', part=1))
        report = scan([data])
        self.assertEqual(report['faults'], {'JOIN references unseen front segment': 1})
        self.assertEqual(report['joins'], [])

    def test_replayed_join_and_fragment_do_not_double_supervise(self):
        h0 = encode('S', 'head', 0, '2,3', '00', '前文')
        join = encode('J', 'head', '0', '1')
        h1 = encode('S', 'head', 1, '4,5', '11', '目标')
        tail = encode('S', 'tail', 0, '6,7', '11', '尾')
        data = b''.join([encode('V', 'train'), h0, join, join, h1, h1, tail])
        report = compile_report([data], DEFAULTS, 8)
        transport = report['transport']
        self.assertEqual(transport['join_replays'], 1)
        self.assertEqual(transport['replays'], 1)
        self.assertEqual(len(transport['joins']), 1)
        self.assertEqual(len(transport['segments']), 3)
        batch = report['batches'][0]
        self.assertEqual(batch['ids'], (2, 3, 4, 5, 6, 7, 0, 0))
        self.assertEqual(batch['mask'], (0, 0, 1, 1, 1, 1, 0, 0))
        self.assertEqual(batch['targets'], 4)
        self.assertEqual(report['targets'], 4)

    def test_conflicting_fragment_same_part_keeps_confirmed_record(self):
        original = sentence('head', (2, 3), '00', part=0)
        conflicting = sentence('head', (2, 9), '00', part=0)
        data = prefix(original, conflicting)
        report = scan([data])
        self.assertEqual(report['faults'], {'conflicting fragment replay': 1})
        self.assertEqual(report['segments'][0]['token_ids'], (2, 3))

    def test_conflicting_join_back_slot_keeps_first_authorization(self):
        h0 = encode('S', 'head', 0, '2,3', '00', 'a')
        h1 = encode('S', 'head', 1, '4,5', '00', 'b')
        h2 = encode('S', 'head', 2, '6,7', '11', 'c')
        first = encode('J', 'head', '0', '2')
        rival = encode('J', 'head', '1', '2')
        data = b''.join([encode('V', 'train'), h0, h1, first, rival, h2])
        report = scan([data])
        self.assertEqual(report['faults'], {'conflicting JOIN authorization': 1})
        self.assertEqual(len(report['joins']), 1)
        self.assertEqual((report['joins'][0]['front'], report['joins'][0]['back']), (0, 2))
        compiled = compile_report([data], DEFAULTS, 8)
        edge = compiled['batches'][0]['join_contexts']
        self.assertEqual(len(edge), 1)
        self.assertEqual((edge[0]['part'], edge[0]['front_part']), (2, 0))

    def test_bad_escape_regression_still_drains_one_frame(self):
        bad = b'V\ttrain' + bytes((16, 30))
        good = encode('V', 'right')
        result = list(records([bad[:7], bad[7:], good]))
        damages = [event for event in result if isinstance(event, Damage)]
        self.assertEqual([event.code for event in damages], ['bad_escape'])
        self.assertEqual(result[-1].fields, ('right',))

    def test_join_across_a_graph_boundary_keeps_a_reset(self):
        # An intervening fragment seals the front in an earlier graph; the back
        # must start its own graph with a reset instead of naming a missing front.
        rows = [
            fragment('head', part=0, tokens=(2, 3), mask=(0, 0), begin=5),
            fragment('other', part=0, tokens=(8, 9, 10), mask=(1, 1, 1), begin=20),
            fragment('head', part=1, tokens=(4, 5), mask=(1, 1), begin=40),
        ]
        links = {(1, 'head', 1): (1, 'head', 0)}
        report = make_batches(rows, DEFAULTS, 3, links)
        self.assertEqual(len(report['batches']), 3)
        back = report['batches'][2]
        self.assertEqual(back['ids'], (4, 5, 0))
        self.assertEqual(back['resets'], (0,))
        self.assertTrue(back['portions'][0]['reset'])
        self.assertIsNone(back['portions'][0]['join_front'])
        self.assertEqual(back['join_contexts'], [])
        self.assertEqual(validate_plan(report)['positions'], 3)


if __name__ == '__main__':
    from unittest import main
    main()
