import random
from unittest import TestCase

from factory import full
from tokenloom.replay.contracts import Series
from tokenloom.replay.fixtures import chunked
from tokenloom.replay.service import abrupt_tail, bench, byte_overhead, enumerate_prefixes, fuzz, split_distribution
from tokenloom.replay.service import stage_counts, time_budget_fixture


class TestReplay(TestCase):
    def test_nonaligned_generated_lengths_retain_tail(self):
        plan = Series(11, 13, parts=2)
        self.assertEqual(plan.counts(), [7, 6])
        account = stage_counts(11, 13)
        self.assertEqual(account['pairs'], 22)
        self.assertEqual(account['vocab_seen'], 143)
        self.assertEqual(account['target_slots'], 121)
        self.assertEqual(account['padding'], 0)

    def test_split_seed_local_and_distribution_reproducible(self):
        before = random.getstate()
        stream = full()
        first = list(chunked(stream, 13, 8))
        self.assertEqual(first, list(chunked(stream, 13, 8)))
        self.assertNotEqual(first, list(chunked(stream, 13, 12)))
        self.assertEqual(b''.join(first), stream)
        sizes = split_distribution(8, 13)
        self.assertEqual(sum(n * count for n, count in sizes['sizes'].items()), len(stream))
        self.assertEqual(random.getstate(), before)

    def test_fault_grid_sees_closed_and_truncated_records(self):
        data = full()
        result = enumerate_prefixes(7)
        self.assertEqual(result['sample_bytes'], len(data))
        self.assertEqual(result['cuts'][0]['targets'], 0)
        self.assertEqual(result['cuts'][-1], {'cut': len(data), 'targets': 4, 'issues': {}})
        tail = abrupt_tail(len(data) - 1)
        self.assertEqual(tail['targets'], 2)
        self.assertEqual(tail['issues'], {'truncated': 1})

    def test_live_graph_fixture_counts_targets_by_first_batch(self):
        result = time_budget_fixture(4, 6)
        self.assertEqual(result['warm'], {'first_occupied': 4, 'first_targets': 2, 'later_targets': 2})
        self.assertEqual(result['complete'], {'first_occupied': 6, 'first_targets': 4, 'later_targets': 0})
        self.assertEqual(result['cold_width'], 6)
        self.assertEqual(result['warm_width'], 4)

    def test_bench_latency_and_batch_counts(self):
        result = bench(8, 2)
        self.assertEqual(result['samples'], 8)
        self.assertEqual(result['targets'], 8 * 17)
        self.assertEqual(result['batches'], 3)
        self.assertGreater(result['samples_per_second'], 0)
        self.assertGreater(result['p95_ms'], 0)
        self.assertGreater(result['peak_bytes'], 0)

    def test_fuzz_replays_both_payload_classes(self):
        result = fuzz(4, 13)
        self.assertEqual(result['seed'], 13)
        self.assertEqual(result['checked'], 10)
        self.assertGreater(result['clean_bytes'], 200)
        self.assertEqual(byte_overhead(3)['fragments'], 6)
        self.assertEqual(byte_overhead(3)['faults'], {})
