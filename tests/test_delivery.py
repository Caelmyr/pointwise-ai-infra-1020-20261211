import json
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from tokenloom.__main__ import main
from tokenloom.corpus.service import Shelf
from tokenloom.delivery import DeliveryBroker, DeliverySchedule, GraphSlot
from tokenloom.lexicon.service import DEFAULTS
from tokenloom.loader.contracts import Step
from tokenloom.loader.service import Loader

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


class DeliveryHarness:
    def __init__(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.shelf = Shelf(self.root / 'corpus.db')
        data = (EXAMPLES / 'joined.tokens').read_bytes()
        self.shelf.add('join4', [data], DEFAULTS, 4)
        self.shelf.add('join6', [data], DEFAULTS, 6)
        self.loader = Loader(self.shelf, self.root / 'steps.db')
        self.step = Step('trainer', 7)

    def cleanup(self):
        self.temp.cleanup()

    def schedule(self, strategy='warm_first'):
        return DeliverySchedule(
            deadline_ms=5.0, strategy=strategy,
            warm=GraphSlot('warm', 'join4', 0, 1.0, warm=True),
            cold=GraphSlot('cold', 'join6', 0, 20.0, warm=False))

    def broker(self, strategy='warm_first'):
        return DeliveryBroker(self.shelf, self.loader, self.schedule(strategy))


class TestWarmFirstDelivery(TestCase):
    def setUp(self):
        self.h = DeliveryHarness()
        self.addCleanup(self.h.cleanup)

    def test_one_graph_per_fetch_warm_head_with_deferred_tail(self):
        handoff = self.h.broker().fetch(self.h.step)
        delivery = handoff['delivery']
        view = handoff['step']
        self.assertEqual(view['attempt'], 1)
        self.assertEqual(view['state'], 'issued')
        self.assertEqual(delivery['kind'], 'step_graph_handoff')
        self.assertTrue(delivery['one_graph_per_fetch'])
        self.assertEqual(delivery['time_source'], 'deterministic_schedule')
        self.assertEqual(delivery['warm_window'], 'hit')

        selected = delivery['selected']
        self.assertEqual((selected['slot_id'], selected['corpus'], selected['sequence'],
                           selected['width']), ('warm', 'join4', 0, 4))
        self.assertEqual((selected['ready_ms'], selected['elapsed_ms'],
                          selected['deadline_ms']), (1.0, 1.0, 5.0))
        self.assertTrue(selected['within_deadline'])
        self.assertEqual(selected['decision'], 'selected')

        graph = delivery['graph']
        self.assertEqual(graph['ids'], [2, 3, 4, 5])
        self.assertEqual(graph['mask'], [0, 0, 1, 1])
        self.assertEqual(graph['resets'], [0])
        self.assertEqual(graph['targets'], 2)
        self.assertEqual(graph['join_contexts'][0]['front_part'], 0)
        self.assertEqual(graph['digest'], view['grant']['batch_digest'])
        self.assertEqual(view['grant']['attempt'], 1)
        self.assertEqual(len(view['grant']['token']), 32)
        self.assertEqual(view['grant']['vocab_stamp'], DEFAULTS.signature())

        self.assertEqual(delivery['effective_targets'], 2)
        delivered = {f['sample'] + str(f['part']): f for f in delivery['delivered_fragments']}
        self.assertEqual(set(delivered), {'head0', 'head1'})
        self.assertFalse(delivered['head1']['reset'])
        self.assertEqual(delivered['head1']['join_front'], ['head', 0])

        deferred = delivery['deferred_fragments']
        self.assertEqual(len(deferred), 1)
        tail = deferred[0]
        self.assertEqual((tail['sample'], tail['part'], tail['targets']), ('tail', 0, 2))
        self.assertEqual((tail['begin'], tail['end']), (81, 110))
        self.assertEqual(tail['next'], {'corpus': 'join4', 'sequence': 1, 'width': 4})

        missed = delivery['cold_missed_window']
        self.assertTrue(missed['missed'])
        self.assertEqual(missed['ready_ms'], 20.0)
        self.assertEqual(missed['deadline_ms'], 5.0)
        self.assertEqual(missed['missed_by_ms'], 15.0)
        decisions = {c['slot_id']: c['decision'] for c in delivery['candidates']}
        self.assertEqual(decisions, {'warm': 'selected', 'cold': 'deferred_reference'})

    def test_repeat_fetch_of_same_step_reads_same_attempt(self):
        first = self.h.broker().fetch(self.h.step)
        second = self.h.broker().fetch(self.h.step)
        self.assertEqual(second['step']['attempt'], first['step']['attempt'])
        self.assertEqual(second['step']['grant']['token'], first['step']['grant']['token'])
        self.assertEqual(second, first)

    def test_cold_wait_delivers_all_targets_and_records_missed_window(self):
        handoff = self.h.broker('cold_wait').fetch(self.h.step)
        delivery = handoff['delivery']
        self.assertEqual(delivery['warm_window'], 'missed')
        selected = delivery['selected']
        self.assertEqual((selected['slot_id'], selected['width'], selected['ready_ms']),
                         ('cold', 6, 20.0))
        self.assertFalse(selected['within_deadline'])
        graph = delivery['graph']
        self.assertEqual(graph['ids'], [2, 3, 4, 5, 6, 7])
        self.assertEqual(graph['mask'], [0, 0, 1, 1, 1, 1])
        self.assertEqual(graph['resets'], [0, 4])
        self.assertEqual(delivery['effective_targets'], 4)
        self.assertEqual(delivery['deferred_fragments'], [])
        self.assertIsNone(delivery['cold_missed_window'])

    def test_vocab_fingerprint_mismatch_blocks_handoff_before_journal(self):
        with self.assertRaisesRegex(ValueError, 'vocabulary differs'):
            self.h.broker().fetch(self.h.step, expected_stamp='a' * 64)
        with self.assertRaises(KeyError):
            self.h.loader.get(self.h.step)


class TestConfirmationBindingBoundary(TestCase):
    def setUp(self):
        self.h = DeliveryHarness()
        self.addCleanup(self.h.cleanup)
        self.step = self.h.step

    def test_deferred_old_confirmation_never_trains_replacement(self):
        broker = self.h.broker()
        first = broker.fetch(self.step)
        token1 = first['step']['grant']['token']
        digest1 = first['step']['grant']['batch_digest']

        self.assertEqual(self.h.loader.cancel(self.step)['state'], 'cancelled')

        parked = self.h.loader.commit(self.step, token=token1, attempt=1, batch_digest=digest1)
        self.assertEqual(parked['confirmation']['outcome'], 'deferred')
        self.assertEqual(parked['step']['state'], 'cancelled')

        second = broker.fetch(self.step)
        view2 = second['step']
        self.assertEqual(view2['attempt'], 2)
        flushed = view2['flushed_confirmations']
        self.assertEqual(len(flushed), 1)
        self.assertEqual(flushed[0]['outcome'], 'rejected_stale')
        self.assertEqual(flushed[0]['attempt'], 1)
        token2 = view2['grant']['token']
        digest2 = view2['grant']['batch_digest']
        self.assertNotEqual(token1, token2)

        # The old confirmation arriving again is idempotently rejected.
        stale = self.h.loader.commit(self.step, token=token1, attempt=1)
        self.assertEqual(stale['confirmation']['outcome'], 'rejected_stale')

        accepted = self.h.loader.commit(self.step, token=token2, attempt=2,
                                        batch_digest=digest2)
        self.assertEqual(accepted['confirmation']['outcome'], 'accepted')
        self.assertEqual(accepted['step']['state'], 'consumed')
        self.assertEqual(accepted['step']['attempt'], 2)
        self.assertEqual(accepted['step']['payload']['batch']['digest'], digest2)

        # Repeated delivery reads back the exact same receipt.
        repeated = self.h.loader.commit(self.step, token=token2, attempt=2,
                                        batch_digest=digest2)
        self.assertEqual(repeated['confirmation']['outcome'], 'accepted')
        self.assertEqual(repeated['confirmation']['reason'], 'repeat_delivery')
        self.assertEqual(repeated['step'], accepted['step'])

        ledger = self.h.loader.confirmation_ledger(self.step)
        self.assertEqual([g['attempt'] for g in ledger['grants']], [1, 2])
        outcomes = [c['outcome'] for c in ledger['confirmations']]
        self.assertEqual(outcomes, ['rejected_stale', 'accepted'])

        audit = self.h.loader.inspect_run('trainer')
        self.assertEqual(audit['applied_targets'], 2)
        self.assertEqual(self.h.loader.total_for(self.step)['counted_targets'], 2)

    def test_stale_confirmation_cannot_claim_a_different_new_package(self):
        first = self.h.broker().fetch(self.step)  # attempt 1: warm head graph
        token1 = first['step']['grant']['token']
        self.h.loader.cancel(self.step)
        # Restart with the deferred tail graph on the same step number.
        tail_view = self.h.loader.issue(self.step, 'join4', 1)
        self.assertEqual(tail_view['attempt'], 2)
        token2 = tail_view['grant']['token']

        stale = self.h.loader.commit(self.step, token=token1, attempt=1)
        self.assertEqual(stale['confirmation']['outcome'], 'rejected_stale')
        self.assertEqual(stale['step']['state'], 'issued')

        done = self.h.loader.commit(self.step, token=token2, attempt=2)
        self.assertEqual(done['confirmation']['outcome'], 'accepted')
        batch = done['step']['payload']['batch']
        self.assertEqual(batch['ids'], [6, 7, 0, 0])
        self.assertEqual(batch['mask'], [1, 1, 0, 0])
        self.assertEqual(sum(batch['mask']), 2)
        self.assertEqual(done['step']['grant']['batch_digest'], batch['digest'])
        audit = self.h.loader.inspect_run('trainer')
        self.assertEqual(audit['applied_targets'], 2)

    def test_wrong_batch_identity_on_commit_is_rejected(self):
        handoff = self.h.broker().fetch(self.step)
        token = handoff['step']['grant']['token']
        with self.assertRaisesRegex(ValueError, 'batch identity differs'):
            self.h.loader.commit(self.step, token=token, attempt=1,
                                 batch_digest='0' * 64)
        self.assertEqual(self.h.loader.get(self.step)['state'], 'issued')

    def test_credential_free_commit_binds_current_attempt_grant(self):
        self.h.broker().fetch(self.step)
        result = self.h.loader.commit(self.step)
        self.assertEqual(result['confirmation']['outcome'], 'accepted')
        self.assertEqual(result['step']['state'], 'consumed')
        ledger = self.h.loader.confirmation_ledger(self.step)
        self.assertEqual([c['outcome'] for c in ledger['confirmations']], ['accepted'])
        self.assertEqual(ledger['confirmations'][0]['token'],
                         ledger['grants'][0]['token'])


class TestDeliveryCliEntry(TestCase):
    def test_cli_deliver_commit_cancel_reclaim_flow(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / 'state'
        source = EXAMPLES / 'joined.tokens'

        def cli(*args):
            written, errors = StringIO(), StringIO()
            with redirect_stdout(written), redirect_stderr(errors):
                code = main(['--root', str(root), *map(str, args)])
            self.assertEqual(code, 0, errors.getvalue())
            return json.loads(written.getvalue())

        cli('ingest', 'join4', source, '--width', 4, '--chunk', 1)
        cli('ingest', 'join6', source, '--width', 6, '--chunk', 7)
        handoff = cli('deliver', 'train', 7, 'join4', 0, 'join6', 0)
        self.assertEqual(handoff['delivery']['effective_targets'], 2)
        self.assertEqual(handoff['delivery']['warm_window'], 'hit')
        token1 = handoff['step']['grant']['token']
        self.assertEqual(cli('cancel', 'train', 7)['state'], 'cancelled')
        parked = cli('commit', 'train', 7, '--token', token1, '--attempt', 1)
        self.assertEqual(parked['confirmation']['outcome'], 'deferred')
        second = cli('deliver', 'train', 7, 'join4', 0, 'join6', 0)
        self.assertEqual(second['step']['attempt'], 2)
        token2 = second['step']['grant']['token']
        done = cli('commit', 'train', 7, '--token', token2, '--attempt', 2)
        self.assertEqual(done['confirmation']['outcome'], 'accepted')
        self.assertEqual(cli('step', 'train', 7)['state'], 'consumed')
        ledger = cli('confirmations', 'train', 7)
        self.assertEqual([c['outcome'] for c in ledger['confirmations']],
                         ['rejected_stale', 'accepted'])
        audit = cli('run-audit', 'train')
        self.assertEqual(audit['applied_targets'], 2)
        joins = cli('joins', 'join4')
        self.assertEqual(joins['states'], {'effective': 1})
        self.assertEqual(joins['graph_connections'][0]['back_part'], 1)


if __name__ == '__main__':
    from unittest import main
    main()
