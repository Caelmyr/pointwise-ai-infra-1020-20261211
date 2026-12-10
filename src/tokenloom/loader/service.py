from pathlib import Path

from ..fragments.contracts import label
from ..packing.service import unpack
from .contracts import Step
from .journal import Journal


class Loader:
    def __init__(self, shelf, database):
        path = Path(database)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.journal = Journal(path)
        self.shelf = shelf

    def issue(self, step, corpus, sequence, expected_stamp=None, delivery=None):
        if expected_stamp is not None:
            if len(expected_stamp) != 64 or any(char not in '0123456789abcdef' for char in expected_stamp):
                raise ValueError('trainer vocabulary fingerprint must be a SHA-256 digest')
        request = self.shelf.take(corpus, sequence)
        batch = unpack(request['batch'])
        if expected_stamp is not None and expected_stamp != batch.stamp:
            raise ValueError('trainer vocabulary differs from pack')
        package = dict(request)
        if delivery is not None:
            package['delivery'] = delivery
        _, flushed = self.journal.open(step, package)
        view = self.get(step)
        if flushed:
            view['flushed_confirmations'] = flushed
        return view

    def consume(self, step):
        self.journal.move(step, 'consumed')
        return self.get(step)

    def cancel(self, step):
        self.journal.move(step, 'cancelled')
        return self.get(step)

    def commit(self, step, *, token=None, attempt=None, vocab_stamp=None, batch_digest=None):
        outcome = self.journal.submit_confirmation(
            step.key(), token=token, attempt=attempt,
            vocab_stamp=vocab_stamp, batch_digest=batch_digest)
        return {'confirmation': outcome, 'step': self.get(step)}

    def confirmation_ledger(self, step):
        return self.journal.ledger(step.key())

    def deliver(self, step, warm_corpus, warm_sequence, cold_corpus, cold_sequence, *,
                deadline_ms=5.0, warm_ready_ms=1.0, cold_ready_ms=20.0,
                strategy='warm_first', expected_stamp=None):
        from ..delivery import DeliveryBroker, DeliverySchedule, GraphSlot

        schedule = DeliverySchedule(
            deadline_ms=deadline_ms, strategy=strategy,
            warm=GraphSlot('warm', warm_corpus, warm_sequence, warm_ready_ms, warm=True),
            cold=GraphSlot('cold', cold_corpus, cold_sequence, cold_ready_ms, warm=False))
        broker = DeliveryBroker(self.shelf, self, schedule)
        return broker.fetch(step, expected_stamp=expected_stamp)

    def get(self, step):
        with self.journal.edit() as conn:
            value = self.journal.fetch(conn, step.key())
            if value is None:
                raise KeyError(step.key())
            grant = self.journal.grant_for(conn, step.key(), attempt=value.attempt)
        document = value.document()
        if grant is not None:
            document['grant'] = {'attempt': grant[0], 'token': grant[1],
                                 'vocab_stamp': grant[2], 'batch_digest': grant[3]}
        document['confirmations'] = self.journal.ledger(step.key())['confirmations']
        return document

    def steps(self, training, after=-1, limit=100):
        if not 1 <= limit <= 1000 or not -1 <= after < 2**31:
            raise ValueError('invalid journal window')
        records = [{'step': number, 'attempt': attempt, 'state': state}
                   for number, attempt, state in self.journal.since(label(training), after, limit)]
        return {'training': training, 'steps': records, 'after': records[-1]['step'] if records else after}

    def receipt_matches(self, step):
        held = self.get(step)
        origin = held['payload']
        try:
            current = self.shelf.take(origin['corpus'], origin['batch']['sequence'])
        except KeyError:
            return {'state': held['state'], 'attempt': held['attempt'], 'active_origin': False,
                    'uploaded_digest': origin['corpus_digest']}
        return {'state': held['state'], 'attempt': held['attempt'],
                'active_origin': current['corpus_digest'] == origin['corpus_digest'],
                'uploaded_digest': origin['corpus_digest'], 'current_digest': current['corpus_digest']}

    def inspect_run(self, training, *, limit=100):
        overview = self.steps(training, limit=limit)
        totals = {'issued': 0, 'consumed': 0, 'cancelled': 0}
        consumed_targets = 0
        for info in overview['steps']:
            saved = self.get(Step(training, info['step']))
            totals[saved['state']] += 1
            if saved['state'] == 'consumed':
                consumed_targets += sum(saved['payload']['batch']['mask'])
        return {**overview, 'state_counts': totals, 'applied_targets': consumed_targets}

    def progress(self, training):
        name = label(training)
        return {'training': name, 'latest_step': self.journal.last_step(name),
                'states': self.journal.counts(name)}

    def total_for(self, step):
        receipt = self.get(step)
        batch = unpack(receipt['payload']['batch'])
        return {'attempt': receipt['attempt'], 'counted': receipt['state'] == 'consumed',
                'counted_targets': sum(batch.mask) if receipt['state'] == 'consumed' else 0}
