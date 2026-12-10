from ..packing.service import unpack
from .contracts import DeliverySchedule, VirtualClock


class DeliveryBroker:
    """One trainer fetch -> exactly one training graph handoff.

    The scheduler uses deterministic readiness inputs (``ready_ms``) rather than
    wall-clock waits.  The default ``warm_first`` policy hands the warmed
    width-4 JOIN graph back inside the 5 ms window and defers every fragment it
    does not cover (the independent tail) to a later step.  ``cold_wait``
    instead delivers the width-6 graph containing every target in the same step
    and records that the warm window was missed.
    """

    def __init__(self, shelf, loader, schedule: DeliverySchedule, clock=None):
        self.shelf = shelf
        self.loader = loader
        self.schedule = schedule
        self.clock = clock or VirtualClock()

    def evaluate(self):
        candidates = []
        for slot in self.schedule.slots():
            envelope = self.shelf.get(slot.corpus)
            width = envelope['width']
            candidates.append({
                'slot_id': slot.slot_id,
                'label': slot.label or slot.slot_id,
                'corpus': slot.corpus,
                'sequence': slot.sequence,
                'width': width,
                'ready_ms': slot.ready_ms,
                'elapsed_ms': slot.ready_ms,
                'deadline_ms': self.schedule.deadline_ms,
                'within_deadline': slot.ready_ms <= self.schedule.deadline_ms,
                'warm': slot.warm,
            })
        return candidates

    def select(self, candidates):
        schedule = self.schedule
        by_id = {row['slot_id']: row for row in candidates}
        if schedule.strategy == 'cold_wait' and schedule.cold is not None:
            selected = by_id[schedule.cold.slot_id]
            window = 'missed' if not selected['within_deadline'] else 'hit'
            return selected, window
        warm = by_id.get(schedule.warm.slot_id) if schedule.warm is not None else None
        if warm is None:
            return candidates[0], 'hit' if candidates[0]['within_deadline'] else 'missed'
        window = 'hit' if warm['within_deadline'] else 'missed'
        return warm, window

    def fetch(self, step, *, expected_stamp=None):
        candidates = self.evaluate()
        selected, warm_window = self.select(candidates)
        request = self.shelf.take(selected['corpus'], selected['sequence'])
        batch = unpack(request['batch'])
        if expected_stamp is not None and expected_stamp != batch.stamp:
            raise ValueError('trainer vocabulary differs from pack')

        covered = {(portion.fence, portion.sample, portion.part) for portion in batch.portions}
        deferred = self._deferred_fragments(selected, covered)
        cold_missed = self._cold_window_miss(candidates, selected)

        for candidate in candidates:
            candidate['decision'] = 'selected' if candidate is selected else (
                'deferred_reference' if candidate['slot_id'] == 'cold' and self.schedule.strategy == 'warm_first'
                else 'not_selected')

        delivery = {
            'kind': 'step_graph_handoff',
            'strategy': self.schedule.strategy,
            'time_source': 'deterministic_schedule',
            'deadline_ms': self.schedule.deadline_ms,
            'started_at_ms': self.clock.now_ms,
            'warm_window': warm_window,
            'selected': selected,
            'candidates': candidates,
            'cold_missed_window': cold_missed,
            'graph': {
                'corpus': selected['corpus'],
                'sequence': selected['sequence'],
                'width': len(batch.ids),
                'vocab_stamp': batch.stamp,
                'ids': list(batch.ids),
                'mask': list(batch.mask),
                'resets': list(batch.resets),
                'portions': [_portion_doc(part) for part in batch.portions],
                'join_contexts': batch.join_contexts(),
                'targets': sum(batch.mask),
                'occupied': batch.portions[-1].high,
                'digest': request['batch']['digest'],
                'corpus_digest': request['corpus_digest'],
            },
            'effective_targets': sum(batch.mask),
            'delivered_fragments': [
                {'sample': part.sample, 'part': part.part, 'fence': part.fence,
                 'targets': sum(batch.mask[part.low:part.high]),
                 'begin': part.begin, 'end': part.end,
                 'reset': part.reset, 'join_front': list(part.join_front) if part.join_front else None}
                for part in batch.portions],
            'deferred_fragments': deferred,
            'one_graph_per_fetch': True,
        }
        view = self.loader.issue(step, selected['corpus'], selected['sequence'],
                                 expected_stamp, delivery=delivery)
        return {'delivery': delivery, 'step': view}

    def _cold_window_miss(self, candidates, selected):
        cold = next((row for row in candidates if row['slot_id'] == 'cold'), None)
        if cold is None or cold is selected:
            return None
        if cold['within_deadline']:
            return {'slot_id': cold['slot_id'], 'ready_ms': cold['ready_ms'],
                    'deadline_ms': self.schedule.deadline_ms, 'missed': False}
        return {'slot_id': cold['slot_id'], 'corpus': cold['corpus'],
                'sequence': cold['sequence'], 'width': cold['width'],
                'ready_ms': cold['ready_ms'], 'deadline_ms': self.schedule.deadline_ms,
                'missed_by_ms': cold['ready_ms'] - self.schedule.deadline_ms,
                'missed': True}

    def _deferred_fragments(self, selected, covered):
        """Fragments present in the complete cold graph but absent from the
        selected graph, with the next stored sequence that carries them."""
        cold_slot = self.schedule.cold
        if cold_slot is None or selected['slot_id'] == cold_slot.slot_id:
            return []
        complete_request = self.shelf.take(cold_slot.corpus, cold_slot.sequence)
        complete = unpack(complete_request['batch'])
        warm_report = self.shelf.get(selected['corpus'])['report']
        next_index = {}
        for raw_batch in warm_report['batches']:
            for portion in raw_batch['portions']:
                identity = portion['fence'], portion['sample'], portion['part']
                next_index.setdefault(identity, (raw_batch['sequence'], raw_batch['width']))
        deferred = []
        for portion in complete.portions:
            identity = (portion.fence, portion.sample, portion.part)
            if identity in covered:
                continue
            placement = next_index.get(identity)
            deferred.append({
                'sample': portion.sample,
                'part': portion.part,
                'fence': portion.fence,
                'targets': sum(complete.mask[portion.low:portion.high]),
                'begin': portion.begin,
                'end': portion.end,
                'next': ({'corpus': selected['corpus'], 'sequence': placement[0],
                          'width': placement[1]} if placement else None),
                'reason': 'outside_selected_graph',
            })
        return deferred


def _portion_doc(portion):
    return {'sample': portion.sample, 'part': portion.part, 'fence': portion.fence,
            'low': portion.low, 'high': portion.high, 'begin': portion.begin,
            'end': portion.end, 'reset': portion.reset,
            'join_front': list(portion.join_front) if portion.join_front else None}
