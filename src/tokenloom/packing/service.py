from .contracts import Batch, Portion, packed_hash
from .greedy import CutPlan


def make_batches(rows, vocabulary, limit, links=None):
    plan = CutPlan(limit, vocabulary, links)
    batches = []
    for item in rows:
        ready = plan.push(item)
        if ready is not None:
            batches.append(ready.document())
    ready = plan.pop()
    if ready:
        batches.append(ready.document())
    return {'batches': batches, 'skipped': plan.rejected,
            'targets': sum(batch['targets'] for batch in batches),
            'padding': sum(batch['width'] - batch['occupied'] for batch in batches)}


def unpack(document):
    segments = tuple(Portion(**row) for row in document['portions'])
    row = Batch(document['vocab'], document['stamp'], document['sequence'], tuple(document['ids']),
                tuple(document['mask']), tuple(document['resets']), segments)
    verified = row.document()
    if verified['digest'] != document['digest']:
        raise ValueError('packed train batch integrity mismatch')
    return row


def batches_for_sample(report, name):
    matches = []
    for batch in report['batches']:
        units = [part for part in batch['portions'] if part['sample'] == name]
        if units:
            matches.append({'sequence': batch['sequence'], 'boundaries': units, 'digest': batch['digest']})
    return matches


def validate_plan(report):
    seen = set()
    effective = 0
    padding = 0
    for number, raw in enumerate(report['batches']):
        batch = unpack(raw)
        if batch.sequence != number:
            raise ValueError('invalid batch sequence in corpus')
        for part in batch.portions:
            identity = part.fence, part.sample, part.part
            if identity in seen:
                raise ValueError('a training part appears in multiple placements')
            seen.add(identity)
        effective += sum(batch.mask)
        padding += len(batch.ids) - batch.portions[-1].high
    if effective != report['targets'] or padding != report['padding']:
        raise ValueError('corpus mask accounting differs from summaries')
    return {'positions': len(seen), 'targets': effective, 'padding': padding}


def loss_view(value, begin, stop):
    batch = unpack(value)
    if not 0 <= begin < stop <= len(batch.ids):
        raise ValueError('requested loss window outside graph')
    sections = []
    for part in batch.portions:
        first = max(begin, part.low)
        last = min(stop, part.high)
        if first < last:
            sections.append({'sample': part.sample, 'part': part.part, 'first': first, 'last': last,
                             'supervised': sum(batch.mask[first:last]), 'source': [part.begin, part.end]})
    return {'begin': begin, 'stop': stop, 'targets': sum(batch.mask[begin:stop]), 'sections': sections}
