from collections import Counter, deque

from ..codec.contracts import Damage, Flag
from ..codec.service import records
from .collect import Partition


def scan(chunks, sample_limit=24, record_limit=65536):
    if not 0 <= sample_limit <= 1000:
        raise ValueError('fault sample cap outside range')
    reader = Partition()
    faults = deque(maxlen=sample_limit)
    errors = Counter()
    for event in records(chunks, record_limit):
        if isinstance(event, Damage):
            reader.quarantine()
            issue = event.code
        else:
            try:
                if event.head == Flag.VOCAB:
                    reader.select(event)
                elif event.head == Flag.FENCE:
                    reader.fence_off(event)
                else:
                    reader.add(event)
                continue
            except ValueError as exc:
                issue = str(exc)
        errors[issue] += 1
        faults.append({'begin': event.begin, 'end': event.end, 'error': issue})
    return {'segments': reader.export(), 'replays': reader.replays, 'faults': dict(errors),
            'sampled_faults': list(faults)}


def select_rows(report, sample):
    return [row for row in report['segments'] if row['sample'] == sample]


def spans_by_source(report):
    groups = {}
    for row in report['segments']:
        key = row['fence'], row['sample'], row['vocab']
        bucket = groups.setdefault(key, {'fence': row['fence'], 'sample': row['sample'],
                                         'vocab': row['vocab'], 'fragments': [], 'targets': 0})
        bucket['targets'] += sum(row['weights'])
        bucket['fragments'].append({'part': row['part'], 'begin': row['begin'], 'end': row['end']})
    for bucket in groups.values():
        bucket['fragments'].sort(key=lambda fragment: fragment['part'])
    return [groups[key] for key in sorted(groups)]


def gaps(report, sample):
    entries = [item for item in spans_by_source(report) if item['sample'] == sample]
    output = []
    for item in entries:
        previous = -1
        missing = []
        for row in item['fragments']:
            if row['part'] - previous > 1:
                missing.append([previous + 1, row['part']])
            previous = row['part']
        output.append({'fence': item['fence'], 'missing': missing, 'source': item})
    return {'sample': sample, 'scopes': output}
