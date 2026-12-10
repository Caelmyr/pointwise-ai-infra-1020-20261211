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
            reader.quarantine(event)
            issue = event.code
        else:
            try:
                if event.head == Flag.VOCAB:
                    reader.select(event)
                elif event.head == Flag.FENCE:
                    reader.fence_off(event)
                elif event.head == Flag.JOIN:
                    reader.join(event)
                else:
                    reader.add(event)
                continue
            except ValueError as exc:
                issue = str(exc)
        errors[issue] += 1
        faults.append({'begin': event.begin, 'end': event.end, 'error': issue})
    reader.resolve_joins()
    return {'segments': reader.export(), 'joins': reader.export_joins(),
            'replays': reader.replays, 'join_replays': reader.join_replays,
            'faults': dict(errors),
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


def effective_join_keys(join_rows, matched_rows=None):
    """Return ``(fence, sample, back) -> (fence, sample, front)`` for live edges.

    When ``matched_rows`` (the vocabulary-screened segments fed to the packer)
    is given, edges whose endpoints were screened out are omitted.
    """
    allowed = None
    if matched_rows is not None:
        allowed = {(row.fence, row.sample, row.part) for row in matched_rows}
    links = {}
    for join in join_rows:
        if join.get('state') != 'effective':
            continue
        front = (join['fence'], join['sample'], join['front'])
        back = (join['fence'], join['sample'], join['back'])
        if allowed is not None and (front not in allowed or back not in allowed):
            continue
        links[back] = front
    return links


def join_report(report):
    """Summarize wire JOIN authorizations and the edges realized inside graphs."""
    transport = report.get('transport', report)
    joins = transport.get('joins', [])
    by_state = Counter(row['state'] for row in joins)
    graph_edges = []
    for batch in report.get('batches', []):
        for edge in batch.get('join_contexts', []):
            graph_edges.append({'sequence': batch['sequence'], 'width': batch['width'],
                                'graph_digest': batch['digest'], 'back_part': edge['part'],
                                **edge})
    sharing = {}
    for edge in graph_edges:
        sharing.setdefault(edge['sample'], []).append(
            {'sequence': edge['sequence'], 'back_part': edge['part'],
             'front_part': edge['front_part'], 'positions': [edge['front_low'], edge['low']],
             'back_source': [edge['begin'], edge['end']],
             'front_source': edge.get('front_source')})
    return {'joins': joins, 'states': dict(by_state), 'join_replays': transport.get('join_replays', 0),
            'graph_connections': graph_edges, 'shared_context': sharing}
