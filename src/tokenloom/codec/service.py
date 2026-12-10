from dataclasses import asdict

from .contracts import END, QUOTE, Flag, Record
from .reader import QuotedStream


def records(chunks, limit=65536):
    decoder = QuotedStream(limit)
    for chunk in chunks:
        yield from decoder.feed(chunk)
    tail = decoder.finish()
    if tail is not None:
        yield tail


def encode(flag, *fields):
    def quoted(text):
        for item in text.encode('utf-8'):
            if item in (END, QUOTE):
                yield QUOTE
                yield item ^ 32
            else:
                yield item

    if any('\t' in str(field) for field in fields):
        raise ValueError('tab in record field')
    flag = Flag(flag).value
    joined = '\t'.join((flag, *map(str, fields)))
    return bytes(quoted(joined)) + bytes([END])


def peek(chunks, start=0, stop=None, limit=50):
    if not 1 <= limit <= 1000 or start < 0 or (stop is not None and stop <= start):
        raise ValueError('invalid inspection window')
    entries = []
    for record in records(chunks):
        if record.end <= start:
            continue
        if stop is not None and record.begin >= stop:
            break
        row = asdict(record)
        if isinstance(record, Record):
            row['head'] = record.head.value
        row['contained'] = record.begin >= start and (stop is None or record.end <= stop)
        entries.append(row)
        if len(entries) == limit:
            break
    return {'hits': len(entries), 'records': entries}


def audit_wire(chunks, maximum=65536):
    from collections import Counter

    classified = Counter()
    faults = Counter()
    spans = 0
    for record in records(chunks, maximum):
        spans = record.end
        if isinstance(record, Record):
            classified[record.head.value] += 1
        else:
            faults[record.code] += 1
    return {'bytes': spans, 'tags': dict(classified), 'wire_faults': dict(faults)}
