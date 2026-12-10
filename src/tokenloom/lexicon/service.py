from dataclasses import asdict
import json
from pathlib import Path

from ..fragments.contracts import Segment
from .contracts import Vocab
from .screen import Screening

DEFAULTS = Vocab('train', 1024, 0, (1,))


def read_vocab(path=None):
    if path is None:
        return DEFAULTS
    return Vocab.from_document(json.loads(Path(path).read_text(encoding='utf-8')))


def match_report(rows, vocabulary):
    screen = Screening(vocabulary)
    retained = []
    for value in rows:
        row = Segment.from_doc(value)
        if screen.admit(row):
            retained.append(row)
    return retained, screen.stats()


def compatibility(left, right):
    properties = ('name', 'ceiling', 'padding', 'forbidden')
    changed = {item: [getattr(left, item), getattr(right, item)]
               for item in properties if getattr(left, item) != getattr(right, item)}
    return {'stable': not changed, 'left': left.signature(), 'right': right.signature(), 'delta': changed}


def manifest(vocabulary):
    return {**asdict(vocabulary), 'signature': vocabulary.signature()}


def histogram(rows, vocabulary, *, only_targets=False):
    counts = {}
    screen = Screening(vocabulary)
    for value in rows:
        row = Segment.from_doc(value)
        if not screen.admit(row):
            continue
        for ident, target in zip(row.token_ids, row.weights):
            if not only_targets or target:
                counts[ident] = counts.get(ident, 0) + 1
    return {'histogram': sorted(counts.items()), 'target_only': only_targets,
            'vocabulary': screen.stats()}


def inspect_tokens(rows, vocab, sample, limit=100):
    if not 1 <= limit <= 5000:
        raise ValueError('inspection cap outside range')
    screen = Screening(vocab)
    marks = []
    positions = 0
    for value in rows:
        if value['sample'] != sample:
            continue
        row = Segment.from_doc(value)
        for detail in screen.classify_tokens(row):
            positions += 1
            if len(marks) < limit:
                marks.append({'fence': row.fence, 'part': row.part, 'source': row.begin, **detail})
    return {'sample': sample, 'total': positions, 'visible': marks}


def compare_eligibility(rows, left, right):
    a = Screening(left)
    b = Screening(right)
    changes = []
    for value in rows:
        row = Segment.from_doc(value)
        first = a.fault(row)
        second = b.fault(row)
        if first != second:
            changes.append({'sample': row.sample, 'part': row.part, 'source': row.begin,
                            'from': first, 'to': second})
    return {'changes': changes, **compatibility(left, right)}


def target_budget(rows, vocab):
    report = histogram(rows, vocab, only_targets=True)
    return sum(count for _, count in report['histogram'])
