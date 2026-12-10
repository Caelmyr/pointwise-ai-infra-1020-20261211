from pathlib import Path

from ..fragments.contracts import label
from ..fragments.service import effective_join_keys, scan
from ..lexicon.service import match_report
from ..packing.service import batches_for_sample, make_batches, unpack
from .contracts import Capture
from .shelf import TrainingShelf


def compile_report(chunks, vocabulary, width):
    source = scan(chunks)
    matched, diagnostics = match_report(source['segments'], vocabulary)
    links = effective_join_keys(source['joins'], matched)
    batches = make_batches(matched, vocabulary, width, links)
    return {'vocabulary': diagnostics, 'transport': source, **batches}


class Shelf:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = TrainingShelf(path)

    def add(self, name, chunks, vocabulary, width):
        label(name)
        report = compile_report(chunks, vocabulary, width)
        item = Capture(name, width, vocabulary.signature(), report)
        self.db.pin(item)
        return item.envelope()

    def get(self, name):
        return self.db.get(label(name)).envelope()

    def take(self, name, sequence):
        if not isinstance(sequence, int) or sequence < 0:
            raise ValueError('invalid training sequence')
        collection = self.db.get(label(name))
        try:
            batch = collection.report['batches'][sequence]
        except IndexError as exc:
            raise KeyError(sequence) from exc
        unpack(batch)
        return {'corpus': name, 'corpus_digest': collection.envelope()['digest'], 'batch': batch}

    def listing(self, prefix='', cap=100):
        if not 1 <= cap <= 1000:
            raise ValueError('invalid listing limit')
        return {'corpora': self.db.enumerate(prefix, cap)}

    def trace(self, name, sample):
        latest = self.get(name)
        return {'corpus': name, 'sample': label(sample), 'digest': latest['digest'],
                'batches': batches_for_sample(latest['report'], sample)}

    def inspect_batch(self, name, batch, begin, stop):
        from ..packing.service import loss_view

        selected = self.take(name, batch)
        return {'corpus': name, 'sequence': batch, **loss_view(selected['batch'], begin, stop)}

    def compare(self, first, second):
        originals = self.get(first)
        candidate = self.get(second)
        initial = originals['report']
        current = candidate['report']

        def sources(report):
            return {(row['fence'], row['sample'], row['part']): row for row in report['transport']['segments']}

        older = sources(initial)
        newer = sources(current)
        crossed = []
        for key in sorted(older.keys() | newer.keys()):
            left, right = older.get(key), newer.get(key)
            fieldset = ('token_ids', 'weights', 'vocab')
            if left and right and all(left[field] == right[field] for field in fieldset):
                continue
            crossed.append({'fence': key[0], 'sample': key[1], 'part': key[2],
                            'old': left is not None, 'new': right is not None})
        return {'first': first, 'second': second, 'changes': crossed,
                'widths': [originals['width'], candidate['width']],
                'target_delta': current['targets'] - initial['targets']}

    def validate(self, name):
        from ..fragments.service import spans_by_source
        from ..packing.service import validate_plan

        report = self.get(name)['report']
        return {'corpus': name, 'sources': len(spans_by_source(report['transport'])),
                **validate_plan(report)}

    def summarize(self, name):
        saved = self.get(name)
        report = saved['report']
        footprint = sum(batch['width'] for batch in report['batches'])
        total_faults = sum(report['transport']['faults'].values())
        return {'name': name, 'digest': saved['digest'], 'batches': len(report['batches']),
                'graph_width': saved['width'], 'positions': footprint,
                'rejected_fragments': total_faults + sum(report['vocabulary']['issues'].values()),
                'too_wide': len(report['skipped']), 'targets': report['targets'], 'padding': report['padding']}
