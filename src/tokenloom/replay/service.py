from math import ceil
from time import perf_counter_ns
import tracemalloc

from ..corpus.service import compile_report
from ..lexicon.service import DEFAULTS
from ..loader.contracts import Step
from .contracts import Series
from .fixtures import chunked, generated, ordinary


def demo(shelf, loader):
    report = shelf.add('example', ordinary(), DEFAULTS, 6)
    step = Step('smoke', 0)
    issued = loader.issue(step, 'example', 0, DEFAULTS.signature())
    receipt = loader.consume(step)
    return {'digest': report['digest'], 'targets': report['report']['targets'],
            'batches': len(report['report']['batches']), 'issued': issued, 'receipt': receipt}


def fuzz(iterations, seed):
    if not 1 <= iterations <= 1000:
        raise ValueError('fuzz iterations outside range')
    raw = b''.join(generated(Series(17, 7)))
    second = raw[:len(raw) // 2] + b'\x10\x02\x1e' + raw[len(raw) // 2:]
    for sample in (raw, second):
        wanted = compile_report([sample], DEFAULTS, 13)
        direct = compile_report((bytes([n]) for n in sample), DEFAULTS, 13)
        if direct != wanted:
            raise AssertionError('arbitrary byte cut changed batches')
        for turn in range(iterations):
            if compile_report(chunked(sample, 71, seed + turn), DEFAULTS, 13) != wanted:
                raise AssertionError('variable slice changed batches')
    return {'seed': seed, 'checked': 2 * (iterations + 1), 'clean_bytes': len(raw)}


def bench(count, repeat):
    config = Series(count, 18, parts=1)
    if not 1 <= repeat <= 20:
        raise ValueError('benchmark repeat outside range')
    values = []
    tracemalloc.start()
    try:
        for _ in range(repeat):
            start = perf_counter_ns()
            report = compile_report(generated(config), DEFAULTS, 64)
            values.append(perf_counter_ns() - start)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {'samples': count, 'batches': len(report['batches']), 'targets': report['targets'],
            'samples_per_second': 10**9 * count * repeat / sum(values), 'peak_bytes': peak,
            'p95_ms': sorted(values)[ceil(repeat * .95) - 1] / 10**6}


def abrupt_tail(n):
    payload = b''.join(ordinary())
    if not 0 <= n <= len(payload):
        raise ValueError('tail cut exceeds payload')
    completed = compile_report([payload[:n]], DEFAULTS, 6)
    chunked_result = compile_report(chunked(payload[:n], 5, n), DEFAULTS, 6)
    if completed != chunked_result:
        raise AssertionError('cut changed accepted sample count')
    return {'cut': n, 'targets': completed['targets'], 'issues': completed['transport']['faults']}


def stage_counts(count, width):
    setting = Series(count, width)
    result = compile_report(generated(setting), DEFAULTS, width)
    return {'expected_samples': count, 'pairs': len(result['transport']['segments']),
            'target_slots': result['targets'], 'vocab_seen': result['vocabulary']['slots'],
            'batches': len(result['batches']), 'padding': result['padding']}


def time_budget_fixture(warm_width, full_width):
    if not 1 <= warm_width <= full_width <= 256:
        raise ValueError('invalid graph width pair')
    a = compile_report(ordinary(), DEFAULTS, warm_width)
    b = compile_report(ordinary(), DEFAULTS, full_width)

    def first(report):
        if not report['batches']:
            return {'first_occupied': 0, 'first_targets': 0, 'later_targets': 0}
        initial = report['batches'][0]
        return {'first_occupied': initial['occupied'], 'first_targets': initial['targets'],
                'later_targets': report['targets'] - initial['targets']}

    return {'warm': first(a), 'complete': first(b), 'warm_width': warm_width, 'cold_width': full_width}


def byte_overhead(count):
    from ..codec.service import audit_wire

    config = Series(count, 7)
    read = audit_wire(generated(config))
    return {'samples': count, 'fragments': read['tags'].get('S', 0), 'bytes': read['bytes'],
            'bytes_per_sample': read['bytes'] / count, 'faults': read['wire_faults']}


def enumerate_prefixes(stride):
    data = b''.join(ordinary())
    if not 1 <= stride <= len(data):
        raise ValueError('cut step outside sample size')
    positions = list(range(0, len(data), stride)) + [len(data)]
    return {'sample_bytes': len(data), 'cuts': [abrupt_tail(position) for position in positions]}


def split_distribution(seed, max_width):
    audio = b''.join(ordinary())
    buckets = {}
    cursor = 0
    for piece in chunked(audio, max_width, seed):
        cursor += len(piece)
        buckets[len(piece)] = buckets.get(len(piece), 0) + 1
    return {'bytes': cursor, 'sizes': dict(sorted(buckets.items())), 'seed': seed}
