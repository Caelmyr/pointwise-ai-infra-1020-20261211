from argparse import ArgumentParser
from pathlib import Path
import json
import sys

from .codec.service import audit_wire, peek
from .corpus.service import Shelf
from .fragments.service import gaps, join_report
from .lexicon.service import compatibility, histogram, inspect_tokens, manifest, read_vocab, compare_eligibility
from .loader.contracts import Step
from .loader.service import Loader
from .replay.service import abrupt_tail, bench, byte_overhead, demo, enumerate_prefixes, fuzz, stage_counts, time_budget_fixture
from .server import serve


def chunk_file(filename, size):
    if not 1 <= size <= 2**21:
        raise ValueError('read size outside supported range')
    with open(filename, 'rb') as record:
        while fragment := record.read(size):
            yield fragment


def cli():
    parser = ArgumentParser(description='Pack tokenizer sample streams for training graphs')
    parser.add_argument('--root', type=Path, default=Path('.loom'))
    verbs = parser.add_subparsers(dest='verb', required=True)
    ingest = verbs.add_parser('ingest')
    ingest.add_argument('corpus')
    ingest.add_argument('input')
    ingest.add_argument('--width', type=int, default=6)
    ingest.add_argument('--chunk', type=int, default=8192)
    ingest.add_argument('--vocab')
    verbs.add_parser('corpora')
    verbs.add_parser('report').add_argument('corpus')
    trace = verbs.add_parser('trace')
    trace.add_argument('corpus')
    trace.add_argument('sample')
    show = verbs.add_parser('wire')
    show.add_argument('input')
    show.add_argument('--chunk', type=int, default=8192)
    show.add_argument('--start', type=int, default=0)
    show.add_argument('--stop', type=int)
    vocab = verbs.add_parser('vocab')
    vocab.add_argument('--file')
    diff = verbs.add_parser('vocab-diff')
    diff.add_argument('first')
    diff.add_argument('second')
    counts = verbs.add_parser('token-histogram')
    counts.add_argument('corpus')
    counts.add_argument('--vocab')
    counts.add_argument('--targets', action='store_true')
    for command in ('issue', 'consume', 'cancel', 'step'):
        step = verbs.add_parser(command)
        step.add_argument('training')
        step.add_argument('number', type=int)
        if command == 'issue':
            step.add_argument('corpus')
            step.add_argument('sequence', type=int)
            step.add_argument('--expected-stamp')
    commit = verbs.add_parser('commit')
    commit.add_argument('training')
    commit.add_argument('number', type=int)
    commit.add_argument('--token')
    commit.add_argument('--attempt', type=int)
    commit.add_argument('--digest')
    commit.add_argument('--stamp')
    ledger = verbs.add_parser('confirmations')
    ledger.add_argument('training')
    ledger.add_argument('number', type=int)
    deliver = verbs.add_parser('deliver')
    deliver.add_argument('training')
    deliver.add_argument('number', type=int)
    deliver.add_argument('warm_corpus')
    deliver.add_argument('warm_sequence', type=int)
    deliver.add_argument('cold_corpus')
    deliver.add_argument('cold_sequence', type=int)
    deliver.add_argument('--deadline-ms', type=float, default=5.0)
    deliver.add_argument('--warm-ready-ms', type=float, default=1.0)
    deliver.add_argument('--cold-ready-ms', type=float, default=20.0)
    deliver.add_argument('--strategy', choices=('warm_first', 'cold_wait'), default='warm_first')
    deliver.add_argument('--expected-stamp')
    joins = verbs.add_parser('joins')
    joins.add_argument('corpus')
    steps = verbs.add_parser('steps')
    steps.add_argument('training')
    steps.add_argument('--after', type=int, default=-1)
    verbs.add_parser('demo')
    inspect = verbs.add_parser('loss-window')
    inspect.add_argument('corpus')
    inspect.add_argument('sequence', type=int)
    inspect.add_argument('begin', type=int)
    inspect.add_argument('stop', type=int)
    verbs.add_parser('validate').add_argument('corpus')
    diff_data = verbs.add_parser('compare')
    diff_data.add_argument('first')
    diff_data.add_argument('second')
    for command in ('token-detail', 'fragment-gaps'):
        details = verbs.add_parser(command)
        details.add_argument('corpus')
        details.add_argument('sample')
    wire_audit = verbs.add_parser('wire-audit')
    wire_audit.add_argument('input')
    wire_audit.add_argument('--chunk', type=int, default=8192)
    check_vocab = verbs.add_parser('check-vocab-change')
    check_vocab.add_argument('corpus')
    check_vocab.add_argument('first')
    check_vocab.add_argument('second')
    verification = verbs.add_parser('receipt-source')
    verification.add_argument('training')
    verification.add_argument('number', type=int)
    verbs.add_parser('run-audit').add_argument('training')
    budget = verbs.add_parser('probe-graphs')
    budget.add_argument('warm', type=int)
    budget.add_argument('cold', type=int)
    verbs.add_parser('cut-grid').add_argument('stride', type=int)
    verbs.add_parser('byte-overhead').add_argument('count', type=int)
    faults = verbs.add_parser('fault-replay')
    faults.add_argument('cut', type=int)
    observed = verbs.add_parser('stage-counts')
    observed.add_argument('count', type=int)
    observed.add_argument('width', type=int)
    trial = verbs.add_parser('fuzz')
    trial.add_argument('--times', type=int, default=10)
    trial.add_argument('--seed', type=int, default=17)
    runtime = verbs.add_parser('bench')
    runtime.add_argument('--count', type=int, default=1000)
    runtime.add_argument('--repeat', type=int, default=3)
    http = verbs.add_parser('serve')
    http.add_argument('--host', default='127.0.0.1')
    http.add_argument('--port', type=int, default=8080)
    return parser


def execute(args):
    match args.verb:
        case 'probe-graphs':
            return time_budget_fixture(args.warm, args.cold)
        case 'wire-audit':
            return audit_wire(chunk_file(args.input, args.chunk))
        case 'cut-grid':
            return enumerate_prefixes(args.stride)
        case 'byte-overhead':
            return byte_overhead(args.count)
        case 'wire':
            return peek(chunk_file(args.input, args.chunk), args.start, args.stop)
        case 'fuzz':
            return fuzz(args.times, args.seed)
        case 'bench':
            return bench(args.count, args.repeat)
        case 'vocab':
            return manifest(read_vocab(args.file))
        case 'vocab-diff':
            return compatibility(read_vocab(args.first), read_vocab(args.second))
        case 'fault-replay':
            return abrupt_tail(args.cut)
        case 'stage-counts':
            return stage_counts(args.count, args.width)
    shelf = Shelf(args.root / 'docs.db')
    match args.verb:
        case 'ingest':
            return shelf.add(args.corpus, chunk_file(args.input, args.chunk), read_vocab(args.vocab), args.width)
        case 'report':
            return shelf.get(args.corpus)
        case 'corpora':
            return shelf.listing()
        case 'trace':
            return shelf.trace(args.corpus, args.sample)
        case 'loss-window':
            return shelf.inspect_batch(args.corpus, args.sequence, args.begin, args.stop)
        case 'validate':
            return shelf.validate(args.corpus)
        case 'compare':
            return shelf.compare(args.first, args.second)
        case 'fragment-gaps':
            gaps_report = shelf.get(args.corpus)
            return gaps(gaps_report['report']['transport'], args.sample)
        case 'joins':
            captured = shelf.get(args.corpus)
            return join_report(captured['report'])
        case 'token-detail':
            report = shelf.get(args.corpus)['report']['transport']
            return inspect_tokens(report['segments'], read_vocab(), args.sample)
        case 'check-vocab-change':
            report = shelf.get(args.corpus)['report']['transport']
            return compare_eligibility(report['segments'], read_vocab(args.first), read_vocab(args.second))
        case 'token-histogram':
            source = shelf.get(args.corpus)['report']['transport']['segments']
            return histogram(source, read_vocab(args.vocab), only_targets=args.targets)
    loader = Loader(shelf, args.root / 'steps.db')
    match args.verb:
        case 'issue':
            return loader.issue(Step(args.training, args.number), args.corpus, args.sequence, args.expected_stamp)
        case 'consume' | 'cancel' | 'step':
            action = {'consume': loader.consume, 'cancel': loader.cancel, 'step': loader.get}
            return action[args.verb](Step(args.training, args.number))
        case 'commit':
            return loader.commit(Step(args.training, args.number), token=args.token,
                                 attempt=args.attempt, vocab_stamp=args.stamp,
                                 batch_digest=args.digest)
        case 'confirmations':
            return loader.confirmation_ledger(Step(args.training, args.number))
        case 'deliver':
            return loader.deliver(Step(args.training, args.number),
                                  args.warm_corpus, args.warm_sequence,
                                  args.cold_corpus, args.cold_sequence,
                                  deadline_ms=args.deadline_ms, warm_ready_ms=args.warm_ready_ms,
                                  cold_ready_ms=args.cold_ready_ms, strategy=args.strategy,
                                  expected_stamp=args.expected_stamp)
        case 'receipt-source':
            return loader.receipt_matches(Step(args.training, args.number))
        case 'run-audit':
            return loader.inspect_run(args.training)
        case 'steps':
            return loader.steps(args.training, args.after)
        case 'demo':
            return demo(shelf, loader)
        case 'serve':
            serve(loader, args.port, args.host)


def main(argv=None):
    args = cli().parse_args(argv)
    try:
        result = execute(args)
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({'error': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    if result is not None:
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
