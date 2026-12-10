import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from factory import full, prefix, sentence
from tokenloom.__main__ import main
from tokenloom.corpus.service import Shelf
from tokenloom.loader.service import Loader
from tokenloom.server import dispatch


class TestEntrypoints(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'words'
        self.source.write_bytes(full())
        self.data_range = self.root / 'state'

    def cli(self, *args, status=0):
        written, errors = StringIO(), StringIO()
        with redirect_stdout(written), redirect_stderr(errors):
            code = main(['--root', str(self.data_range), *map(str, args)])
        self.assertEqual(code, status, errors.getvalue())
        self.assertFalse(written.getvalue() if code else errors.getvalue())
        return json.loads(errors.getvalue() if code else written.getvalue())

    def api(self, method, path, raw=b''):
        loader = Loader(Shelf(self.root / 'api-archive.db'), self.root / 'api-journal.db')
        status, result = dispatch(loader, method, path, raw)
        return status, json.loads(json.dumps(result))

    def test_normal_training_path_post_issue_consume(self):
        stencil = self.cli('vocab')['signature']
        ingest = self.cli('ingest', 'corpus', self.source, '--chunk', 1)
        self.assertEqual(ingest['report']['targets'], 4)
        self.assertEqual(ingest['report']['padding'], 0)
        issued = self.cli('issue', 'train', 1, 'corpus', 0, '--expected-stamp', stencil)
        self.assertEqual(issued['payload']['batch']['stamp'], stencil)
        self.assertEqual(issued['payload']['batch']['mask'], [0, 0, 1, 1, 1, 1])
        ack = self.cli('consume', 'train', 1)
        self.assertEqual(ack['payload'], issued['payload'])
        self.assertEqual(ack['state'], 'consumed')
        self.assertEqual(self.cli('step', 'train', 1), ack)
        self.assertEqual(self.cli('run-audit', 'train')['applied_targets'], 4)

    def test_report_and_trace_share_packed_byte_ranges(self):
        result = self.cli('ingest', 'alpha', self.source)
        tail = self.cli('trace', 'alpha', 'tail')['batches'][0]['boundaries'][0]
        loss = self.cli('loss-window', 'alpha', 0, 4, 6)
        self.assertEqual(loss['sections'][0]['source'], [tail['begin'], tail['end']])
        self.assertEqual(loss['targets'], 2)
        self.assertEqual(self.cli('validate', 'alpha'), {'corpus': 'alpha', 'sources': 2, 'positions': 2,
                                                        'targets': 4, 'padding': 0})
        self.assertEqual(self.cli('report', 'alpha')['digest'], result['digest'])
        self.assertEqual(self.cli('corpora'), {'corpora': ['alpha']})

    def test_comparison_finds_replaced_token_values(self):
        first = self.cli('ingest', 'old', self.source, '--width', 6)
        self.source.write_bytes(prefix(sentence('tail', (8, 9), '11')))
        second = self.cli('ingest', 'new', self.source, '--width', 4)
        self.assertNotEqual(first['digest'], second['digest'])
        change = self.cli('compare', 'old', 'new')
        self.assertEqual(change['target_delta'], -2)
        self.assertEqual([row['sample'] for row in change['changes']], ['head', 'tail'])
        token_detail = self.cli('token-detail', 'new', 'tail')
        self.assertEqual([row['token'] for row in token_detail['visible']], [8, 9])
        self.assertEqual(self.cli('token-histogram', 'new', '--targets')['histogram'], [[8, 1], [9, 1]])

    def test_loss_mask_version_change_blocks_step_before_mutation(self):
        self.cli('ingest', 'ready', self.source)
        error = self.cli('issue', 'train', 1, 'ready', 0, '--expected-stamp', 'a' * 64, status=1)
        self.assertEqual(error['error'], 'trainer vocabulary differs from pack')
        self.assertEqual(self.cli('steps', 'train')['steps'], [])
        self.assertEqual(self.cli('loss-window', 'ready', 0, 4, 6)['targets'], 2)

    def test_reimport_retains_issued_origin(self):
        first = self.cli('ingest', 'stable', self.source)
        issued = self.cli('issue', 'train', 1, 'stable', 0)
        self.assertEqual(issued['payload']['corpus_digest'], first['digest'])
        second = self.cli('ingest', 'stable', self.source, '--width', 4)
        check = self.cli('receipt-source', 'train', 1)
        self.assertFalse(check['active_origin'])
        self.assertEqual(check['current_digest'], second['digest'])
        self.assertEqual(self.cli('step', 'train', 1), issued)

    def test_wire_read_stays_read_only_and_bounded(self):
        first = self.cli('wire', self.source, '--chunk', 1)
        second = self.cli('wire', self.source, '--chunk', 7)
        self.assertEqual(first, second)
        self.assertEqual([row['head'] for row in first['records']], ['V', 'S', 'S'])
        diag = self.cli('wire-audit', self.source, '--chunk', 2)
        self.assertEqual(diag['tags'], {'V': 1, 'S': 2})
        self.assertEqual(diag['bytes'], self.source.stat().st_size)
        self.assertFalse(self.data_range.exists())

    def test_http_dispatch_carries_batch_to_independent_step_journal(self):
        self.assertEqual(self.api('GET', '/healthz'), (200, {'status': 'ok'}))
        listed = self.api('GET', '/routes')[1]['available']
        self.assertIn('POST /corpus', listed)
        self.assertIn('POST /step', listed)
        self.assertIn('POST /commit', listed)
        saved = self.api('POST', '/corpus?name=feb&width=4', full())
        self.assertEqual(saved[0], 201)
        self.assertEqual(self.api('GET', '/corpus?name=feb'), (200, saved[1]))
        grant = self.api('POST', '/step?training=job&number=7&corpus=feb&sequence=1')
        self.assertEqual(grant[0], 201)
        self.assertEqual(grant[1]['payload']['batch']['targets'], 2)
        end = self.api('POST', '/commit?training=job&number=7')
        self.assertEqual(end[1]['state'], 'consumed')
        self.assertEqual(self.api('GET', '/step?training=job&number=7'), end)

    def test_http_invalid_query_does_not_allocate(self):
        self.assertEqual(self.api('POST', '/corpus?name=one&name=two&width=6', full())[0], 422)
        self.assertEqual(self.api('GET', '/corpus'), (200, {'corpora': []}))
        self.assertEqual(self.api('POST', '/commit?training=train&number=1')[0], 404)
        self.assertEqual(self.api('GET', '/unknown'), (404, {'error': 'route unavailable'}))
        self.assertEqual(self.api('POST', '/step?training=train&number=-1&corpus=none&sequence=0')[0], 422)

    def test_cli_rejects_malformed_trainer_fingerprint(self):
        self.cli('ingest', 'ready', self.source)
        error = self.cli('issue', 'train', 20, 'ready', 0, '--expected-stamp', '01', status=1)
        self.assertIn('fingerprint', error['error'])
        self.assertEqual(self.cli('steps', 'train')['after'], -1)
        self.assertEqual(self.cli('report', 'ready')['report']['targets'], 4)

    def test_source_windows_use_real_escape_boundaries(self):
        report = self.cli('wire', self.source, '--chunk', 1)
        first = report['records'][1]
        self.assertEqual(first['head'], 'S')
        self.assertIn('\x1eJOIN(head,0,1)', first['fields'][-1])
        window = self.cli('wire', self.source, '--start', first['begin'] + 1, '--stop', first['end'])
        self.assertEqual(window['hits'], 1)
        self.assertFalse(window['records'][0]['contained'])
        self.assertEqual(window['records'][0]['end'], first['end'])

    def test_graph_probe_records_distinct_operational_batches(self):
        result = self.cli('probe-graphs', 4, 6)
        self.assertEqual(result['warm']['first_targets'], 2)
        self.assertEqual(result['warm']['later_targets'], 2)
        self.assertEqual(result['complete']['first_targets'], 4)
        self.assertEqual(result['complete']['later_targets'], 0)
        self.assertFalse(self.data_range.exists())
