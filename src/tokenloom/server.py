from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit
import json

from .lexicon.service import DEFAULTS
from .loader.contracts import Step

ROUTES = ('GET /healthz', 'GET /routes', 'POST /corpus', 'GET /corpus',
          'POST /step', 'GET /step', 'POST /commit', 'POST /cancel',
          'POST /deliver', 'GET /confirmations')


def _optional_int(query, name):
    value = query.get(name)
    return int(value) if value is not None else None


def dispatch(run, method, target, raw):
    parsed = urlsplit(target)
    try:
        pieces = parse_qsl(parsed.query, keep_blank_values=True, max_num_fields=12)
        query = dict(pieces)
        if len(query) != len(pieces):
            raise ValueError('duplicate query key')
        signature = method + ' ' + parsed.path
        if signature == 'GET /routes':
            return 200, {'available': ROUTES}
        if signature == 'GET /healthz':
            return 200, {'status': 'ok'}
        if signature == 'POST /corpus':
            return 201, run.shelf.add(query['name'], [raw], DEFAULTS, int(query['width']))
        if signature == 'GET /corpus':
            return 200, run.shelf.get(query['name']) if 'name' in query else run.shelf.listing()
        if signature in ('POST /step', 'GET /step', 'POST /commit', 'POST /cancel',
                         'POST /deliver', 'GET /confirmations'):
            step = Step(query['training'], int(query['number']))
            if signature == 'POST /step':
                return 201, run.issue(step, query['corpus'], int(query['sequence']), query.get('expect'))
            if signature == 'GET /step':
                return 200, run.get(step)
            if signature == 'POST /cancel':
                return 200, run.cancel(step)
            if signature == 'GET /confirmations':
                return 200, run.confirmation_ledger(step)
            if signature == 'POST /commit':
                if any(key in query for key in ('token', 'attempt', 'digest', 'stamp')):
                    return 200, run.commit(
                        step, token=query.get('token'),
                        attempt=_optional_int(query, 'attempt'),
                        vocab_stamp=query.get('stamp'), batch_digest=query.get('digest'))
                return 200, run.consume(step)
            if signature == 'POST /deliver':
                return 201, run.deliver(
                    step, query['warm_corpus'], int(query['warm_sequence']),
                    query['cold_corpus'], int(query['cold_sequence']),
                    deadline_ms=float(query.get('deadline_ms', 5.0)),
                    warm_ready_ms=float(query.get('warm_ready_ms', 1.0)),
                    cold_ready_ms=float(query.get('cold_ready_ms', 20.0)),
                    strategy=query.get('strategy', 'warm_first'),
                    expected_stamp=query.get('expect'))
        return 404, {'error': 'route unavailable'}
    except KeyError as exc:
        return 404, {'error': f'missing {exc}'}
    except ValueError as exc:
        return 422, {'error': str(exc)}


def serve(run, port, address):
    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 <= length <= 8 * 1024 * 1024:
                    self.close_connection = True
                    code, value = 413, {'error': 'body outside limit'}
                else:
                    code, value = dispatch(run, self.command, self.path, self.rfile.read(length))
            except ValueError:
                code, value = 400, {'error': 'invalid request envelope'}
            content = json.dumps(value, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        do_GET = respond
        do_POST = respond

    with ThreadingHTTPServer((address, port), Handler) as api:
        api.serve_forever()
