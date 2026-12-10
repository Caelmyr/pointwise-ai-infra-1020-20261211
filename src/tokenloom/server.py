from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit
import json

from .lexicon.service import DEFAULTS
from .loader.contracts import Step

ROUTES = ('GET /healthz', 'GET /routes', 'POST /corpus', 'GET /corpus',
          'POST /step', 'GET /step', 'POST /commit', 'POST /cancel')


def dispatch(run, method, target, raw):
    parsed = urlsplit(target)
    try:
        pieces = parse_qsl(parsed.query, keep_blank_values=True, max_num_fields=9)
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
        if signature in ('POST /step', 'GET /step', 'POST /commit', 'POST /cancel'):
            step = Step(query['training'], int(query['number']))
            if signature == 'POST /step':
                return 201, run.issue(step, query['corpus'], int(query['sequence']), query.get('expect'))
            event = {'GET /step': run.get, 'POST /commit': run.consume, 'POST /cancel': run.cancel}
            return 200, event[signature](step)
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
