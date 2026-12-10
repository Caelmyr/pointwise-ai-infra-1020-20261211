from contextlib import closing, contextmanager
import json
import secrets
import sqlite3

from .contracts import Issued


class Journal:
    def __init__(self, destination):
        self.destination = destination
        with self.edit() as conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS steps (
                training TEXT NOT NULL, number INTEGER NOT NULL,
                attempt INTEGER NOT NULL, body TEXT NOT NULL, status TEXT NOT NULL,
                PRIMARY KEY(training, number)
            )''')
            conn.execute('''CREATE TABLE IF NOT EXISTS grants (
                training TEXT NOT NULL, number INTEGER NOT NULL, attempt INTEGER NOT NULL,
                token TEXT NOT NULL, vocab_stamp TEXT NOT NULL, batch_digest TEXT NOT NULL,
                PRIMARY KEY(training, number, attempt)
            )''')
            conn.execute('''CREATE TABLE IF NOT EXISTS confirmations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                training TEXT NOT NULL, number INTEGER NOT NULL, attempt INTEGER NOT NULL,
                token TEXT, vocab_stamp TEXT, batch_digest TEXT,
                outcome TEXT NOT NULL, detail TEXT NOT NULL DEFAULT ''
            )''')
            conn.execute('''CREATE INDEX IF NOT EXISTS confirmations_step
                           ON confirmations(training, number, id)''')

    @contextmanager
    def edit(self):
        with closing(sqlite3.connect(self.destination)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            yield conn

    @staticmethod
    def fetch(conn, key):
        row = conn.execute('SELECT attempt, body, status FROM steps WHERE training=? AND number=?', key).fetchone()
        return Issued(row[0], json.loads(row[1]), row[2]) if row else None

    @staticmethod
    def grant_for(conn, key, *, token=None, attempt=None):
        if token is not None:
            row = conn.execute('''SELECT attempt, token, vocab_stamp, batch_digest
                                  FROM grants WHERE token=? AND training=? AND number=?''',
                               (token, *key)).fetchone()
        elif attempt is not None:
            row = conn.execute('''SELECT attempt, token, vocab_stamp, batch_digest
                                  FROM grants WHERE training=? AND number=? AND attempt=?''',
                               (*key, attempt)).fetchone()
        else:
            return None
        return row

    def open(self, step, package):
        raw = json.dumps(package, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        flushed = []
        with self.edit() as conn:
            known = self.fetch(conn, step.key())
            if known and known.state != 'cancelled':
                if known.payload != json.loads(raw):
                    raise ValueError('step already issued for another training batch')
                return known, flushed
            attempt = known.attempt + 1 if known else 1
            conn.execute('INSERT OR REPLACE INTO steps VALUES (?,?,?,?,?)', (*step.key(), attempt, raw, 'issued'))
            batch = package.get('batch') or {}
            token = secrets.token_hex(16)
            conn.execute('''INSERT INTO grants (training, number, attempt, token, vocab_stamp, batch_digest)
                            VALUES (?,?,?,?,?,?)''',
                        (*step.key(), attempt, token, batch.get('stamp', ''), batch.get('digest', '')))
            flushed = self._flush_deferred(conn, step.key(), attempt)
            return Issued(attempt, json.loads(raw), 'issued'), flushed

    @staticmethod
    def _flush_deferred(conn, key, new_attempt):
        rows = conn.execute('''SELECT id, attempt, token FROM confirmations
                               WHERE training=? AND number=? AND outcome='deferred'
                               ORDER BY id''', key).fetchall()
        flushed = []
        for confirmation_id, old_attempt, token in rows:
            detail = (f'deferred confirmation bound to cancelled attempt {old_attempt}; '
                      f'submitted after attempt {new_attempt} was issued')
            conn.execute("UPDATE confirmations SET outcome='rejected_stale', detail=? WHERE id=?",
                         (detail, confirmation_id))
            flushed.append({'id': confirmation_id, 'attempt': old_attempt, 'token': token,
                            'outcome': 'rejected_stale', 'detail': detail})
        return flushed

    def move(self, step, state):
        with self.edit() as conn:
            known = self.fetch(conn, step.key())
            if known is None:
                raise KeyError(step.key())
            if known.state == state:
                return known
            if known.state != 'issued':
                raise ValueError('step no longer awaiting completion')
            conn.execute('UPDATE steps SET status=? WHERE training=? AND number=?', (state, *step.key()))
            return Issued(known.attempt, known.payload, state)

    def submit_confirmation(self, key, *, token=None, attempt=None,
                             vocab_stamp=None, batch_digest=None):
        """Bind a trainer confirmation to an exact step attempt and batch identity.

        Returns an outcome envelope.  Confirmations for a cancelled attempt are
        parked as ``deferred``; they are flushed as ``rejected_stale`` once a
        new attempt is opened and can never complete the replacement package.
        """
        with self.edit() as conn:
            known = self.fetch(conn, key)
            if known is None:
                raise KeyError(key)
            grant = self.grant_for(conn, key, token=token, attempt=attempt)
            if grant is None and token is None and attempt is None:
                # A confirmation without presented credentials binds the grant
                # of the step's currently issued attempt (legacy-compatible).
                grant = self.grant_for(conn, key, attempt=known.attempt)
            if grant is None:
                outcome = 'rejected_unbound'
                self._insert(conn, key, attempt if attempt is not None else known.attempt,
                             token, vocab_stamp, batch_digest, outcome,
                             'no grant matches the presented attempt/token binding')
                return {'outcome': outcome, 'reason': 'unbound_confirmation',
                        'attempt': known.attempt, 'state': known.state}
            grant_attempt, grant_token, grant_stamp, grant_digest = grant
            prior = self._prior_confirmation(conn, key, token, grant_attempt)
            if prior is not None:
                return {'outcome': prior, 'reason': 'repeat_delivery',
                        'attempt': grant_attempt, 'state': known.state,
                        'token': grant_token}
            batch = known.payload.get('batch') or {}
            if vocab_stamp is not None and vocab_stamp != batch.get('stamp'):
                raise ValueError('confirmation vocabulary fingerprint differs from delivered batch')
            if batch_digest is not None and batch_digest != batch.get('digest'):
                raise ValueError('confirmation batch identity differs from delivered batch')
            if known.state == 'consumed' and grant_attempt == known.attempt:
                self._insert(conn, key, grant_attempt, grant_token, grant_stamp, grant_digest,
                             'accepted', 'read-back of the already confirmed attempt')
                return {'outcome': 'duplicate', 'reason': 'already_confirmed',
                        'attempt': grant_attempt, 'state': 'consumed', 'token': grant_token,
                        'vocab_stamp': grant_stamp, 'batch_digest': grant_digest}
            if known.state == 'issued' and grant_attempt == known.attempt:
                if grant_stamp != batch.get('stamp') or grant_digest != batch.get('digest'):
                    raise ValueError('grant binding does not match the issued batch')
                conn.execute("UPDATE steps SET status='consumed' WHERE training=? AND number=?", key)
                self._insert(conn, key, grant_attempt, grant_token, grant_stamp, grant_digest,
                             'accepted', 'confirmation bound to the issued attempt and batch')
                return {'outcome': 'accepted', 'attempt': grant_attempt, 'state': 'consumed',
                        'token': grant_token, 'vocab_stamp': grant_stamp,
                        'batch_digest': grant_digest}
            if known.state == 'cancelled' and grant_attempt == known.attempt:
                self._insert(conn, key, grant_attempt, grant_token, grant_stamp, grant_digest,
                             'deferred', 'the bound attempt was cancelled; held for the re-issue')
                return {'outcome': 'deferred', 'attempt': grant_attempt, 'state': 'cancelled',
                        'token': grant_token, 'vocab_stamp': grant_stamp,
                        'batch_digest': grant_digest}
            detail = (f'confirmation binds attempt {grant_attempt} but the step now holds '
                      f'attempt {known.attempt} in state {known.state}')
            self._insert(conn, key, grant_attempt, grant_token, grant_stamp, grant_digest,
                         'rejected_stale', detail)
            return {'outcome': 'rejected_stale', 'attempt': grant_attempt,
                    'current_attempt': known.attempt, 'state': known.state, 'token': grant_token}

    @staticmethod
    def _prior_confirmation(conn, key, token, attempt):
        if token is not None:
            row = conn.execute('''SELECT outcome FROM confirmations
                                  WHERE training=? AND number=? AND token=?
                                  ORDER BY id DESC LIMIT 1''', (*key, token)).fetchone()
        else:
            row = conn.execute('''SELECT outcome FROM confirmations
                                  WHERE training=? AND number=? AND attempt=? AND token IS NULL
                                  ORDER BY id DESC LIMIT 1''', (*key, attempt)).fetchone()
        return row[0] if row else None

    @staticmethod
    def _insert(conn, key, attempt, token, vocab_stamp, batch_digest, outcome, detail):
        conn.execute('''INSERT INTO confirmations
                        (training, number, attempt, token, vocab_stamp, batch_digest, outcome, detail)
                        VALUES (?,?,?,?,?,?,?,?)''',
                     (*key, attempt, token, vocab_stamp, batch_digest, outcome, detail))

    def ledger(self, key):
        with closing(sqlite3.connect(self.destination)) as conn:
            grants = [dict(zip(('attempt', 'token', 'vocab_stamp', 'batch_digest'), row))
                      for row in conn.execute('''SELECT attempt, token, vocab_stamp, batch_digest
                                                 FROM grants WHERE training=? AND number=?
                                                 ORDER BY attempt''', key)]
            confirmations = [dict(zip(('id', 'attempt', 'token', 'vocab_stamp', 'batch_digest',
                                      'outcome', 'detail'), row))
                             for row in conn.execute('''SELECT id, attempt, token, vocab_stamp,
                                                        batch_digest, outcome, detail
                                                        FROM confirmations
                                                        WHERE training=? AND number=? ORDER BY id''', key)]
        return {'training': key[0], 'number': key[1], 'grants': grants,
                'confirmations': confirmations}

    def since(self, training, after, limit):
        with closing(sqlite3.connect(self.destination)) as conn:
            yield from conn.execute('SELECT number, attempt, status FROM steps WHERE training=? AND number>?'
                                    ' ORDER BY number LIMIT ?', (training, after, limit))

    def counts(self, training):
        with closing(sqlite3.connect(self.destination)) as conn:
            rows = conn.execute('SELECT status, count(1) FROM steps WHERE training=? GROUP BY status', (training,))
            return dict(rows)

    def last_step(self, training):
        with closing(sqlite3.connect(self.destination)) as conn:
            return conn.execute('SELECT max(number) FROM steps WHERE training=?', (training,)).fetchone()[0]
