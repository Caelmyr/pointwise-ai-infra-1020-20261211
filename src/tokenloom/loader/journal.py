from contextlib import closing, contextmanager
import json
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

    @contextmanager
    def edit(self):
        with closing(sqlite3.connect(self.destination)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            yield conn

    @staticmethod
    def fetch(conn, key):
        row = conn.execute('SELECT attempt, body, status FROM steps WHERE training=? AND number=?', key).fetchone()
        return Issued(row[0], json.loads(row[1]), row[2]) if row else None

    def open(self, step, package):
        raw = json.dumps(package, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        with self.edit() as conn:
            known = self.fetch(conn, step.key())
            if known and known.state != 'cancelled':
                if known.payload != json.loads(raw):
                    raise ValueError('step already issued for another training batch')
                return known
            attempt = known.attempt + 1 if known else 1
            conn.execute('INSERT OR REPLACE INTO steps VALUES (?,?,?,?,?)', (*step.key(), attempt, raw, 'issued'))
            return Issued(attempt, json.loads(raw), 'issued')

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
