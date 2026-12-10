from contextlib import closing
import json
import sqlite3

from .contracts import Capture


class TrainingShelf:
    def __init__(self, database):
        self.database = database
        with self.open() as conn, conn:
            conn.execute('PRAGMA journal_mode = WAL')
            conn.execute('CREATE TABLE IF NOT EXISTS corpus_set (name TEXT PRIMARY KEY, manifest BLOB NOT NULL)')

    def open(self):
        return closing(sqlite3.connect(self.database))

    def get(self, name):
        with self.open() as conn:
            result = conn.execute('SELECT manifest FROM corpus_set WHERE name=?', (name,)).fetchone()
        if result is None:
            raise KeyError(name)
        return Capture.from_bytes(result[0])

    def pin(self, capture):
        value = json.dumps(capture.envelope(), ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        with self.open() as conn, conn:
            conn.execute('INSERT INTO corpus_set VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET manifest=excluded.manifest',
                         (capture.name, value.encode('utf-8')))

    def enumerate(self, prefix='', cap=100):
        with self.open() as conn:
            result = conn.execute('SELECT name FROM corpus_set WHERE substr(name, 1, ?) = ? ORDER BY name LIMIT ?',
                                  (len(prefix), prefix, cap))
            return [row[0] for row in result]
