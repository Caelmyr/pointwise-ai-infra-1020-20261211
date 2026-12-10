from dataclasses import asdict

from .contracts import Segment, integer, label


class Partition:
    def __init__(self, maximum=20000):
        if maximum < 1:
            raise ValueError('invalid partition size')
        self.maximum = maximum
        self.fence = 0
        self.vocab = None
        self.fingerprints = {}
        self.rows = []
        self.replays = 0

    def select(self, record):
        [name] = record.converted(1)
        self.vocab = label(name)
        self.fence += 1

    def fence_off(self, record):
        record.converted(0)
        self.fence += 1

    def quarantine(self):
        self.fence += 1
        self.vocab = None

    def add(self, record):
        if self.vocab is None:
            raise ValueError('sample has no vocabulary')
        sample, part, tokens, mask, gloss = record.converted(5)
        indices = tuple(integer(piece, 2**24 - 1) for piece in tokens.split(','))
        if not mask or any(bit not in '01' for bit in mask):
            raise ValueError('invalid loss mask digits')
        suffix = integer(part, 65535)
        weights = tuple(map(int, mask))
        item = Segment(sample, suffix, gloss, indices, weights, self.vocab, self.fence, record.begin, record.end)
        identity = self.fence, item.sample, suffix
        fingerprint = indices, weights, gloss
        known = self.fingerprints.get(identity)
        if known is not None:
            if fingerprint != known:
                raise ValueError('conflicting fragment replay')
            self.replays += 1
            return None
        if len(self.rows) == self.maximum:
            raise ValueError('partition capacity exceeded')
        self.fingerprints[identity] = fingerprint
        self.rows.append(item)
        return item

    def export(self):
        return [asdict(row) for row in self.rows]
