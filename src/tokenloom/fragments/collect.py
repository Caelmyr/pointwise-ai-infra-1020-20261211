from dataclasses import asdict

from .contracts import Join, Segment, integer, label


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
        self.join_replays = 0
        self.joins = []
        self.scope_events = []
        self._join_identities = {}
        self._join_back_slots = {}

    def select(self, record):
        [name] = record.converted(1)
        self.vocab = label(name)
        self.fence += 1
        self.scope_events.append((record.end, 'vocab'))

    def fence_off(self, record):
        record.converted(0)
        self.fence += 1
        self.scope_events.append((record.end, 'fence'))

    def quarantine(self, event=None):
        self.fence += 1
        self.vocab = None
        if event is not None:
            self.scope_events.append((event.end, 'bad_frame'))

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

    def join(self, record):
        """Admit a ``J`` authorization.

        A JOIN may only name a front segment already accepted in the current
        vocabulary/fence scope and a later back part.  Identical J retransmits
        are replays; a different authorization for the same back slot is a
        conflict and never replaces the confirmed one.
        """
        sample_text, front_text, back_text = record.converted(3)
        sample = label(sample_text)
        front = integer(front_text, 65535)
        back = integer(back_text, 65535)
        if back <= front:
            raise ValueError('JOIN back part must follow front part')
        if self.vocab is None:
            raise ValueError('join has no vocabulary scope')
        front_identity = self.fence, sample, front
        if front_identity not in self.fingerprints:
            raise ValueError('JOIN references unseen front segment')
        identity = self.fence, sample, front, back
        replayed = self._join_identities.get(identity)
        if replayed is not None:
            self.join_replays += 1
            return replayed
        slot = self._join_back_slots.get((self.fence, sample, back))
        if slot is not None and slot.front != front:
            raise ValueError('conflicting JOIN authorization')
        join = Join(sample, front, back, self.fence, self.vocab,
                    record.begin, record.end, state='pending')
        self._join_identities[identity] = join
        self._join_back_slots[(self.fence, sample, back)] = join
        self.joins.append(join)
        return join

    def resolve_joins(self):
        """Finalize every J observation against the admitted fragment stream."""
        by_sample_part = {}
        for row in self.rows:
            by_sample_part.setdefault((row.sample, row.part), []).append(row)
        resolved = []
        for join in self.joins:
            same_scope = self.fingerprints.get((join.fence, join.sample, join.back))
            if same_scope is not None:
                resolved.append(Join(**{**asdict(join), 'state': 'effective', 'reason': None}))
                continue
            elsewhere = by_sample_part.get((join.sample, join.back), [])
            later = [row for row in elsewhere if row.fence != join.fence]
            if not later:
                resolved.append(Join(**{**asdict(join), 'state': 'pending',
                                        'reason': 'successor_not_seen'}))
                continue
            back = min(later, key=lambda row: row.begin)
            reason = self._boundary_reason(join, back.begin)
            resolved.append(Join(**{**asdict(join), 'state': 'broken', 'reason': reason}))
        self.joins = resolved
        return resolved

    def _boundary_reason(self, join, back_begin):
        between = [kind for offset, kind in self.scope_events
                   if join.end < offset <= back_begin]
        for wanted in ('bad_frame', 'vocab', 'fence'):
            if wanted in between:
                return {'bad_frame': 'bad_frame', 'vocab': 'vocabulary_change',
                        'fence': 'fence'}[wanted]
        return 'scope_boundary'

    def export(self):
        return [asdict(row) for row in self.rows]

    def export_joins(self):
        return [asdict(row) for row in self.joins]
