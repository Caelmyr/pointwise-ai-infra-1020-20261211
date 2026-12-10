from dataclasses import asdict, dataclass
from hashlib import sha256
import json


def packed_hash(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class Portion:
    sample: str
    part: int
    fence: int
    low: int
    high: int
    begin: int
    end: int
    reset: bool = True
    join_front: tuple[str, int] | None = None

    def __post_init__(self):
        if self.join_front is not None and not isinstance(self.join_front, tuple):
            object.__setattr__(self, 'join_front', tuple(self.join_front))
        if self.low < 0 or self.high <= self.low or self.begin < 0 or self.end <= self.begin:
            raise ValueError('invalid token or source interval')
        if self.reset != (self.join_front is None):
            raise ValueError('a joined continuation must suppress its reset and name its front')


@dataclass(frozen=True)
class Batch:
    vocab: str
    stamp: str
    sequence: int
    ids: tuple[int, ...]
    mask: tuple[int, ...]
    resets: tuple[int, ...]
    portions: tuple[Portion, ...]

    def __post_init__(self):
        if not self.ids or len(self.ids) != len(self.mask) or not self.portions or self.sequence < 0:
            raise ValueError('invalid training batch')
        expected_resets = tuple(part.low for part in self.portions if part.reset)
        if self.resets != expected_resets:
            raise ValueError('loss contexts do not match sample resets')
        if not self.portions[0].reset or self.resets[0] != 0:
            raise ValueError('graph must reset at its first token')
        expected = 0
        for portion in self.portions:
            if portion.low != expected or portion.high > len(self.ids):
                raise ValueError('invalid packed token span')
            expected = portion.high
        if any(value not in (0, 1) for value in self.mask[:expected]) or any(self.mask[expected:]):
            raise ValueError('invalid or supervised padding mask')

    def join_contexts(self):
        by_identity = {(part.sample, part.part): part for part in self.portions}
        edges = []
        for portion in self.portions:
            if portion.join_front is None:
                continue
            front = by_identity.get(portion.join_front)
            edges.append({
                'sample': portion.sample,
                'part': portion.part,
                'low': portion.low,
                'high': portion.high,
                'begin': portion.begin,
                'end': portion.end,
                'front_sample': portion.join_front[0],
                'front_part': portion.join_front[1],
                'front_low': front.low if front is not None else None,
                'front_high': front.high if front is not None else None,
                'front_source': [front.begin, front.end] if front is not None else None,
            })
        return edges

    def document(self):
        data = asdict(self)
        return {**data, 'targets': sum(self.mask), 'occupied': self.portions[-1].high,
                'width': len(self.ids), 'join_contexts': self.join_contexts(),
                'digest': packed_hash(data)}
