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

    def __post_init__(self):
        if self.low < 0 or self.high <= self.low or self.begin < 0 or self.end <= self.begin:
            raise ValueError('invalid token or source interval')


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
        if self.resets != tuple(part.low for part in self.portions):
            raise ValueError('loss contexts do not match sample resets')
        expected = 0
        for portion in self.portions:
            if portion.low != expected or portion.high > len(self.ids):
                raise ValueError('invalid packed token span')
            expected = portion.high
        if any(value not in (0, 1) for value in self.mask[:expected]) or any(self.mask[expected:]):
            raise ValueError('invalid or supervised padding mask')

    def document(self):
        data = asdict(self)
        return {**data, 'targets': sum(self.mask), 'occupied': self.portions[-1].high,
                'width': len(self.ids), 'digest': packed_hash(data)}
