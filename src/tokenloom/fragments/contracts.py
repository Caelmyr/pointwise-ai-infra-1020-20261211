from dataclasses import dataclass
import re

_NAME = re.compile(r'[A-Za-z][A-Za-z0-9._-]{0,49}\Z')


def label(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError('invalid sample or vocab label')
    return value


def integer(value, cap):
    if not value or not value.isascii() or not value.isdecimal() or len(value) > len(str(cap)):
        raise ValueError('invalid decimal field')
    integer_value = int(value)
    if integer_value > cap:
        raise ValueError('numeric field exceeds cap')
    return integer_value


@dataclass(frozen=True)
class Segment:
    sample: str
    part: int
    gloss: str
    token_ids: tuple[int, ...]
    weights: tuple[int, ...]
    vocab: str
    fence: int
    begin: int
    end: int

    def __post_init__(self):
        label(self.sample)
        label(self.vocab)
        if self.part < 0 or self.fence < 0 or self.begin < 0 or self.end <= self.begin:
            raise ValueError('bad sample dimensions')
        if not self.token_ids or len(self.weights) != len(self.token_ids):
            raise ValueError('tokens and mask length differ')
        if any(value not in (0, 1) for value in self.weights) or min(self.token_ids) < 0:
            raise ValueError('invalid loss mask or token id')

    @classmethod
    def from_doc(cls, doc):
        return cls(**{**doc, 'token_ids': tuple(doc['token_ids']), 'weights': tuple(doc['weights'])})

    @property
    def cost(self):
        return len(self.token_ids)


@dataclass(frozen=True)
class Join:
    """A ``J`` record authorization linking an already seen front part to a back part.

    The record itself only authorizes a connection; the edge is effective once the
    named back segment is admitted in the same vocabulary scope and fence.
    """

    sample: str
    front: int
    back: int
    fence: int
    vocab: str
    begin: int
    end: int
    state: str = 'pending'
    reason: str | None = None

    def __post_init__(self):
        label(self.sample)
        label(self.vocab)
        if self.front < 0 or self.back <= self.front or self.fence < 0:
            raise ValueError('bad join endpoints')
        if self.begin < 0 or self.end <= self.begin:
            raise ValueError('invalid join wire range')
        if self.state not in ('pending', 'effective', 'broken'):
            raise ValueError('invalid join state')

    def key(self):
        return self.fence, self.sample, self.back

    def edge(self):
        return (self.fence, self.sample, self.front), (self.fence, self.sample, self.back)
