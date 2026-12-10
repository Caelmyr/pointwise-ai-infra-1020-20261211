from dataclasses import dataclass
from enum import Enum

END = 30
QUOTE = 16
_QUOTED = {END ^ 32, QUOTE ^ 32}


class Flag(Enum):
    SAMPLE = 'S'
    VOCAB = 'V'
    FENCE = 'F'
    JOIN = 'J'


@dataclass(frozen=True)
class Record:
    head: Flag
    fields: tuple[str, ...]
    begin: int
    end: int

    def __post_init__(self):
        if self.begin < 0 or self.end <= self.begin:
            raise ValueError('invalid wire range')

    def converted(self, size):
        if len(self.fields) != size:
            raise ValueError(f'{self.head.value} fields must number {size}')
        return self.fields


@dataclass(frozen=True)
class Damage:
    begin: int
    end: int
    code: str

    @property
    def total_bytes(self):
        return self.end - self.begin
