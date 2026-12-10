from dataclasses import dataclass
from hashlib import sha256
import json

from ..fragments.contracts import label


@dataclass(frozen=True)
class Vocab:
    name: str
    ceiling: int
    padding: int
    forbidden: tuple[int, ...] = ()

    def __post_init__(self):
        label(self.name)
        if type(self.ceiling) is not int or not 2 <= self.ceiling <= 2**24:
            raise ValueError('invalid vocabulary size')
        if type(self.padding) is not int or not 0 <= self.padding < self.ceiling:
            raise ValueError('invalid padding id')
        if tuple(sorted(set(self.forbidden))) != self.forbidden:
            raise ValueError('excluded vocabulary IDs need canonical order')
        if any(type(n) is not int or not 0 <= n < self.ceiling for n in self.forbidden):
            raise ValueError('excluded vocabulary id outside range')

    @classmethod
    def from_document(cls, value):
        name = value['name']
        return cls(name, value['ceiling'], value['padding'], tuple(value.get('forbidden', ())))

    def signature(self):
        token = json.dumps((self.name, self.ceiling, self.padding, self.forbidden), separators=(',', ':'))
        return sha256(token.encode()).hexdigest()
