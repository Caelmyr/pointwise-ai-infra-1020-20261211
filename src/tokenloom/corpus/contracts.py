from dataclasses import dataclass
import json
from typing import Any

from ..fragments.contracts import label
from ..packing.contracts import packed_hash


@dataclass(frozen=True)
class Capture:
    name: str
    width: int
    vocab_stamp: str
    report: dict[str, Any]

    def __post_init__(self):
        label(self.name)
        if not 1 <= self.width <= 16384:
            raise ValueError('invalid graph width')
        if len(self.vocab_stamp) != 64 or self.report['vocabulary']['stamp'] != self.vocab_stamp:
            raise ValueError('vocab signature mismatch')
        if any(batch['width'] != self.width or batch['stamp'] != self.vocab_stamp
               for batch in self.report['batches']):
            raise ValueError('inconsistent graph width or vocab in corpus')

    def envelope(self):
        key = {'name': self.name, 'width': self.width, 'vocab_stamp': self.vocab_stamp, 'report': self.report}
        return {'digest': packed_hash(key), **key}

    @classmethod
    def from_bytes(cls, data):
        value = json.loads(data)
        found = value.pop('digest')
        if found != packed_hash(value):
            raise ValueError('corpus checksum mismatch')
        return cls(**value)
