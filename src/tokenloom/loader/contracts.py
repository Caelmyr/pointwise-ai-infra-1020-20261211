from dataclasses import dataclass

from ..fragments.contracts import label


@dataclass(frozen=True)
class Step:
    training: str
    number: int

    def __post_init__(self):
        label(self.training)
        if type(self.number) is not int or not 0 <= self.number < 2**31:
            raise ValueError('invalid trainer step')

    def key(self):
        return self.training, self.number


@dataclass(frozen=True)
class Issued:
    attempt: int
    payload: dict
    state: str

    def document(self):
        return {'attempt': self.attempt, 'payload': self.payload, 'state': self.state}
