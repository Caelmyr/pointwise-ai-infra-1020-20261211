from dataclasses import dataclass


@dataclass(frozen=True)
class Series:
    count: int
    width: int
    parts: int = 2
    vocab: str = 'train'

    def __post_init__(self):
        if not 1 <= self.count <= 20000:
            raise ValueError('series size outside corpus limit')
        if not 1 <= self.parts <= 32 or not self.parts <= self.width <= 256:
            raise ValueError('invalid fixture training width')

    def counts(self):
        head, tail = divmod(self.width, self.parts)
        return [head + (index < tail) for index in range(self.parts)]
