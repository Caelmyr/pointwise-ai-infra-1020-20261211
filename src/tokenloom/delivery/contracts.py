from dataclasses import dataclass, field


@dataclass(frozen=True)
class GraphSlot:
    """One pre-compiled training graph candidate.

    ``ready_ms`` is the deterministic scheduling input: simulated preparation
    time relative to the start of this fetch round.  It is never measured from
    a wall clock in tests or in the CLI path.
    """

    slot_id: str
    corpus: str
    sequence: int
    ready_ms: float
    warm: bool = True
    label: str = ''

    def __post_init__(self):
        if self.sequence < 0 or self.ready_ms < 0:
            raise ValueError('invalid graph slot')


@dataclass(frozen=True)
class DeliverySchedule:
    deadline_ms: float = 5.0
    strategy: str = 'warm_first'
    warm: GraphSlot | None = None
    cold: GraphSlot | None = None
    notes: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.deadline_ms <= 0:
            raise ValueError('warm deadline must be positive')
        if self.strategy not in ('warm_first', 'cold_wait'):
            raise ValueError('unknown delivery strategy')
        if self.warm is None and self.cold is None:
            raise ValueError('delivery schedule needs at least one graph slot')

    def slots(self):
        return [slot for slot in (self.warm, self.cold) if slot is not None]


class VirtualClock:
    """Deterministic simulated clock for scheduling checks."""

    def __init__(self, now_ms=0.0):
        self.now_ms = float(now_ms)

    def advance(self, milliseconds):
        if milliseconds < 0:
            raise ValueError('clock cannot move backwards')
        self.now_ms += float(milliseconds)
        return self.now_ms
