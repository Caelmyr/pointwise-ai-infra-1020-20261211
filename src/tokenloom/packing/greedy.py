from .contracts import Batch, Portion


class CutPlan:
    def __init__(self, limit, vocab, links=None):
        if not 1 <= limit <= 16384:
            raise ValueError('training length outside supported range')
        self.vocab = vocab
        self.limit = limit
        self.links = links or {}
        self.ids = []
        self.weights = []
        self.units = []
        self.batch_count = 0
        self.rejected = []
        self.stamp = vocab.signature()

    def push(self, segment):
        if segment.cost > self.limit:
            self.rejected.append({'sample': segment.sample, 'part': segment.part,
                                  'cost': segment.cost, 'reason': 'length_exceeds_graph'})
            return None
        identity = segment.fence, segment.sample, segment.part
        front_key = self.links.get(identity)
        # A JOIN only merges contexts when its named front is in this same
        # graph plan; an earlier overflow may already have sealed the front.
        front_in_plan = front_key is not None and any(
            (unit.fence, unit.sample, unit.part) == front_key for unit in self.units)
        connected = front_in_plan
        prior = None
        if len(self.ids) + segment.cost > self.limit:
            prior = self.pop()
        position = len(self.ids)
        # An overflow boundary starts a fresh graph: even a JOIN continuation
        # must reset at the first token of the new graph.
        unit_reset = not connected or prior is not None
        join_front = None if unit_reset else (front_key[1], front_key[2])
        self.ids.extend(segment.token_ids)
        self.weights.extend(segment.weights)
        self.units.append(Portion(segment.sample, segment.part, segment.fence, position,
                                  len(self.ids), segment.begin, segment.end,
                                  reset=unit_reset, join_front=join_front))
        return prior

    def pop(self):
        if not self.units:
            return None
        count = self.limit - len(self.ids)
        value = Batch(self.vocab.name, self.stamp, self.batch_count,
                      tuple(self.ids + [self.vocab.padding] * count), tuple(self.weights + [0] * count),
                      tuple(part.low for part in self.units if part.reset), tuple(self.units))
        self.batch_count += 1
        self.ids.clear()
        self.weights.clear()
        self.units.clear()
        return value
