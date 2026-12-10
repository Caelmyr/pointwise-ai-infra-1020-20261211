from .contracts import Batch, Portion


class CutPlan:
    def __init__(self, limit, vocab):
        if not 1 <= limit <= 16384:
            raise ValueError('training length outside supported range')
        self.vocab = vocab
        self.limit = limit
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
        prior = None
        if len(self.ids) + segment.cost > self.limit:
            prior = self.pop()
        position = len(self.ids)
        self.ids.extend(segment.token_ids)
        self.weights.extend(segment.weights)
        self.units.append(Portion(segment.sample, segment.part, segment.fence, position,
                                  len(self.ids), segment.begin, segment.end))
        return prior

    def pop(self):
        if not self.units:
            return None
        count = self.limit - len(self.ids)
        value = Batch(self.vocab.name, self.stamp, self.batch_count,
                      tuple(self.ids + [self.vocab.padding] * count), tuple(self.weights + [0] * count),
                      tuple(part.low for part in self.units), tuple(self.units))
        self.batch_count += 1
        self.ids.clear()
        self.weights.clear()
        self.units.clear()
        return value
