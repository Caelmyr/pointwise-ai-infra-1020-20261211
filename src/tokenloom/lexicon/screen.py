from collections import Counter


class Screening:
    def __init__(self, vocab):
        self.vocab = vocab
        self.forbidden = frozenset(vocab.forbidden)
        self.examples = []
        self.issues = Counter()
        self.slots = 0
        self.targets = 0

    def fault(self, row):
        if row.vocab != self.vocab.name:
            return 'vocab_name'
        for ident, weight in zip(row.token_ids, row.weights):
            if ident >= self.vocab.ceiling:
                return 'token_beyond_vocab'
            if ident in self.forbidden:
                return 'excluded_token'
            if ident == self.vocab.padding and weight:
                return 'supervised_padding'
        return None

    def admit(self, row):
        reason = self.fault(row)
        if reason is not None:
            self.issues[reason] += 1
            if len(self.examples) < 24:
                self.examples.append({'sample': row.sample, 'part': row.part, 'begin': row.begin, 'reason': reason})
            return False
        self.slots += row.cost
        self.targets += sum(row.weights)
        return True

    def stats(self):
        return {'vocab': self.vocab.name, 'stamp': self.vocab.signature(),
                'slots': self.slots, 'targets': self.targets, 'issues': dict(self.issues),
                'examples': self.examples}

    def classify_tokens(self, row):
        for index, (token, weight) in enumerate(zip(row.token_ids, row.weights)):
            if row.vocab != self.vocab.name:
                code = 'different_vocabulary'
            elif token >= self.vocab.ceiling:
                code = 'outside_range'
            elif token in self.forbidden:
                code = 'forbidden'
            elif token == self.vocab.padding:
                code = 'padding_conflict' if weight else 'padding_context'
            else:
                code = 'supervised' if weight else 'context'
            yield {'index': index, 'token': token, 'mask': weight, 'state': code}
