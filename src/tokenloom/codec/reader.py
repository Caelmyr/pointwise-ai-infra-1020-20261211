from .contracts import Damage, END, Flag, QUOTE, Record


class QuotedStream:
    def __init__(self, limit):
        if not 1 <= limit <= 2**20:
            raise ValueError('invalid body limit')
        self.limit = limit
        self.position = 0
        self.origin = 0
        self.pending = bytearray()
        self.quote = False
        self.fault = None
        self.done = False
        self.high_water = 0

    def feed(self, data):
        if self.done:
            raise ValueError('input already terminated')
        for byte in data:
            self.position += 1
            if self.quote:
                self.quote = False
                if byte == (END ^ 32) or byte == (QUOTE ^ 32):
                    self._consume(byte ^ 32)
                    continue
                self._damage('bad_escape')
                if byte != END:
                    continue
            elif byte == QUOTE:
                self.quote = True
                continue
            elif byte != END:
                self._consume(byte)
                continue
            yield self._decode()
            self.origin = self.position
            self.pending.clear()
            self.fault = None

    def _damage(self, code):
        if self.fault is None:
            self.fault = code
            self.pending.clear()

    def _consume(self, decoded):
        if self.fault is not None:
            return
        if len(self.pending) == self.limit:
            self._damage('oversize')
        else:
            self.pending.append(decoded)
            self.high_water = max(self.high_water, len(self.pending))

    def _decode(self):
        if self.fault:
            return Damage(self.origin, self.position, self.fault)
        try:
            tag, *fields = self.pending.decode('utf-8').split('\t')
        except UnicodeDecodeError:
            return Damage(self.origin, self.position, 'utf8')
        try:
            return Record(Flag(tag), tuple(fields), self.origin, self.position)
        except ValueError:
            return Damage(self.origin, self.position, 'flag')

    def finish(self):
        self.done = True
        if self.origin < self.position:
            result = Damage(self.origin, self.position, 'tail_escape' if self.quote else 'truncated')
            self.origin = self.position
            self.pending.clear()
            return result
        return None
