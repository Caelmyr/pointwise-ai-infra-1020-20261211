from tokenloom.codec.service import encode
from tokenloom.fragments.contracts import Segment
from tokenloom.lexicon.service import DEFAULTS
from tokenloom.replay.fixtures import ordinary


def fragment(sample='row', part=0, tokens=(2, 9), mask=(0, 1), *, fence=1, vocab='train', begin=5):
    return Segment(sample, part, '语料', tokens, mask, vocab, fence, begin, begin + 4)


def sentence(name, values, mask, *, part=0, gloss='句子'):
    return encode('S', name, part, ','.join(map(str, values)), mask, gloss)


def prefix(*rows, vocab='train'):
    return b''.join((encode('V', vocab), *rows))


def full():
    return b''.join(ordinary())
