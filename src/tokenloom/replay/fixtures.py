from random import Random

from ..codec.service import encode


def generated(settings):
    yield encode('V', settings.vocab)
    for sample in range(settings.count):
        for part, length in enumerate(settings.counts()):
            ids = [2 + (index + sample + part) % 511 for index in range(length)]
            mask = '0' + '1' * (length - 1) if length > 1 else '1'
            yield encode('S', f'doc{sample}', part, ','.join(map(str, ids)), mask, '词片\x1e连续\x10')
        if sample % 11 == 0:
            yield encode('F')


def chunked(payload, maximum, seed):
    if maximum < 1:
        raise ValueError('invalid chunk width')
    random = Random(seed)
    cursor = 0
    while cursor < len(payload):
        next_cursor = cursor + random.randint(1, maximum)
        yield payload[cursor:next_cursor]
        cursor = next_cursor


def ordinary():
    yield encode('V', 'train')
    yield encode('S', 'head', 0, '2,3,4,5', '0011', '前文\x1eJOIN(head,0,1)')
    yield encode('S', 'tail', 0, '6,7', '11', '下一短段')


def v2_sample(boundary):
    if boundary not in (b'J\thead\t0\t1\x1e', b'F\x1e'):
        raise ValueError('invalid example boundary')
    yield encode('V', 'train')
    yield encode('S', 'head', 0, '2,3', '00', '前文\x1eJOIN(head,0,1)')
    yield boundary
    yield encode('S', 'head', 1, '4,5', '11', '目标')
    yield encode('S', 'tail', 0, '6,7', '11', '下一短段')
