from unittest import TestCase

from tokenloom.codec.contracts import END, QUOTE, Flag
from tokenloom.codec.reader import QuotedStream
from tokenloom.codec.service import audit_wire, encode, peek, records


class TestCodec(TestCase):
    def test_escaped_byte_keeps_utf8_records_intact(self):
        label = '句子\x1eJOIN(head,0,1)\x10🌊'
        raw = encode('S', 'example', 0, '2,3', '11', label)
        self.assertEqual(raw.count(bytes([END])), 1)
        for cut in range(len(raw)):
            with self.subTest(cut=cut):
                [row] = records((raw[:cut], b'', raw[cut:]))
                self.assertEqual(row.head, Flag.SAMPLE)
                self.assertEqual(row.fields[-1], label)
                self.assertEqual(row.begin, 0)
                self.assertEqual(row.end, len(raw))

    def test_bad_escape_before_end_drains_one_frame(self):
        bad = b'V\ttrain' + bytes((QUOTE, END))
        good = encode('V', 'right')
        result = list(records([bad[:7], bad[7:], good]))
        self.assertEqual([event.begin for event in result], [0, len(bad)])
        self.assertEqual([event.end for event in result], [len(bad), len(bad + good)])
        self.assertEqual(result[0].code, 'bad_escape')
        self.assertEqual(result[1].fields, ('right',))

    def test_decoded_buffer_has_explicit_bound(self):
        parser = QuotedStream(4)
        self.assertEqual(list(parser.feed(b'aaba')), [])
        self.assertEqual(parser.high_water, 4)
        self.assertEqual(list(parser.feed(b'x' * 8192)), [])
        self.assertEqual(parser.high_water, 4)
        [fault, fence] = parser.feed(bytes([END]) + encode('F'))
        self.assertEqual(fault.code, 'oversize')
        self.assertEqual(fault.total_bytes, 8197)
        self.assertEqual(fence.head, Flag.FENCE)
        self.assertIsNone(parser.finish())

    def test_terminal_quote_and_plain_tail_differ(self):
        opening = encode('V', 'train')
        tail = b'S\tname'
        a = list(records([opening, tail, bytes([QUOTE])]))[-1]
        b = list(records([opening, tail]))[-1]
        self.assertEqual(a.code, 'tail_escape')
        self.assertEqual(b.code, 'truncated')
        self.assertEqual(a.begin, b.begin)
        self.assertEqual(a.end - b.end, 1)

    def test_peek_reports_unambiguous_offsets(self):
        a = encode('V', 'train')
        b = encode('F')
        c = encode('S', 'x', 0, '2', '1', '节')
        summary = peek([a + b[:1], b[1:] + c], start=1, stop=len(a + b))
        self.assertEqual(summary['hits'], 2)
        self.assertEqual([e['head'] for e in summary['records']], ['V', 'F'])
        self.assertEqual([e['contained'] for e in summary['records']], [False, True])
        self.assertEqual(summary['records'][1]['end'], len(a + b))

    def test_audit_distinguishes_utf8_and_unknown_tag(self):
        data = b'V\t' + bytes((255, END)) + b'X' + bytes((END,)) + encode('F')
        result = audit_wire([data[:3], data[3:]])
        self.assertEqual(result['wire_faults'], {'utf8': 1, 'flag': 1})
        self.assertEqual(result['tags'], {'F': 1})
        self.assertEqual(result['bytes'], len(data))
