# From irregular bytes to training consumption

The codec scans reserved bytes with quote state and a fixed record budget before reading UTF-8. It handles escape bytes and offsets independently of `read()` boundaries. Fragment collection distinguishes absent vocab state, bad segment metadata and conflicting replays. A new fence scopes fragment IDs even when input comes from the same document ID.

The vocabulary module checks token ranges and quantifies held-out IDs before packing. Fixed-width training graphs require exact token, mask and reset vectors. The packer keeps parallel vectors in sync, leaves remaining graph slots masked and attributes baked-in positions to their raw source spans. The corpus repository stores a checked JSON manifest in SQLite under the active dataset name.

The loader is an independent consumer with an immediate transaction on its step journal. It can read a receipt even after the source corpus is replaced. Cancellation increments the attempt when another pack is acquired. `run-audit` reports targets counted by consumed receipts. Performance diagnostics measure across framing, validation and compilation, and replay diagnostics perturb both clean and malformed input.
