# Tokenizer stream and trainer contract

An unescaped `0x1E` terminates a record. `0x10` announces an escaped special byte. Codes `0x3E` and `0x30` decode to `0x1E` and `0x10`. Delimiter detection happens before decoding tab-separated UTF-8 fields. A record's reported begin and end are half-open original byte offsets including terminator. Bad wire records can hide a vocabulary change, so a `V` is required before accepting further samples. The default maximum decoded record body is 65536 bytes.

`V` selects a vocabulary name and advances the scope. `F` marks a fence with no fields. `S` contains sample ID, decimal part, comma-separated token IDs, a string of 0/1 loss weights and one final gloss field. Selected vocabulary and fence are attached to a sample. Same scope, sample and part can retransmit identical content. Padding is never supervised. The packer resets attention at every admitted fragment unless a live `J` edge joins a continuation to its prefix, and pads each graph to the chosen exact width. `joined.tokens` includes a tokenizer JOIN record from the newer driver. `reset.tokens` includes the corresponding fence example.

## JOIN records (`J`)

`J` is a record with exactly three fields: sample name, front part number and back part number (`J\thead\t0\t1<0x1E>`). A `J` is an authorization rather than a supervised fragment:

- It may only name a front `S` segment already accepted in the current scope (same fence number and same vocabulary name). A `J` referencing an unseen front is a fault and yields no authorization.
- The edge becomes effective only when the named back segment is admitted in that same scope. Before the successor appears the `J` stays `pending` and creates no connectivity evidence; it never changes resets or supervision counts.
- A fence (`F`), a vocabulary generation change (`V`), or a bad wire frame (quarantine reopens the scope) between the `J` and its back segment breaks the authorization (`broken` with reason `fence`, `vocabulary_change` or `bad_frame`). The back fragment keeps its own attention reset.
- Identical `J` retransmissions in one scope are replays (`join_replays`) and add no second edge. A different authorization for the same back slot (for example another front part) is a `conflicting JOIN authorization` fault; the first confirmed authorization is retained and is never silently replaced. Conflicting `S` replays with the same scope/sample/part likewise keep the originally confirmed record.
- Chunk boundaries may fall inside escape sequences, tab fields, decimal fields or a UTF-8 half character. Compilation is byte-cut independent: whole-block, byte-at-a-time and arbitrary chunked feeds produce identical reports and graph digests.
- JOIN-looking text carried inside an escaped gloss/payload (the examples contain `前文<0x10 0x3E>JOIN(head,0,1)` as an `S` gloss) is payload and creates no connection.
- An effective JOIN places the back fragment immediately after its front prefix in one graph and suppresses the reset at the back portion start. For `joined.tokens` at width 4 the head graph is ids `[2,3,4,5]`, mask `[0,0,1,1]`, `resets [0]`; at width 6 the full graph is `[2,3,4,5,6,7]`, mask `[0,0,1,1,1,1]`, `resets [0,4]`. For `reset.tokens` the fence separates the two `head` pieces and no live `J` exists, so width 4 keeps `resets [0,2]`.
- Batch documents carry per-portion `reset` and `join_front`, plus `join_contexts` with every realized edge, both half-open source spans and token positions. `python3 -m tokenloom joins CORPUS` reports wire `J` states and the fragments sharing a previous segment's context inside each graph.

## One-step graph handoff

A trainer fetch receives exactly one graph. `DeliveryBroker` evaluates named `GraphSlot` candidates whose readiness times are deterministic scheduling inputs (`ready_ms`) against a warm deadline (`deadline_ms`, default 5 ms):

- `warm_first` (default): deliver the warmed width-4 graph for `joined.tokens` sequence 0 — the joined `head` pair, width 4, two supervised targets, ready at 1 ms within the 5 ms window (`warm_window: hit`). Fragments outside that graph (the independent `tail` pair) appear in `deferred_fragments` with the next stored sequence carrying them (`join4` sequence 1). The width-6 graph with all four targets is evaluated at 20 ms and recorded under `cold_missed_window` (missed by 15 ms) but is not delivered.
- `cold_wait`: deliver the width-6 graph with all four targets in the same step and record `warm_window: missed`.

The handoff and the persisted step receipt expose graph width, readiness/elapsed/deadline state, warm-window outcome, exact ids/mask/resets/digest, effective targets, delivered fragments with source spans and deferred fragments. No wall-clock sleep is used; `VirtualClock` supports simulated time. CLI: `python3 -m tokenloom deliver TRAINING NUMBER WARM_CORPUS WARM_SEQ COLD_CORPUS COLD_SEQ [--deadline-ms 5] [--warm-ready-ms 1] [--cold-ready-ms 20] [--strategy warm_first|cold_wait]`. HTTP: `POST /deliver` with the same query keys.

## Bound confirmations and cancellation re-claim

Each issued attempt stores a grant binding `(training, step number, attempt, opaque token, vocabulary SHA-256 fingerprint, batch digest)`. The journal keeps one current step row per `(training, number)` plus an append-only `confirmations` ledger and per-attempt grants.

- `POST /commit` without binding parameters keeps the legacy consume transition (`python3 -m tokenloom consume TRAINING NUMBER`). The binding-aware path is `python3 -m tokenloom commit TRAINING NUMBER --token TOKEN --attempt ATT [--stamp VOCAB_SHA] [--digest BATCH_DIGEST]` (HTTP `POST /commit` with `token/attempt/stamp/digest`).
- A confirmation is accepted only when its grant matches the current attempt and the vocabulary fingerprint and batch digest of the graph actually issued. Acceptance moves that exact attempt to `consumed`; `run-audit` counts targets only from consumed receipts.
- A confirmation arriving for a cancelled attempt is parked as `deferred`. Re-issuing the same step number opens a new attempt and atomically flushes deferred confirmations to `rejected_stale`; the old confirmation can never complete the replacement package or occupy its confirmation slot. A late confirmation bound to an older attempt against a newer one is also `rejected_stale`.
- Confirming the new attempt completes it for real; repeating the same bound delivery returns the same outcome and identical step receipt (`repeat_delivery`) without counting supervision twice.
- `python3 -m tokenloom confirmations TRAINING NUMBER` / `GET /confirmations` reads grants and the ledger. `cancel` then `issue`/`deliver` permits another attempt under the same step number.

`POST /corpus?name=NAME&width=6` ingests a binary tokenizer dump with default vocabulary. `GET /corpus?name=NAME` reads its report. `POST /step?training=TRAIN&number=STEP&corpus=NAME&sequence=SEQ` issues one packed batch. `GET /step?training=TRAIN&number=STEP` reads its state. `POST /commit` and `POST /cancel` use the same step query. Step receipts contain the entire delivered batch and its source corpus digest.
