# TokenLoom

## Local Python 3.11

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m tokenloom demo
PYTHONPATH=src python3 -m tokenloom bench --count 1000
PYTHONPATH=src python3 -m tokenloom fuzz --times 10
```

## Training job workflow (ordinary corpus, no JOIN)

TokenLoom receives tokenizer dumps and packs token IDs with their loss masks and attention resets. The loader issues one packed batch per training step and stores receipts.

```sh
export PYTHONPATH=src
python3 -m tokenloom --root /tmp/loom-normal ingest may examples/normal.tokens --width 6 --chunk 1
python3 -m tokenloom --root /tmp/loom-normal report may
python3 -m tokenloom --root /tmp/loom-normal issue train 7 may 0
python3 -m tokenloom --root /tmp/loom-normal consume train 7
python3 -m tokenloom --root /tmp/loom-normal step train 7
python3 -m tokenloom --root /tmp/loom-normal run-audit train
```

With `examples/normal.tokens` the single width-6 graph is `ids [2,3,4,5,6,7]`, `mask [0,0,1,1,1,1]`, `resets [0,4]` and carries 4 supervised targets. The gloss contains an escaped `JOIN(head,0,1)` look-alike (`0x10 0x3e`), which is payload and never creates a connection.

`--root DIR` is a global option and must precede the verb (`python3 -m tokenloom --root DIR report may`). `GET /routes` lists endpoints when running `serve`.

## JOIN streaming fragments

`examples/joined.tokens` splits `head` into part 0 (`2,3`, mask `00`) and part 1 (`4,5`, mask `11`) and carries a live `J\thead\t0\t1` record between them; `examples/reset.tokens` places an `F` fence between the two pieces and has no live `J`. Ingest both at the warm width and inspect the realized context edges:

```sh
cd /path/to/TokenLoom
export PYTHONPATH=src
ROOT=/tmp/loom-join
python3 -m tokenloom --root $ROOT ingest join4 examples/joined.tokens --width 4 --chunk 1
python3 -m tokenloom --root $ROOT ingest fence examples/reset.tokens --width 4 --chunk 1
python3 -m tokenloom --root $ROOT joins join4
python3 -m tokenloom --root $ROOT joins fence
```

For `join4` sequence 0 the effective JOIN yields `ids [2,3,4,5]`, `mask [0,0,1,1]`, `resets [0]` (the back fragment at position 2 does not reset) and `join_contexts` naming `head` part 1 sharing part 0's source span `[8,47)` with its own `[58,81)`. Sequence 1 is the independent `tail` graph `[6,7,0,0]` with 2 targets. For `fence` the same tokens keep `resets [0,2]` and no join context.

Byte-cut independence is covered by `tests/test_joins.py`: whole block, every two-block cut (including cuts inside the `0x10 0x3e` escape and inside UTF-8 half characters), byte-at-a-time feeds and randomized chunking all compile to identical reports and digests for `joined`, `reset` and `normal`, plus bad-escape, `J` replay, fragment replay and conflict regressions.

## One-step graph handoff with the warm 5 ms window

The scenario uses two compiled graphs of the same JOIN stream: the pre-warmed width-4 `join4` sequence 0 (the joined `head`, 2 targets, deterministic ready input `1 ms`) and the cold width-6 `join6` sequence 0 (all four targets, ready input `20 ms`). Readiness times are scheduling inputs — no real sleeping.

```sh
python3 -m tokenloom --root $ROOT ingest join6 examples/joined.tokens --width 6 --chunk 1
python3 -m tokenloom --root $ROOT deliver train 7 join4 0 join6 0
```

The default `warm_first` policy returns exactly one graph for step 7:

- `delivery.warm_window = "hit"`, selected `join4#0` width 4, `ready_ms=1`, `deadline_ms=5`;
- `delivery.graph` carries the exact ids/mask/resets/digest, `effective_targets=2` and the JOIN contexts;
- `delivery.deferred_fragments` lists `tail` part 0 (2 targets, source `[81,110)`) with `next = {corpus: join4, sequence: 1, width: 4}` for the next step;
- `delivery.cold_missed_window` records the width-6 graph at 20 ms missing the 5 ms window by 15 ms.

The same document is persisted on the step, so `python3 -m tokenloom --root $ROOT step train 7` reads graph width, readiness state, targets and deferred fragments along the normal entry. Deliver the deferred tail on the next step with the ordinary flow:

```sh
python3 -m tokenloom --root $ROOT issue train 8 join4 1
python3 -m tokenloom --root $ROOT consume train 8
python3 -m tokenloom --root $ROOT run-audit train   # applied_targets: 4 (head 2 + tail 2)
```

The alternative policy delivers all targets in the same step and records the missed warm window:

```sh
python3 -m tokenloom --root $ROOT deliver train 9 join4 0 join6 0 --strategy cold_wait
# selected join6#0 width 6, targets 4, resets [0,4], warm_window "missed", deferred []
```

The HTTP equivalent is `POST /deliver?training=train&number=7&warm_corpus=join4&warm_sequence=0&cold_corpus=join6&cold_sequence=0` (optional `deadline_ms`, `warm_ready_ms`, `cold_ready_ms`, `strategy`, `expect`).

## Cancel, re-claim and bound confirmation

Every issued attempt carries a `grant` binding the step, attempt, token, vocabulary fingerprint and batch digest. The binding-aware `commit` completes only the matching current attempt; a confirmation for a cancelled attempt is deferred and is flushed as `rejected_stale` when the same step number is re-issued, so the old confirmation can never train the new package.

```sh
# T1 is the grant token of the first (warm head) attempt
T1=$(python3 -m tokenloom --root $ROOT step train 7 \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["grant"]["token"])')
python3 -m tokenloom --root $ROOT cancel train 7
python3 -m tokenloom --root $ROOT commit train 7 --token "$T1" --attempt 1
# -> {"confirmation": {"outcome": "deferred", ...}}

# Re-claim the same step number: attempt 2; the deferred C1 is rejected at flush
python3 -m tokenloom --root $ROOT deliver train 7 join4 0 join6 0 > $ROOT/handoff2.json
T2=$(python3 -c 'import json; print(json.load(open("'"$ROOT"'/handoff2.json"))["step"]["grant"]["token"])')
python3 -m tokenloom --root $ROOT commit train 7 --token "$T2" --attempt 2   # accepted
python3 -m tokenloom --root $ROOT commit train 7 --token "$T2" --attempt 2   # repeat_delivery, same receipt
python3 -m tokenloom --root $ROOT confirmations train 7
# grants attempts [1, 2]; ledger outcomes ["rejected_stale", "accepted"]
python3 -m tokenloom --root $ROOT step train 7
```

`commit` also accepts `--stamp` (trainer vocabulary SHA-256) and `--digest` (batch digest); a mismatch is a 422-style CLI error and never mutates the step. The legacy `consume` verb and `POST /commit` without binding parameters keep the original immediate-completion flow used by the ordinary batch above. `tests/test_delivery.py` covers warm/cold selection, determinism, the deferred-stale boundary, a changed replacement package, identity mismatch and the CLI flow.

A single script runs the whole JOIN + boundary verification in a fresh state directory:

```sh
bash scripts/join_handoff_demo.sh /tmp/tokenloom-join-demo
```

## HTTP service and Docker

```sh
python3 -m tokenloom serve --host 127.0.0.1 --port 8080
docker compose up --build   # publishes 127.0.0.1:21302 -> container 8080, state in /state
```

Endpoints: `GET /healthz`, `GET /routes`, `POST /corpus`, `GET /corpus`, `POST /step`, `GET /step`, `POST /commit` (legacy or bound), `POST /cancel`, `POST /deliver`, `GET /confirmations`.

Other diagnostics: `report`, `trace CORPUS SAMPLE`, `wire INPUT --chunk N`, `wire-audit`, `fragment-gaps CORPUS SAMPLE`, `token-detail`, `loss-window`, `validate`, `compare`, `token-histogram`, `vocab`, `vocab-diff`, `check-vocab-change`, `receipt-source`, `steps TRAINING`, `run-audit TRAINING`, `probe-graphs WARM COLD`, `cut-grid STRIDE`, `byte-overhead COUNT`, `fault-replay CUT`, `stage-counts COUNT WIDTH`, `fuzz`, `bench`, `demo`.
