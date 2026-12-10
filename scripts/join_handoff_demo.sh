#!/usr/bin/env bash
# End-to-end CLI check for the TokenLoom JOIN stream, warm/cold one-step
# handoff, and the cancel -> deferred confirmation -> re-issue -> bound
# completion boundary.  Uses only the documented CLI entry points.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
export PYTHONPATH=src

ROOT="${1:-/tmp/tokenloom-join-demo}"
rm -rf "$ROOT"
mkdir -p "$ROOT"
TL=(python3 -m tokenloom --root "$ROOT")

echo "== ingest JOIN streams at warm width 4 and cold width 6 =="
"${TL[@]}" ingest join4 examples/joined.tokens --width 4 --chunk 1 >/dev/null
"${TL[@]}" ingest join6 examples/joined.tokens --width 6 --chunk 1 >/dev/null
"${TL[@]}" ingest fence examples/reset.tokens --width 4 --chunk 1 >/dev/null

echo "== JOIN audit: one effective edge; fenced example has none =="
"${TL[@]}" joins join4 | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert d["states"] == {"effective": 1}, d["states"]
edge = d["graph_connections"][0]
assert (edge["sample"], edge["back_part"], edge["front_part"]) == ("head", 1, 0)
assert (edge["front_low"], edge["low"]) == (0, 2)
print("joined graph edge:", edge["sample"], edge["front_part"], "->", edge["back_part"],
      (edge["front_low"], edge["low"]))
'
"${TL[@]}" joins fence | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert d["joins"] == [] and d["graph_connections"] == [], d
print("reset/fence stream: every fragment keeps its own reset")
'

echo "== fetch step 7: warm width-4 head graph inside the 5 ms window =="
"${TL[@]}" deliver train 7 join4 0 join6 0 > "$ROOT/handoff1.json"
python3 -c '
import json
d = json.load(open("'"$ROOT"'/handoff1.json"))
dl, st = d["delivery"], d["step"]
assert st["attempt"] == 1 and st["state"] == "issued"
assert dl["warm_window"] == "hit"
assert dl["selected"]["width"] == 4 and dl["selected"]["ready_ms"] == 1.0
assert dl["graph"]["ids"] == [2, 3, 4, 5]
assert dl["graph"]["mask"] == [0, 0, 1, 1] and dl["graph"]["resets"] == [0]
assert dl["effective_targets"] == 2
tail = dl["deferred_fragments"][0]
assert (tail["sample"], tail["part"], tail["targets"], tail["next"]["sequence"]) == ("tail", 0, 2, 1)
assert dl["cold_missed_window"]["missed"] is True and dl["cold_missed_window"]["missed_by_ms"] == 15.0
print("warm handoff: width", dl["graph"]["width"], "targets", dl["effective_targets"],
      "resets", dl["graph"]["resets"], "| deferred", tail["sample"], "-> seq", tail["next"]["sequence"])
'
T1=$(python3 -c "import json; print(json.load(open('$ROOT/handoff1.json'))['step']['grant']['token'])")

echo "== cancel attempt 1; its bound confirmation arrives while cancelled =="
"${TL[@]}" cancel train 7 | python3 -c 'import json,sys; d=json.load(sys.stdin); assert (d["attempt"],d["state"])==(1,"cancelled"); print("cancelled attempt", d["attempt"])'
"${TL[@]}" commit train 7 --token "$T1" --attempt 1 > "$ROOT/commit-deferred.json"
python3 -c '
import json
d = json.load(open("'"$ROOT"'/commit-deferred.json"))
assert d["confirmation"]["outcome"] == "deferred", d
print("old confirmation parked:", d["confirmation"]["outcome"])
'

echo "== re-claim same step number: attempt 2 flushes the stale confirmation =="
"${TL[@]}" deliver train 7 join4 0 join6 0 > "$ROOT/handoff2.json"
python3 -c '
import json
d = json.load(open("'"$ROOT"'/handoff2.json"))
st = d["step"]
assert st["attempt"] == 2 and st["state"] == "issued"
flushed = st["flushed_confirmations"]
assert len(flushed) == 1 and flushed[0]["outcome"] == "rejected_stale" and flushed[0]["attempt"] == 1
print("attempt", st["attempt"], "| flushed old confirmation:", flushed[0]["outcome"])
'
T2=$(python3 -c "import json; print(json.load(open('$ROOT/handoff2.json'))['step']['grant']['token'])")

echo "== new bound confirmation completes attempt 2; repeat delivery reads back =="
"${TL[@]}" commit train 7 --token "$T2" --attempt 2 > "$ROOT/commit-accepted.json"
"${TL[@]}" commit train 7 --token "$T2" --attempt 2 > "$ROOT/commit-duplicate.json"
python3 -c '
import json
a = json.load(open("'"$ROOT"'/commit-accepted.json"))
b = json.load(open("'"$ROOT"'/commit-duplicate.json"))
assert a["confirmation"]["outcome"] == "accepted" and a["step"]["state"] == "consumed"
assert b["confirmation"]["outcome"] == "accepted" and b["confirmation"]["reason"] == "repeat_delivery"
assert a["step"] == b["step"]
print("attempt 2 consumed; duplicate delivery returns the same receipt")
'
"${TL[@]}" confirmations train 7 | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert [g["attempt"] for g in d["grants"]] == [1, 2]
assert [c["outcome"] for c in d["confirmations"]] == ["rejected_stale", "accepted"]
print("ledger:", [c["outcome"] for c in d["confirmations"]])
'

echo "== deferred tail is delivered on the next step and counted once =="
"${TL[@]}" issue train 8 join4 1 >/dev/null
"${TL[@]}" consume train 8 >/dev/null
"${TL[@]}" run-audit train

echo "ALL CLI CHECKS PASSED (state root: $ROOT)"
