#!/usr/bin/env bash
# End-to-end verification for SIGNBRIDGE.
#
#   ./tools/verify.sh            # assumes the app is already running
#   PORT=5001 ./tools/verify.sh
#
# Everything here checks real behaviour. No check is allowed to pass by
# asserting against a constant the app also hard-codes.
set -uo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-5000}"
BASE="http://127.0.0.1:${PORT}"
PY=.venv/bin/python
pass=0; fail=0
ok()   { printf '  \033[32mPASS\033[0m %s\n' "$1"; pass=$((pass+1)); }
bad()  { printf '  \033[31mFAIL\033[0m %s\n' "$1"; fail=$((fail+1)); }

echo "== 1. Avatar animation (deterministic, no GPU needed) =="
if node --experimental-strip-types tools/verify_avatar.ts 2>/dev/null | sed 's/^/  /'; then
  ok "every playable sign moves arm, wrist, thumb and all fingers"
else
  bad "avatar articulation check"
fi

echo "== 2. Sign data provenance =="
$PY - <<'EOF' && ok "each sign is either sourced+verified or explicitly unavailable" || bad "sign provenance"
import json, glob, sys
bad = []
for p in glob.glob("avatar/signs/*.json"):
    if p.endswith("registry.json"): continue
    d = json.load(open(p))
    if d["verified"] and not (d.get("provenance") or {}).get("source"):
        bad.append(f"{d['id']}: verified with no source")
    if not d["verified"] and not d.get("unavailable_reason"):
        bad.append(f"{d['id']}: unavailable with no reason")
for b in bad: print("   ", b)
sys.exit(1 if bad else 0)
EOF

echo "== 3. Backend honesty (no model => no predictions) =="
$PY - <<'EOF' && ok "60 landmark frames with no model produced 0 predictions" || bad "inference emitted output without a model"
import sys; sys.path.insert(0, "backend")
import numpy as np
from inference import RECOGNISER
if RECOGNISER.ready:
    print("    (a model IS loaded — skipping the no-model assertion)"); sys.exit(0)
out = [RECOGNISER.push("verify", {"right": np.random.rand(21,3).tolist()}) for _ in range(60)]
sys.exit(0 if all(o is None for o in out) else 1)
EOF

echo "== 4. Live HTTP surface =="
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/" || echo 000)
[ "$code" = "200" ] && ok "GET / serves the built app" || bad "GET / returned $code (is the server running on $PORT?)"

curl -s "$BASE/api/status" | $PY -c '
import json,sys
d=json.load(sys.stdin)
m=d["model"]
assert (m["mode"]=="REAL_ML") == m["trained"], "mode disagrees with trained flag"
assert m["trained"] == (m["weights_path"] is not None), "trained flag disagrees with weights on disk"
if not m["trained"]: assert m["reason"], "untrained model must explain itself"
' && ok "/api/status is self-consistent with what is on disk" || bad "/api/status inconsistent"

curl -s -X POST "$BASE/api/text-to-signs" -H 'Content-Type: application/json' \
  -d '{"text":"hello help banana thank you"}' | $PY -c '
import json,sys
t={x["text"]:x for x in json.load(sys.stdin)["tokens"]}
assert t["hello"]["sign"]=="HELLO" and t["hello"]["playable"]
assert t["thank you"]["sign"]=="THANK_YOU" and t["thank you"]["playable"]
assert t["help"]["sign"]=="HELP" and not t["help"]["playable"], "HELP must not be playable"
assert t["banana"]["sign"] is None and not t["banana"]["playable"], "unknown word must not map to a sign"
' && ok "text→sign mapping: HELP gated, unknown words never substituted" || bad "text→sign mapping"

code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/mediapipe/hand_landmarker.task" || echo 000)
[ "$code" = "200" ] && ok "browser gets the same hand_landmarker.task the trainer uses" || bad "mediapipe asset $code"

echo "== 5. Metrics are never invented =="
if [ -f results/metrics.json ]; then
  [ -f models/signbridge_lstm.pt ] && ok "metrics exist and a trained model exists" \
                                   || bad "results/metrics.json exists with no trained model"
else
  ok "no metrics claimed (no model has been trained)"
fi

echo
printf 'passed %d, failed %d\n' "$pass" "$fail"
exit $(( fail > 0 ))
