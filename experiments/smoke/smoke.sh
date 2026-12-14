#!/bin/bash
# Laptop smoke test of E15 and E16 with Qwen3-0.6B on CPU and synthetic data. It checks that every stage
# runs end to end on a real model; its numbers mean nothing. The vLLM stages (reader, QA) are skipped.
# Usage: PY=/path/to/python experiments/smoke/smoke.sh [OUTPUT_DIR] [TRIAGE_REPO]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-python}"
OUT="${1:-${TMPDIR:-/tmp}/jeval-smoke}"
TRIAGE="${2:-$HOME/jlens-local/cikm26-knowledge-triage}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
case "$(basename "$OUT")" in *smoke*) ;; *) echo "refusing to wipe $OUT: its name must contain smoke" >&2; exit 2 ;; esac
rm -rf "$OUT"; mkdir -p "$OUT"
"$PY" experiments/smoke/make_data.py "$OUT"
LLM=(--model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca)

echo "== E15: fit, read, report"
M=("${LLM[@]}" --locomo "$OUT/locomo_smoke.json" --device cpu --dtype float32 --context 1200)  # 8 GB laptop: the 2048+ bin stays empty
for f in 0 1; do
  "$PY" -m jeval_v2.horizon_lens fit "${M[@]}" --fold $f --contexts 1 --window 32 --cap 8 --batch 2 \
    --output "$OUT/lens-fold$f.npz" | tail -1
done
for f in 0 1; do
  "$PY" -m jeval_v2.horizon_lens read "${M[@]}" --lens "$OUT/lens-fold$f.npz" --output-dir "$OUT/read-fold$f" | tail -1
done
"$PY" -m jeval_v2.horizon_lens report --read-dir "$OUT/read-fold0" "$OUT/read-fold1" \
  --lens "$OUT/lens-fold0.npz" "$OUT/lens-fold1.npz" --bootstrap 200 --output "$OUT/e15-report.json" > /dev/null

echo "== E16: directions, pilot cell, selection, main unit and fact segment, report"
E16="$OUT/e16"
"$PY" -m jeval_v2.thought_swap directions "${LLM[@]}" --lens "$OUT/lens-fold0.npz" "$OUT/lens-fold1.npz" \
  --segments "$OUT/segments.jsonl" --device cpu --output "$E16/directions.npz" > /dev/null
"$PY" -m jeval_v2.thought_swap runs --stage pilot --triage-repo "$TRIAGE" --segments "$OUT/segments.jsonl" \
  --directions "$E16/directions.npz" --output-dir "$E16"
# one complete pilot cell of one unit: baseline, rule injection and random injection at layer 14, alpha 8
"$PY" -m jeval_v2.thought_swap compress --stage pilot "${LLM[@]}" --directions "$E16/directions.npz" --device cpu \
  --n 2 --batch 3 --only ':(A0|inject_[cr]_l14_a8)$' --limit 3 --output-dir "$E16"
# smoke only: 2 samples of a 0.6B model can miss the fluency limits, and a stopped pilot is the design
# working; to exercise the later stages anyway, write a stand-in selection of the one cell that ran
if ! "$PY" -m jeval_v2.thought_swap select --output-dir "$E16"; then
  "$PY" -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); d.update(layer=14, alpha=8.0, stop=False, smoke_stand_in=True); json.dump(d, open(p, 'w'))" "$E16/pilot/selection.json"
fi
"$PY" -m jeval_v2.thought_swap runs --stage main --triage-repo "$TRIAGE" --segments "$OUT/segments.jsonl" \
  --locomo "$OUT/locomo_smoke.json" --directions "$E16/directions.npz" --output-dir "$E16"
# every arm of one unit, its host control, and one fact segment (baseline, rule, random)
UNIT=$(head -1 "$E16/main/runs.jsonl" | "$PY" -c "import json,sys; print(json.load(sys.stdin)['unit'])")
# (no grep | head here: under pipefail, grep's broken pipe would end the script silently)
SEG=$("$PY" -c "import json,sys; print(next(r['segment_id'] for r in map(json.loads, open(sys.argv[1])) if r['arm'] == 'F0'))" "$E16/main/runs.jsonl")
"$PY" -m jeval_v2.thought_swap compress --stage main "${LLM[@]}" --directions "$E16/directions.npz" --device cpu \
  --n 2 --batch 4 --only "^(${UNIT}:|${UNIT%:*}:control|fact:${SEG}:)" --output-dir "$E16"
"$PY" -m jeval_v2.thought_swap report --bootstrap 50 --output-dir "$E16" > /dev/null
echo "SMOKE-OK: outputs in $OUT"
