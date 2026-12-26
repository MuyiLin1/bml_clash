#!/usr/bin/env bash
# Launch from strategy_search with the project environment active.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RUNS:=../runs}" "${SEED:=712}" "${PAIRS:=2}" "${EVAL_SEED:=6100000}"
: "${GAMES:=8}" "${HORIZON:=32}" "${UPDATES:=64}" "${DISTILL:=128}" "${BATCH:=64}"
base="$RUNS/v3/runs/S-batch8k-s0"
actor="${ACTOR:-$base/at/075M}"
pair="${PAIR:-$base/checkpoints/000060004320/actor_critic}"
ruler="$RUNS/v2/ruler"
field="$RUNS/field/decks.json"
out="${1:?Provide a fresh experiment path}"
for file in "$actor"/{actor.safetensors,policy.json,environment.json} "$pair"/{actor,critic}.safetensors "$ruler"/{actor.safetensors,policy.json} "$field"; do
  [[ -r "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
python -c 'import torch,sys; sys.exit("CUDA unavailable") if not torch.cuda.is_available() else print(torch.cuda.get_device_name())'
mkdir -p "$(dirname "$out")"
mkdir "$out"
common=(--actor "$actor" --pair "$pair" --device cuda --seed "$SEED" --games "$GAMES"
        --horizon "$HORIZON" --updates "$UPDATES" --batch "$BATCH")
python -m continuation.train "${common[@]}" --out "$out/direct"
python -m continuation.train "${common[@]}" --distill "$DISTILL" --out "$out/student"
python -m continuation.evaluate --device cuda --decks "$field" --ruler "$ruler" \
  --pairs "$PAIRS" --seed "$EVAL_SEED" --out "$out/games.jsonl" "$actor" \
  "$out/direct/ppo-$UPDATES" "$out/student/distill-$DISTILL" "$out/student/ppo-$UPDATES"
python -m continuation.compare "$out/games.jsonl" | tee "$out/comparison.json"
