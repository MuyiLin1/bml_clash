#!/bin/bash
# The field phase, unattended: waits for the field clone, measures hog_v1, then trains and measures one
# self-play run per KL budget, one after another (one GPU job at a time).
#
# usage (inside tmux, from training/hog26):  bash run_field.sh [STEPS_PER_RUN]     (default 10,000,000)
# A run that fails does not stop the next one. Each run resumes from its last checkpoint if it is started again. Logs: runs/field_<name>.log.
cd "$(dirname "$0")"
. .venv/bin/activate
STEPS=${1:-10000000}

until grep -q "field clone saved" runs/field2_clone.log 2>/dev/null; do sleep 60; done
echo "$(date) field clone ready"
[ -f runs/field/eval_hog_v1.json ] || python -u field4_eval.py runs/hog_v1 100 hog_v1 2>&1 | tee runs/field_eval_hog_v1.log

for run in "kl_med 0.5" "kl_loose 1.0" "kl_tight 0.25"; do
    set -- $run
    echo "$(date) starting field_$1 (KL budget $2)"
    python -u field3_selfplay.py "$1" "$2" "$STEPS" 2>&1 | tee -a "runs/field_$1.log"
    python -u field4_eval.py "runs/field_$1" 100 "$1" 2>&1 | tee "runs/field_eval_$1.log"
done
echo "$(date) all field runs done"
