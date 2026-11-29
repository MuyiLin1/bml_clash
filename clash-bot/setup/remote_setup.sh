#!/usr/bin/env bash
# Run once on the cluster from the repo root:  bash setup/remote_setup.sh
# Creates .venv, installs the pipeline's packages, runs the tests and reports CPUs and GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
"$PY" - <<'PYCHECK'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python {sys.version.split()[0]} is too old; load a newer one (e.g. `module load python/3.11`) and rerun.")
PYCHECK

if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "== simulator tests";  python tests/test_engine.py | tail -3
echo "== pipeline tests";   python tests/test_pipeline.py
echo "== demo match";       python scripts/demo_match.py --out runs/demo.json

echo "== machine"
echo "CPUs: $(nproc)   RAM: $(free -g 2>/dev/null | awk '/Mem:/{print $2" GB"}')"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "nvidia-smi not found (fine for now: the simulator check is CPU-only)"
fi
command -v sbatch >/dev/null && echo "SLURM detected: use setup/job.slurm" || echo "No SLURM: run long jobs inside tmux"
echo
echo "Next: export DATA_ROOT=/path/with/space/il_replay && python -m pipeline.download --root \$DATA_ROOT"
