#!/usr/bin/env bash
# Evaluate control, candidate and ablation with the same evaluators on the same machine:
# frozen full-vocabulary validation CE (batch 20, BF16) and the full four-task benchmark
# suite (no --limit). The control is the downloaded, verified assignment baseline.
#
#   EVAL_PYTHON=/path/to/env-with-lm_eval/bin/python bash experiments/track_a_cooldown/evaluate_all.sh
#
# EVAL_PYTHON is a copy of .venv with requirements-eval.txt installed, so the training
# environment stays unchanged.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
train_python=.venv/bin/python
eval_python="${EVAL_PYTHON:?set EVAL_PYTHON to an interpreter with lm_eval installed}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
out=runs/track_a_eval
mkdir -p "$out"

declare -A ckpt=(
  [control_linear]=baselines/3b/final_l3_mix.pt
  [candidate_sqrt]=runs/track_a_sqrt_3b/final_l3_mix.pt
  [ablation_cosine]=runs/track_a_cosine_branch_3b/final_l3_mix.pt
)
order=(candidate_sqrt ablation_cosine control_linear)

for name in "${order[@]}"; do
  [[ -f "${ckpt[$name]}" ]] || { echo "missing checkpoint for $name: ${ckpt[$name]}" >&2; exit 1; }
done
sha256sum "${ckpt[@]}" | tee "$out/checkpoints.sha256"

for name in "${order[@]}"; do
  echo "$(date -u +%FT%TZ) validation CE: $name"
  "$train_python" scripts/evaluate_loss.py --checkpoint "${ckpt[$name]}" \
    --data-dir baselines/validation --batch-size 20 --out "$out/$name.validation.json"
done
for name in "${order[@]}"; do
  echo "$(date -u +%FT%TZ) benchmarks: $name"
  "$eval_python" scripts/evaluate.py --checkpoint "${ckpt[$name]}" \
    --data-dir baselines/validation --batch-size 8 --out "$out/$name.evaluation.json"
done
echo "$(date -u +%FT%TZ) evaluation complete"
