#!/usr/bin/env bash
# Track A cooldown-shape experiment: candidate from scratch, then ablation branched
# from the candidate's own stage1_end.pt (instructor-approved; identical training prefix).
#
#   MODE=pilot bash experiments/track_a_cooldown/run_pair.sh   # ~150M-token check
#   MODE=full  bash experiments/track_a_cooldown/run_pair.sh   # exact 2,999,910,400 tokens
#
# Uses only the standard launcher (scripts/train.sh) and its environment variables.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

mode="${MODE:?set MODE=pilot or MODE=full}"
export GPU_ID="${GPU_ID:-0}"
case "$mode" in
  pilot)
    # 610 stable updates (mixture from update 366) + 305 cooldown updates.
    # The trainer requires the prepared data's mix boundary to match, so the pilot
    # uses its own small corpus, which the launcher prepares on first use.
    export STAGE1_TOKENS=100000000 DECAY_TOKENS=50000000 MIX_START_TOKENS=60000000
    export DATA_DIR=data/pilot_150m
    candidate=runs/pilot_sqrt_150m
    ablation=runs/pilot_cosine_branch_150m
    ;;
  full)
    # Launcher defaults: 12,817 stable + 5,493 cooldown updates = 2,999,910,400 tokens.
    unset STAGE1_TOKENS DECAY_TOKENS MIX_START_TOKENS WARMUP_TOKENS
    export DATA_DIR=data/ultrafineweb_3b
    candidate=runs/track_a_sqrt_3b
    ablation=runs/track_a_cosine_branch_3b
    ;;
  *) echo "MODE must be pilot or full" >&2; exit 2 ;;
esac

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

echo "$(stamp) candidate start: $candidate (sqrt)"
OUT_DIR="$candidate" COOLDOWN_SHAPE=sqrt bash scripts/train.sh
echo "$(stamp) candidate end"
[[ -f "$candidate/final_l3_mix.pt" && -f "$candidate/stage1_end.pt" ]] || {
  echo "candidate did not produce final_l3_mix.pt and stage1_end.pt" >&2; exit 1; }

# Record the branch point's lineage before the ablation reads it.
sha256sum "$candidate/stage1_end.pt" | tee "$candidate/stage1_end.sha256"

echo "$(stamp) ablation start: $ablation (cosine, branched from $candidate/stage1_end.pt)"
OUT_DIR="$ablation" COOLDOWN_SHAPE=cosine bash scripts/train.sh --resume "$candidate/stage1_end.pt"
echo "$(stamp) ablation end"
