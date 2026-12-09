"""Check that a run's logged learning rates follow its recorded WSD schedule.

usage: python experiments/track_a_cooldown/check_lr_log.py RUN_DIR [RUN_DIR ...]

For every "train" record in RUN_DIR/metrics.jsonl, recompute the expected AdamW and
Muon LRs from the schedule stored in the run's last "start" record (the one that
launched or resumed it) with train.wsd_lr, and report the worst relative error.
Also prints the logged LR at a few points of the cooldown.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import train  # noqa: E402

MUON_PEAK_ARG = "muon_lr"


def check(run_dir: Path) -> bool:
    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    start = [r for r in records if r["event"] == "start"][-1]
    sched, args = start["schedule"], start["args"]
    shape = sched.get("cooldown_shape", "linear")
    total, stage1, warmup = sched["total_steps"], sched["stage1_steps"], sched["warmup_steps"]
    peaks = {"lr": args["lr"], "muon_lr": args[MUON_PEAK_ARG]}
    trains = [r for r in records if r["event"] == "train"]
    worst = 0.0
    for r in trains:
        factor = train.wsd_lr(r["step"] - 1, total, stage1, 1.0, warmup, shape)
        for key, peak in peaks.items():
            expected = peak * factor
            err = abs(r[key] - expected) / peak
            worst = max(worst, err)
    print(f"{run_dir}: shape={shape} resume={start.get('resume')} first_step={trains[0]['step']} "
          f"last_step={trains[-1]['step']}/{total} cooldown_from={stage1 + 1} "
          f"records={len(trains)} worst_rel_err={worst:.2e}")
    cool = [r for r in trains if r["step"] > stage1]
    for r in cool[:: max(1, len(cool) // 6)] + cool[-1:]:
        frac = (r["step"] - 1 - stage1) / max(1, total - stage1 - 1)
        print(f"  step {r['step']:>6}  f={frac:5.3f}  lr/peak={r['lr'] / peaks['lr']:.4f}  "
              f"loss={r['loss']:.4f}")
    vals = [r for r in records if r["event"] == "validation"]
    if vals:
        print("  validation: " + ", ".join(f"{v['step']}:{v['loss']:.4f}" for v in vals[-4:]))
    ok = worst < 1e-9
    print("  PASS" if ok else "  FAIL: logged LR deviates from the schedule")
    return ok


if __name__ == "__main__":
    results = [check(Path(p)) for p in sys.argv[1:]]
    sys.exit(0 if results and all(results) else 1)
