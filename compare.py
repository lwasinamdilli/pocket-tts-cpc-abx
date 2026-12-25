"""Print a clean side-by-side comparison table across Runs A, B, C."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    p = argparse.ArgumentParser(description="Compare ABX & reconstruction results across runs.")
    p.add_argument("--exp-dir", type=str, default="/dev/shm/abx_runs/exp1")
    args = p.parse_args()

    exp_dir = Path(args.exp_dir)
    if not exp_dir.exists():
        print(f"No experiment directory found at {exp_dir}")
        return

    run_dirs = sorted(d for d in exp_dir.iterdir() if d.is_dir() and (d / "config.json").exists())
    if not run_dirs:
        print(f"No runs found in {exp_dir}")
        return

    print(f"\n### Results Summary: {exp_dir}\n")
    header = (
        "| Run | Mode | Step | Within ABX (↓) | Across ABX (↓) | "
        "STOI (↑) | SpkSim (↑) | Mel (↓) | Skipped% | GradRatio |"
    )
    sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    print(header)
    print(sep)

    for rdir in run_dirs:
        cfg = json.loads((rdir / "config.json").read_text())
        evals = load_jsonl(rdir / "eval.jsonl")
        trains = load_jsonl(rdir / "train.jsonl")

        gn_ratios = [t["gn_enc_ratio"] for t in trains if "gn_enc_ratio" in t]
        gn_str = f"{gn_ratios[-1]:.2f}" if gn_ratios else "-"

        if not evals:
            last_step = trains[-1]["step"] if trains else 0
            print(
                f"| {rdir.name} | {cfg['mode']} | {last_step} | - | - | - | - | - | - | {gn_str} |"
            )
            continue

        # Show latest eval (and mark best across ABX if different)
        latest = evals[-1]
        best = min(evals, key=lambda e: e["across_abx"])
        for tag, row in ([("", latest)] + ([(" (best)", best)] if best["step"] != latest["step"] else [])):
            print(
                f"| {rdir.name}{tag} | {cfg['mode']} | {row['step']} | "
                f"{row['within_abx']:.2f}% | {row['across_abx']:.2f}% | "
                f"{row['stoi']:.3f} | {row['spk_sim']:.3f} | "
                f"{row['mel_loss']:.3f} | {row['skipped_short_pct']:.1f}% | {gn_str} |"
            )
    print()


if __name__ == "__main__":
    main()
