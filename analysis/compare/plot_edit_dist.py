"""
Edit amount distribution per pair_id.

For each of the 108 pair_ids, pool all models × languages (up to 44×5=220 points),
keep only those with test_score == 1.0, then plot a histogram:
  x-axis: lines edited (added + removed)
  y-axis: number of models

Reveals: among correct implementations, are some models editing far more?
"""

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

AGG_BASE  = Path(__file__).parent.parent / "aggregated"
OUT       = Path(__file__).parent
LANGUAGES = ["english", "chinese", "russian", "spanish", "polish"]

MIN_SCORE  = 1.0  # only perfect-score models
MIN_MODELS = 5    # skip pair_id if fewer correct models than this


def main():
    pairs = []

    for pair_file in sorted(AGG_BASE.glob("*.json")):
        data    = json.loads(pair_file.read_text())
        pair_id = data["pair_id"]

        # Collect edit amounts for all correct (score==1.0) model×lang combos
        edits = []
        for lang in LANGUAGES:
            lang_data = data["languages"].get(lang)
            if not lang_data:
                continue
            for mv in lang_data["models"].values():
                if mv["test_score"] == MIN_SCORE:
                    edits.append(mv["added_lines"] + mv["removed_lines"])

        if len(edits) < MIN_MODELS:
            continue

        # Use english instruction as label (fallback to first available)
        instr = ""
        for lang in LANGUAGES:
            ld = data["languages"].get(lang)
            if ld:
                instr = ld["instruction"][:45]
                break

        pairs.append({
            "pair_id": pair_id[:8],
            "instr":   instr,
            "edits":   edits,
            "n":       len(edits),
            "mean":    statistics.mean(edits),
            "cv":      statistics.stdev(edits) / statistics.mean(edits) if len(edits) > 1 and statistics.mean(edits) > 0 else 0,
        })

    pairs.sort(key=lambda p: p["pair_id"])
    print(f"pair_ids with ≥{MIN_MODELS} perfect-score models: {len(pairs)}")

    out_dir = OUT / "edit_distribution"
    out_dir.mkdir(exist_ok=True)

    for p in pairs:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(p["edits"], bins=15, color="steelblue", edgecolor="white", linewidth=0.4)
        ax.axvline(p["mean"], color="red", linewidth=1.2, linestyle="--",
                   label=f"mean={p['mean']:.1f}")
        ax.legend(fontsize=8)
        ax.set_title(
            f"{p['pair_id']}  n={p['n']}  cv={p['cv']:.2f}\n\"{p['instr']}\"",
            fontsize=8
        )
        ax.set_xlabel("lines edited (added + removed)", fontsize=8)
        ax.set_ylabel("# models", fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"{p['pair_id']}.png", dpi=120)
        plt.close()

    print(f"Saved {len(pairs)} plots to {out_dir}")


if __name__ == "__main__":
    main()
