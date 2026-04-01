"""
Find edit-amount outliers among correct (test_score=1.0) models per pair_id.

Method: log-normal fit on edit amounts across all languages × models.
Outlier: exp(mean_log + k * std_log), k=2 (~95th pct in log space).

Output: edit_outliers.json — sorted by z_log descending (most extreme first)
"""

import json
import math
import statistics
from pathlib import Path

AGG_BASE  = Path(__file__).parent.parent / "aggregated"
OUT       = Path(__file__).parent
LANGUAGES = ["english", "chinese", "russian", "spanish", "polish"]

MIN_SCORE   = 1.0
MIN_MODELS  = 5    # need enough correct models to fit distribution
K           = 2.0  # threshold = exp(mean_log + K * std_log)


def lognorm_fit(values):
    """Returns (mean_log, std_log) of log-transformed values."""
    logs = [math.log(v) for v in values if v > 0]
    if len(logs) < 2:
        return None, None
    return statistics.mean(logs), statistics.stdev(logs)


def main():
    outliers = []

    for pair_file in sorted(AGG_BASE.glob("*.json")):
        data    = json.loads(pair_file.read_text())
        pair_id = data["pair_id"]

        # Collect all correct model×lang records
        records = []
        for lang in LANGUAGES:
            lang_data = data["languages"].get(lang)
            if not lang_data:
                continue
            instr = lang_data["instruction"]
            for model, mv in lang_data["models"].items():
                if mv["test_score"] == MIN_SCORE:
                    edit = mv["added_lines"] + mv["removed_lines"]
                    records.append({
                        "lang":    lang,
                        "model":   model,
                        "edit":    edit,
                        "instr":   instr,
                        "diff":    mv["diff"],
                    })

        if len(records) < MIN_MODELS:
            continue

        edits = [r["edit"] for r in records]

        # Handle zero-edit records (model made no changes but still scored 1.0)
        nonzero = [e for e in edits if e > 0]
        if len(nonzero) < MIN_MODELS:
            continue

        mean_log, std_log = lognorm_fit(nonzero)
        if mean_log is None or std_log == 0:
            continue

        threshold = math.exp(mean_log + K * std_log)

        for r in records:
            if r["edit"] <= 0:
                continue
            z_log = (math.log(r["edit"]) - mean_log) / std_log
            if r["edit"] > threshold:
                outliers.append({
                    "pair_id":   pair_id,
                    "lang":      r["lang"],
                    "model":     r["model"],
                    "edit":      r["edit"],
                    "threshold": round(threshold, 1),
                    "z_log":     round(z_log, 3),
                    "mean_edit": round(math.exp(mean_log), 1),
                    "instruction": r["instr"],
                    "diff":      r["diff"],
                })

    # Sort by z_log descending
    outliers.sort(key=lambda x: -x["z_log"])

    # Save full results
    (OUT / "edit_outliers.json").write_text(
        json.dumps(outliers, indent=2, ensure_ascii=False))

    # Print summary table (no diff)
    print(f"Total outliers (k={K}): {len(outliers)}")
    print(f"Unique pair_ids affected: {len(set(o['pair_id'] for o in outliers))}")
    print()
    print(f"{'pair_id'[:8]:8}  {'lang':4}  {'model':35}  {'edit':>5}  {'thresh':>6}  {'z_log':>5}  instruction")
    print("-" * 110)
    for o in outliers[:40]:
        print(f"{o['pair_id'][:8]:8}  {o['lang'][:2]:4}  {o['model']:35}  "
              f"{o['edit']:>5}  {o['threshold']:>6.1f}  {o['z_log']:>5.2f}  "
              f"{o['instruction'][:45]}")


if __name__ == "__main__":
    main()
