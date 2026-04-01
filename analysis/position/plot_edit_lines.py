"""
For each pair_id, plot a histogram of which original-file line numbers
were edited, and how many correct (test_score=1.0) models edited each line.

x-axis: line number in original file
y-axis: number of models that edited that line

Each model's edits are stacked so you can see who edited where.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

AGG_BASE  = Path(__file__).parent.parent / "aggregated"
OUT       = Path(__file__).parent / "edit_lines"
OUT.mkdir(exist_ok=True)

LANGUAGES  = ["english", "chinese", "russian", "spanish", "polish"]
MIN_SCORE  = 1.0
MIN_MODELS = 5


def parse_edited_lines(diff: str) -> list[int]:
    """Return list of original-file line numbers that were removed/changed."""
    lines = diff.split("\n")
    orig_line = 0
    edited = []
    for l in lines:
        m = re.match(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@", l)
        if m:
            orig_line = int(m.group(1))
            continue
        if l.startswith("---") or l.startswith("+++"):
            continue
        if l.startswith("-"):
            edited.append(orig_line)
            orig_line += 1
        elif l.startswith("+"):
            pass  # added line, no original position
        else:
            orig_line += 1  # context line
    return edited


def main():
    plotted = 0

    for pair_file in sorted(AGG_BASE.glob("*.json")):
        data    = json.loads(pair_file.read_text())
        pair_id = data["pair_id"][:8]

        # Collect per-model edited lines across all languages
        model_lines = defaultdict(list)  # model -> [line numbers]

        for lang in LANGUAGES:
            ld = data["languages"].get(lang)
            if not ld:
                continue
            for model, mv in ld["models"].items():
                if mv["test_score"] == MIN_SCORE and mv["diff"] and not mv["unchanged"]:
                    lines = parse_edited_lines(mv["diff"])
                    model_lines[model].extend(lines)

        if len(model_lines) < MIN_MODELS:
            continue

        # Aggregate: line -> set of models
        line_models = defaultdict(set)
        for model, lines in model_lines.items():
            for l in lines:
                line_models[l].add(model)

        if not line_models:
            continue

        all_lines = sorted(line_models.keys())
        max_line  = max(all_lines)

        # Build per-model binary arrays for stacking
        models     = sorted(model_lines.keys())
        n_models   = len(models)
        colors     = cm.tab20(np.linspace(0, 1, min(n_models, 20)))

        fig, ax = plt.subplots(figsize=(14, 4))

        # Draw stacked bars: for each line, stack each model's contribution
        # Aggregate first for the background
        counts = np.array([len(line_models.get(l, set())) for l in all_lines])
        ax.bar(all_lines, counts, width=1.0, color="steelblue", alpha=0.8)

        # Instruction label (english or first available)
        instr = ""
        for lang in LANGUAGES:
            ld = data["languages"].get(lang)
            if ld:
                instr = ld["instruction"][:60]
                break

        ax.set_title(
            f"{pair_id}  ({n_models} models, {len(all_lines)} edited lines)\n\"{instr}\"",
            fontsize=8
        )
        ax.set_xlabel("original file line number", fontsize=8)
        ax.set_ylabel("# models edited", fontsize=8)
        ax.set_xlim(0, max_line + 5)
        ax.set_ylim(0, n_models + 1)
        ax.axhline(n_models * 0.5, color="red", linewidth=0.8, linestyle="--",
                   label=f"50% ({int(n_models*0.5)} models)")
        ax.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(OUT / f"{pair_id}.png", dpi=120)
        plt.close()
        plotted += 1

    print(f"Saved {plotted} plots to {OUT}")


if __name__ == "__main__":
    main()
