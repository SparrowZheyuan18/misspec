"""
Method 2: Diff position heatmap per trajectory.

For each (pair_id, lang), show WHERE in the code each model made edits.
Heatmap: rows=models, columns=relative code position (0-100%),
         color=fraction of edits landing in that region.

Focus on high-scoring trajectories to find models that edited
in unusual locations compared to the consensus.
"""

import json
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

AGG_BASE   = Path(__file__).parent.parent / "aggregated"
OUT        = Path(__file__).parent
LANGUAGES  = ["english", "chinese", "russian", "spanish", "polish"]

MIN_SCORE  = 0.8    # only models that got a good score
MIN_MODELS = 8      # min models with good score on this trajectory
TOP_N      = 12     # trajectories to plot
N_BINS     = 40     # position buckets (0-100% of code)


def parse_changed_lines(diff: str, total_lines: int) -> list[float]:
    """
    Extract relative positions (0-1) of changed lines in generated code.
    Parses @@ -a,b +c,d @@ hunks from unified diff.
    Returns list of relative positions for each changed line.
    """
    positions = []
    for hunk in re.finditer(r"@@\s*-\d+(?:,\d+)?\s*\+(\d+)(?:,(\d+))?\s*@@", diff):
        start = int(hunk.group(1))
        count = int(hunk.group(2)) if hunk.group(2) else 1
        for line_no in range(start, start + count):
            if total_lines > 0:
                positions.append(line_no / total_lines)
    return positions


def main():
    trajectories = []

    for pair_file in sorted(AGG_BASE.glob("*.json")):
        data    = json.loads(pair_file.read_text())
        pair_id = data["pair_id"]

        for lang in LANGUAGES:
            lang_data = data["languages"].get(lang)
            if not lang_data:
                continue

            models      = lang_data["models"]
            good_models = {
                mname: mv for mname, mv in models.items()
                if mv["test_score"] is not None and mv["test_score"] >= MIN_SCORE
                and not mv["unchanged"]
                and mv["diff"]
            }

            if len(good_models) < MIN_MODELS:
                continue

            # Build position matrix: one row per model
            heatmap_rows = {}
            for mname, mv in good_models.items():
                total_lines = len(mv["generated_code"].splitlines())
                positions   = parse_changed_lines(mv["diff"], total_lines)
                if not positions:
                    continue
                hist, _ = np.histogram(positions, bins=N_BINS, range=(0, 1))
                heatmap_rows[mname] = hist.astype(float)

            if len(heatmap_rows) < MIN_MODELS:
                continue

            # Measure positional spread: std of column-wise sum
            matrix    = np.array(list(heatmap_rows.values()))
            col_sum   = matrix.sum(axis=0)
            # How "spread" is the edit location disagreement across models?
            # Use entropy of disagreement: some columns have edits, others don't
            consensus = col_sum / (col_sum.sum() + 1e-9)
            # High entropy = edits spread around; low = concentrated
            # What we want: variance across models in WHERE they edit
            # Compute per-column std across models (normalised rows)
            norm_rows = matrix / (matrix.sum(axis=1, keepdims=True) + 1e-9)
            col_std   = norm_rows.std(axis=0).mean()  # mean column std

            trajectories.append({
                "pair_id":     pair_id[:8],
                "full_id":     pair_id,
                "lang":        lang,
                "instruction": lang_data["instruction"][:50],
                "heatmap":     norm_rows,
                "model_names": list(heatmap_rows.keys()),
                "col_std":     col_std,
                "n_models":    len(heatmap_rows),
            })

    trajectories.sort(key=lambda t: -t["col_std"])
    top = trajectories[:TOP_N]

    print(f"Trajectories with ≥{MIN_MODELS} high-score models: {len(trajectories)}")
    print(f"Top {TOP_N} by positional disagreement (col_std):\n")
    for t in top[:8]:
        print(f"  {t['pair_id']} [{t['lang'][:2]}]  col_std={t['col_std']:.4f}  "
              f"n={t['n_models']}  \"{t['instruction']}\"")

    # ── Plot ────────────────────────────────────────────────────────────────
    ncols = 3
    nrows = (TOP_N + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 4))
    axes = axes.flatten()

    for ax, t in zip(axes, top):
        matrix = t["heatmap"]
        im = ax.imshow(
            matrix,
            aspect="auto",
            cmap="YlOrRd",
            interpolation="nearest",
            vmin=0,
        )
        ax.set_title(
            f"{t['pair_id']} [{t['lang'][:2]}]  n={t['n_models']}\n"
            f"\"{t['instruction']}\"",
            fontsize=7, pad=4
        )
        ax.set_xlabel("code position (0% → 100%)", fontsize=6)
        ax.set_ylabel("models", fontsize=6)
        ax.set_xticks(np.linspace(0, N_BINS - 1, 5))
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=6)
        ax.set_yticks(range(len(t["model_names"])))
        ax.set_yticklabels(
            [m[:20] for m in t["model_names"]], fontsize=5
        )
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)

    for ax in axes[len(top):]:
        ax.set_visible(False)

    plt.suptitle(
        f"Edit Position Heatmap (high-score models only, top {TOP_N} by positional disagreement)\n"
        "Each row = one model, each column = 2.5% of code length, color = edit density",
        fontsize=10, y=1.01
    )
    plt.tight_layout()
    out_path = OUT / "diff_position_heatmap.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
