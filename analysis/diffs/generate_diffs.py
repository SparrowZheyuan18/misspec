"""
Batch line diff generation for EditBench (English subset, with_highlight condition).

Storage layout:
  analysis/diffs/{model}/{problem_id}.json

Output schema per file:
{
  "problem_id": int,
  "model": str,
  "programming_language": str,
  "instruction": str,
  "original_code": str,
  "generated_code": str,
  "diff": str,          # full unified diff text
  "hunk_count": int,
  "added_lines": int,
  "removed_lines": int,
  "net_delta": int,
  "test_score": float   # 0.0~1.0 from results/whole_file/{model}.json
}
"""

import difflib
import json
from pathlib import Path

ROOT      = Path(__file__).parent.parent.parent
DATA      = ROOT / "data" / "editbench"
JSONL     = DATA / "complete.jsonl"
GEN_BASE  = DATA / "generations" / "with_highlight"
RES_BASE  = DATA / "results" / "whole_file"
OUT_BASE  = Path(__file__).parent

EXCLUDE_IDS = set(range(110, 133))

MODELS = [
    "claude-sonnet-4",
    "deepseek-chat-v3.1",
    "gemini-2.5-pro",
    "gpt-o3-mini",
    "qwen3-coder-flash",
]


def load_english_problems():
    problems = {}
    with open(JSONL) as f:
        for line in f:
            p = json.loads(line)
            if p["natural_language"] == "english" and p["problem_id"] not in EXCLUDE_IDS:
                problems[p["problem_id"]] = p
    return problems


def load_test_scores(model: str) -> dict:
    """Returns {problem_id: score} for one model."""
    path = RES_BASE / f"{model}.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {int(k.split("_")[1]): v
            for k, v in raw.items() if k.startswith("question_")}


def compute_diff(original: str, generated: str) -> dict:
    diff_lines = list(difflib.unified_diff(
        original.splitlines(),
        generated.splitlines(),
        fromfile="original",
        tofile="generated",
        lineterm="",
        n=3,
    ))
    hunk_count    = sum(1 for l in diff_lines if l.startswith("@@"))
    added_lines   = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed_lines = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))
    return {
        "diff":          "\n".join(diff_lines),
        "hunk_count":    hunk_count,
        "added_lines":   added_lines,
        "removed_lines": removed_lines,
        "net_delta":     added_lines - removed_lines,
    }


def main():
    problems = load_english_problems()
    print(f"English problems (excl. 110-132): {len(problems)}")

    # Clear old files first (switching from no_highlight)
    for model in MODELS:
        out_dir = OUT_BASE / model
        if out_dir.exists():
            for f in out_dir.glob("*.json"):
                f.unlink()

    total = written = missing = 0

    for model in MODELS:
        out_dir = OUT_BASE / model
        out_dir.mkdir(parents=True, exist_ok=True)
        test_scores = load_test_scores(model)

        for pid, problem in problems.items():
            total += 1
            gen_path = GEN_BASE / model / str(pid)

            if not gen_path.exists():
                missing += 1
                continue

            original  = problem["original_code"]
            generated = gen_path.read_text()

            result = {
                "problem_id":           pid,
                "model":                model,
                "programming_language": problem["programming_language"],
                "instruction":          problem["instruction"],
                "original_code":        original,
                "generated_code":       generated,
                "test_score":           test_scores.get(pid, None),
                **compute_diff(original, generated),
            }
            (out_dir / f"{pid}.json").write_text(json.dumps(result, indent=2))
            written += 1

        print(f"  {model}: done  (test scores loaded: {len(test_scores)})")

    print(f"\nFinished: total={total}, written={written}, missing={missing}")


if __name__ == "__main__":
    main()
