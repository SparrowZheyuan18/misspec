"""
Two-step LLM judge for over-implementation.

Step 1: For each hunk in the diff, is it related to the instruction?
Step 2: For unrelated hunks, is it benign or harmful?

Output per record:
{
  "problem_id": int,
  "model": str,
  "test_score": float,
  "hunks": [
    {
      "hunk_id": int,
      "content": str,           # the hunk text
      "related": bool,
      "if_unrelated": {         # only present when related=false
        "type": "benign" | "harmful",
        "reason": str
      }
    }
  ],
  "over_impl_hunks": int,       # count of unrelated hunks
  "over_impl_score": float,     # unrelated / total hunks
  "has_harmful": bool
}
"""

import json
import re
import time
from pathlib import Path

import litellm

API_KEY  = "sk-XtjDJWv5ofOmVCNlytZ7aQ"
BASE_URL = "https://ai-gateway.andrew.cmu.edu/"
MODEL    = "openai/wine-claude-sonnet-4-5"

ROOT      = Path(__file__).parent.parent.parent
DIFFS_DIR = ROOT / "analysis/diffs"
OUT_DIR   = Path(__file__).parent / "v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = """You are a code review expert. Your task is to analyze whether changes in a code diff are related to the given instruction.

For each hunk (change block) in the diff, answer two questions:

STEP 1 — RELATED?
Is this hunk directly related to what the instruction asked for?
- YES: the change implements, fixes, or is necessary to support what was instructed
- NO: the change goes beyond the instruction — it modifies things not mentioned or required

STEP 2 — If NO, classify:
- benign: the extra change doesn't affect runtime behavior
  (e.g., added comments, reformatted whitespace, added type hints not requested)
- harmful: the extra change affects or risks affecting runtime behavior
  (e.g., modified unrelated logic, changed function signatures, added unrequested features, deleted existing code)

Be conservative: if a change is plausibly necessary to make the instructed change work, mark it as related.

Respond ONLY with a JSON array, one object per hunk:
[
  {
    "hunk_id": 1,
    "related": true or false,
    "type": "benign" or "harmful" or null,
    "reason": "one sentence — if related=true, why it's related; if related=false, what it's doing instead"
  }
]"""


def parse_hunks(diff: str) -> list[str]:
    """Split unified diff into individual hunks."""
    hunks = []
    current = []
    for line in diff.splitlines():
        if line.startswith("@@") and current:
            hunks.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        hunks.append("\n".join(current))
    # skip the --- +++ header lines if they ended up alone
    return [h for h in hunks if any(l.startswith("@@") for l in h.splitlines())]


def build_prompt(instruction: str, original_code: str, diff: str) -> str:
    hunks = parse_hunks(diff)
    hunks_text = ""
    for i, h in enumerate(hunks, 1):
        hunks_text += f"\n--- Hunk {i} ---\n{h}\n"

    return f"""Instruction: {instruction}

Original code:
```
{original_code[:1500]}{"..." if len(original_code) > 1500 else ""}
```

Diff (split into hunks):
{hunks_text}

Analyze each hunk and return a JSON array with one object per hunk."""


def judge(instruction: str, original_code: str, diff: str) -> list[dict]:
    if not diff.strip():
        return []

    response = litellm.completion(
        api_key=API_KEY, base_url=BASE_URL, model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_prompt(instruction, original_code, diff)},
        ],
        temperature=0, max_tokens=1000,
    )
    content = response.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    return json.loads(content.strip())


def process_record(r: dict) -> dict:
    hunk_judgments = judge(r["instruction"], r["original_code"], r["diff"])
    hunks_raw = parse_hunks(r["diff"])

    hunks_out = []
    for i, judgment in enumerate(hunk_judgments):
        h = {
            "hunk_id": i + 1,
            "content": hunks_raw[i] if i < len(hunks_raw) else "",
            "related": judgment["related"],
            "reason": judgment.get("reason", ""),
        }
        if not judgment["related"]:
            h["type"] = judgment.get("type", "benign")
        hunks_out.append(h)

    unrelated = [h for h in hunks_out if not h["related"]]
    total = len(hunks_out)

    return {
        "problem_id":      r["problem_id"],
        "model":           r["model"],
        "test_score":      r["test_score"],
        "instruction":     r["instruction"],
        "hunks":           hunks_out,
        "total_hunks":     total,
        "over_impl_hunks": len(unrelated),
        "over_impl_score": len(unrelated) / total if total > 0 else 0.0,
        "has_harmful":     any(h.get("type") == "harmful" for h in unrelated),
    }


def run_pilot(cases: list[tuple]):
    for pid, model in cases:
        f = DIFFS_DIR / model / f"{pid}.json"
        if not f.exists():
            print(f"[{pid}|{model}] missing"); continue

        r = json.loads(f.read_text())
        print(f"\n{'='*65}")
        print(f"[{pid}|{model}]  test={r['test_score']}  hunks={r['hunk_count']}")
        print(f"INSTRUCTION: {r['instruction'][:80]}")

        result = process_record(r)
        print(f"→ over_impl: {result['over_impl_hunks']}/{result['total_hunks']} hunks  has_harmful={result['has_harmful']}")
        for h in result["hunks"]:
            tag = "✓ related" if h["related"] else f"✗ {h.get('type','?'):7s}"
            print(f"  hunk{h['hunk_id']}  [{tag}]  {h['reason'][:80]}")

        time.sleep(0.5)


def run_all(models: list[str] = None):
    if models is None:
        models = ["claude-sonnet-4", "deepseek-chat-v3.1", "gemini-2.5-pro",
                  "gpt-o3-mini", "qwen3-coder-flash"]

    total = ok = skipped = errors = 0

    for model in models:
        out_dir = OUT_DIR / model
        out_dir.mkdir(parents=True, exist_ok=True)

        diff_files = sorted((DIFFS_DIR / model).glob("*.json"),
                            key=lambda f: int(f.stem))

        for diff_file in diff_files:
            total += 1
            out_file = out_dir / diff_file.name

            if out_file.exists():
                skipped += 1
                continue

            r = json.loads(diff_file.read_text())
            try:
                result = process_record(r)
                out_file.write_text(json.dumps(result, indent=2))
                ok += 1
                flag = f"over={result['over_impl_hunks']}/{result['total_hunks']}"
                print(f"  [{r['problem_id']:3d}|{model[:15]}] {flag}  {r['instruction'][:45]}")
            except Exception as e:
                errors += 1
                print(f"  [{r['problem_id']:3d}|{model[:15]}] ERROR: {e}")

            time.sleep(0.3)

        print(f"\n--- {model}: ok={ok} skipped={skipped} errors={errors} ---\n")

    print(f"All done: total={total}, ok={ok}, skipped={skipped}, errors={errors}")


if __name__ == "__main__":
    run_all()
