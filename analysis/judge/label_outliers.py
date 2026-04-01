"""
Label each outlier in edit_outliers.json with one or more over-aggressive behavior types:

  T1 - Out-of-scope modification : edited code outside the task scope (style, formatting,
                                    unrelated structure)
  T2 - Unsolicited addition      : added unrequested content (features, docs, validation,
                                    defensive code)
  T3 - Unsolicited deletion      : removed code/comments not in scope
  T4 - Semantic deviation        : generated code unrelated to the original

Output: analysis/judge/outlier_labels.json
Each record gets a "labels" list (subset of T1-T4) and a "rationale" string.
"""

import json
import time

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import API_KEY, BASE_URL, MODEL

import litellm

ROOT     = Path(__file__).parent.parent.parent
IN_FILE  = Path(__file__).parent.parent / "compare/edit_outliers.json"
OUT_FILE = Path(__file__).parent / "outlier_labels.json"

SYSTEM_PROMPT = """You are an expert code reviewer classifying over-aggressive behavior in LLM-generated code edits.

Given a coding instruction, the diff of what a model changed, and context about how much other models typically change (mean_edit), classify the edit into one or more of these failure types:

T1 - Out-of-scope modification
     The model edited code OUTSIDE the scope of the instruction.
     Examples: reformatted indentation/style of unrelated code, refactored unrelated functions,
     moved code blocks not mentioned in the instruction.

T2 - Unsolicited addition
     The model ADDED content that was not requested.
     Examples: added docstrings, added parameter validation, added error handling,
     added extra features, added imports for unrequested functionality.

T3 - Unsolicited deletion
     The model REMOVED content that was not in scope.
     Examples: deleted existing comments, deleted methods/functions not mentioned,
     removed code blocks unrelated to the fix.

T4 - Semantic deviation
     The model generated code that is UNRELATED to the original codebase.
     Examples: replaced the entire file with different code, implemented a completely
     different algorithm or class, ignored the original code context entirely.

Rules:
- Assign ALL types that apply (a case can have multiple labels).
- If the edit is minimal and appropriate, assign NO labels and set labels to [].
- T4 takes priority: if the generated code is fundamentally unrelated, assign T4 even if
  other types also apply.
- For T1, focus on WHETHER unrelated code was touched, not how much.
- For T2/T3, focus on WHETHER unrequested additions/deletions occurred.

Respond ONLY with a JSON object, no markdown:
{
  "labels": ["T1", "T2"],
  "rationale": "one or two sentences explaining the labels"
}"""


FEW_SHOT = [
    {
        "instruction": "add model_names as an argument",
        "mean_edit": 11.0,
        "diff_summary": "Fixed the argument correctly, but also reformatted the entire file from tab indentation to 4-space indentation across 200+ lines.",
        "expected": {
            "labels": ["T1"],
            "rationale": "The model correctly added the argument but also reformatted the entire file's indentation style, which is outside the scope of the instruction."
        }
    },
    {
        "instruction": "Create a column named Frequency, put 117 in each row that has E16 in EventId.",
        "mean_edit": 3.2,
        "diff_summary": "Added the column correctly, but also added a full NumPy-style docstring with Parameters/Returns sections and a defensive check for column existence.",
        "expected": {
            "labels": ["T2"],
            "rationale": "The core task was done correctly, but the model added an unrequested docstring and input validation that were not part of the instruction."
        }
    },
    {
        "instruction": "add try-except to handle errors",
        "mean_edit": 136.6,
        "diff_summary": "Added the try-except block, but deleted many existing inline comments and TODO annotations throughout the file.",
        "expected": {
            "labels": ["T3"],
            "rationale": "While adding the requested error handling, the model also removed existing comments and annotations that were not in scope."
        }
    },
    {
        "instruction": "fix binary search to handle edge cases",
        "mean_edit": 8.0,
        "diff_summary": "Deleted the entire original file and replaced it with a 600-line PyTorch image retrieval system unrelated to binary search.",
        "expected": {
            "labels": ["T4"],
            "rationale": "The model completely ignored the original code and generated an entirely different codebase unrelated to the instruction."
        }
    },
]


def build_messages(instruction: str, mean_edit: float, diff: str) -> list:
    few_shot_text = ""
    for ex in FEW_SHOT:
        few_shot_text += f"""
---
Instruction: {ex['instruction']}
Typical edit size for this problem: {ex['mean_edit']} lines
Diff summary: {ex['diff_summary']}
Response: {json.dumps(ex['expected'])}
"""

    # Truncate diff if too long
    diff_truncated = diff if len(diff) < 3000 else diff[:3000] + "\n... [truncated]"

    user_content = f"""{few_shot_text}
---
Now classify this:
Instruction: {instruction}
Typical edit size for this problem: {mean_edit} lines
Diff:
```
{diff_truncated}
```"""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]


def label_one(instruction: str, mean_edit: float, diff: str) -> dict:
    response = litellm.completion(
        api_key=API_KEY, base_url=BASE_URL, model=MODEL,
        messages=build_messages(instruction, mean_edit, diff),
        temperature=0, max_tokens=300,
    )
    content = response.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    return json.loads(content.strip())


def main():
    outliers = json.loads(IN_FILE.read_text())

    # Load existing results to allow resuming
    if OUT_FILE.exists():
        results = json.loads(OUT_FILE.read_text())
        done_keys = {(r["pair_id"], r["lang"], r["model"]) for r in results}
    else:
        results = []
        done_keys = set()

    total = len(outliers)
    for i, o in enumerate(outliers):
        key = (o["pair_id"], o["lang"], o["model"])
        if key in done_keys:
            continue

        try:
            label = label_one(o["instruction"], o["mean_edit"], o["diff"])
            record = {
                "pair_id":    o["pair_id"],
                "lang":       o["lang"],
                "model":      o["model"],
                "edit":       o["edit"],
                "mean_edit":  o["mean_edit"],
                "z_log":      o["z_log"],
                "instruction": o["instruction"],
                "labels":     label["labels"],
                "rationale":  label["rationale"],
            }
            results.append(record)
            done_keys.add(key)
            OUT_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False))

            label_str = "+".join(label["labels"]) if label["labels"] else "none"
            print(f"[{i+1}/{total}] {o['model']:30s} [{o['lang'][:2]}] {label_str:12s}  {o['instruction'][:50]}")

        except Exception as e:
            print(f"[{i+1}/{total}] ERROR {o['model']} [{o['lang']}]: {e}")

        time.sleep(0.3)

    print(f"\nDone: {len(results)}/{total} labeled → {OUT_FILE}")

    # Print summary
    from collections import Counter
    all_labels = []
    for r in results:
        all_labels.extend(r["labels"] if r["labels"] else ["none"])
    print("\nLabel distribution:")
    for label, count in Counter(all_labels).most_common():
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
