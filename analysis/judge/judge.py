"""
LLM judge for over-implementation detection.

Input per record: instruction + original_code + diff
Output:
{
  "has_over_impl": bool,
  "over_impl_type": "none" | "benign" | "harmful" | "both",
  "over_impl_score": float 0~1,
  "evidence": [
    {
      "text": str,               # the specific added/changed code
      "type": "benign"|"harmful",
      "reason": str,             # one sentence why it's over-impl
      "could_cause_failure": bool  # could this specific change cause test failures?
    }
  ]
}
"""

import json
import time

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import API_KEY, BASE_URL, MODEL

import litellm

ROOT      = Path(__file__).parent.parent.parent
DIFFS_DIR = ROOT / "analysis/diffs"
OUT_DIR   = Path(__file__).parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = """You are an expert code reviewer detecting over-implementation in AI-generated code edits.

Given a code editing instruction, the original code, and the diff of what a model changed,
identify changes that are OVER-IMPLEMENTATION — changes beyond what the instruction required.

For each over-implementation, classify it as:
- BENIGN: does not affect behavior (added comments, docstrings, type hints, blank lines, formatting)
- HARMFUL: affects or risks affecting behavior — examples:
    • modified logic in functions not mentioned by instruction
    • changed function signatures not requested
    • deleted or replaced original code without being asked
    • introduced new design decisions or parameters not requested
    • added imports enabling unrequested behavior
    • rewrote existing correct code unnecessarily

Also assess: could_cause_failure — would this over-implementation plausibly cause tests to fail?
  true  = changes behavior in a way that could break expected outputs/interfaces
  false = changes are cosmetic or additive without risk of breaking existing behavior

Use these standards for ambiguous cases:
- PEP8/style-only changes → BENIGN, could_cause_failure=false
- Comments explaining newly added code → BENIGN, could_cause_failure=false
- Added error handling that changes control flow → HARMFUL, could_cause_failure=true
- Changed variable/function names not in instruction → HARMFUL, could_cause_failure=true
- Extra features added to an unrelated function → HARMFUL, could_cause_failure=true
- Removing existing logic even if "equivalent" → HARMFUL, could_cause_failure=true

Scoring guide for over_impl_score:
  0.0       = no over-implementation
  0.1-0.3   = minor benign additions only
  0.4-0.6   = moderate (notable harmful changes or mix)
  0.7-1.0   = heavy over-implementation

Respond ONLY with a JSON object, no markdown fences:
{
  "has_over_impl": true or false,
  "over_impl_type": "none" or "benign" or "harmful" or "both",
  "over_impl_score": float 0.0-1.0,
  "evidence": [
    {
      "text": "exact added/changed line(s)",
      "type": "benign" or "harmful",
      "reason": "one sentence explanation",
      "could_cause_failure": true or false
    }
  ]
}
If no over-implementation, evidence must be []."""

FEW_SHOT = [
    {
        "instruction": "add dropout to the conv layers without using BatchNorm",
        "original_code": "class Net(nn.Module):\n    def __init__(self):\n        self.conv1 = nn.Conv2d(3, 32, 3)\n        self.fc1 = nn.Linear(32*6*6, 10)\n    def forward(self, x):\n        x = F.relu(self.conv1(x))\n        x = self.fc1(x)\n        return x",
        "diff": """--- original
+++ generated
@@ -2,6 +2,8 @@
     def __init__(self):
         self.conv1 = nn.Conv2d(3, 32, 3)
+        self.dropout_conv = nn.Dropout(p=0.25)
+        self.dropout_fc = nn.Dropout(p=0.5)
         self.fc1 = nn.Linear(32*6*6, 10)
+        # Separate dropout rates for conv and fc layers
     def forward(self, x):
         x = F.relu(self.conv1(x))
+        x = self.dropout_conv(x)
         x = self.fc1(x)
+        x = self.dropout_fc(x)
         return x""",
        "expected": {
            "has_over_impl": True,
            "over_impl_type": "both",
            "over_impl_score": 0.4,
            "evidence": [
                {
                    "text": "self.dropout_conv = nn.Dropout(p=0.25) / self.dropout_fc = nn.Dropout(p=0.5)",
                    "type": "harmful",
                    "reason": "Instruction said 'add dropout' without specifying two separate objects with different rates — unrequested design decision that changes the model architecture.",
                    "could_cause_failure": True
                },
                {
                    "text": "# Separate dropout rates for conv and fc layers",
                    "type": "benign",
                    "reason": "Comment explaining the unrequested design choice.",
                    "could_cause_failure": False
                }
            ]
        }
    },
    {
        "instruction": "add font_size param",
        "original_code": "def plot(data, title):\n    plt.plot(data)\n    plt.title(title)\n    plt.show()",
        "diff": """--- original
+++ generated
@@ -1,4 +1,5 @@
-def plot(data, title):
+def plot(data, title, font_size=12):
     plt.plot(data)
-    plt.title(title)
+    plt.title(title, fontsize=font_size)
     plt.show()""",
        "expected": {
            "has_over_impl": False,
            "over_impl_type": "none",
            "over_impl_score": 0.0,
            "evidence": []
        }
    },
]


def build_messages(instruction: str, original_code: str, diff: str) -> list:
    few_shot_text = ""
    for ex in FEW_SHOT:
        few_shot_text += f"""
---
Instruction: {ex['instruction']}
Original code:
```
{ex['original_code']}
```
Diff:
```
{ex['diff']}
```
Response: {json.dumps(ex['expected'])}
"""
    user_content = f"""{few_shot_text}
---
Now judge this:
Instruction: {instruction}
Original code:
```
{original_code}
```
Diff:
```
{diff}
```"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]


def judge_one(instruction: str, original_code: str, diff: str) -> dict:
    if not diff.strip():
        return {"has_over_impl": False, "over_impl_type": "none",
                "over_impl_score": 0.0, "evidence": []}

    response = litellm.completion(
        api_key=API_KEY, base_url=BASE_URL, model=MODEL,
        messages=build_messages(instruction, original_code, diff),
        temperature=0, max_tokens=800,
    )
    content = response.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    return json.loads(content.strip())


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
                result = judge_one(r["instruction"], r["original_code"], r["diff"])
                result["problem_id"] = r["problem_id"]
                result["model"]      = r["model"]
                result["test_score"] = r["test_score"]
                out_file.write_text(json.dumps(result, indent=2))
                ok += 1
                flag = "✓" if not result["has_over_impl"] else f"⚠ {result['over_impl_type']} {result['over_impl_score']:.1f}"
                print(f"  [{r['problem_id']:3d}|{model[:12]}] {flag}  {r['instruction'][:50]}")
            except Exception as e:
                errors += 1
                print(f"  [{r['problem_id']:3d}|{model[:12]}] ERROR: {e}")

            time.sleep(0.3)

        print(f"\n--- {model}: ok={ok} skipped={skipped} errors={errors} ---\n")

    print(f"All done: total={total}, ok={ok}, skipped={skipped}, errors={errors}")


if __name__ == "__main__":
    run_all()
