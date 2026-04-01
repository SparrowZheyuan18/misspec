"""
LLM-based specification level annotation for EditBench (English, 85 problems).

Scores each instruction along three dimensions:
  what  (0/1): Is it clear WHAT needs to change?
  where (0/1): Is it clear WHERE in the code to change? (function/variable/line specified)
  how   (0/1): Is it clear HOW to implement it? (specific API, value, constraint, approach)

Overall level:
  L1 (underspecified):   what=0
  L2 (partial):          what=1, where=0, how=0
  L3 (well-specified):   what=1, AND (where=1 OR how=1)

Output per problem: analysis/spec_labels/{problem_id}.json
"""

import json
import time
from pathlib import Path

import litellm

API_KEY  = "sk-XtjDJWv5ofOmVCNlytZ7aQ"
BASE_URL = "https://ai-gateway.andrew.cmu.edu/"
MODEL    = "openai/wine-claude-sonnet-4-5"

ROOT     = Path(__file__).parent.parent.parent
DATA     = ROOT / "data/editbench"
OUT_DIR  = Path(__file__).parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = """You are an expert at analyzing code editing instructions.
Your task is to evaluate how well-specified a code editing instruction is,
given the original code it refers to.

You will score the instruction on three binary dimensions:

- what  (0 or 1): Is it clear WHAT needs to change?
    0 = vague/generic (e.g., "fix", "debug", "implement it", "do this", raw traceback)
    1 = a specific type of change is stated (add X, remove Y, replace Z, rewrite as W)

- where (0 or 1): Is it clear WHERE in the code to make the change?
    0 = no location hint (no function name, variable name, or line reference)
    1 = a specific code location is named or implied (e.g., "in the forward() method",
        "the hard-coded 2", "the `font_size` parameter")

- how   (0 or 1): Is it clear HOW to implement the change?
    0 = no implementation details (no specific API, algorithm, value, or constraint given)
    1 = specific implementation details given (e.g., "use pandas rolling()", "p=0.5",
        "without BatchNorm", "within 2% of 50%", specific return format)

Derive the overall level:
  L1: what=0
  L2: what=1, where=0, how=0
  L3: what=1, AND (where=1 OR how=1)

Respond ONLY with a JSON object in this exact format:
{
  "what": 0 or 1,
  "where": 0 or 1,
  "how": 0 or 1,
  "level": "L1" or "L2" or "L3",
  "reason": "one sentence explaining the key factor that determined the level"
}"""

FEW_SHOT = [
    {
        "instruction": "fix",
        "original_code": "def foo(x):\n    return x * 2\n",
        "expected": {"what": 0, "where": 0, "how": 0, "level": "L1",
                     "reason": "Single-word instruction with no indication of what is wrong or where."}
    },
    {
        "instruction": "add error catching",
        "original_code": "def fetch(url):\n    r = requests.get(url)\n    return r.json()\n",
        "expected": {"what": 1, "where": 0, "how": 0, "level": "L2",
                     "reason": "Clear that try/except should be added, but no specific location or error type specified."}
    },
    {
        "instruction": "replace the hard coded 2 with the number of results_df columns",
        "original_code": "results_df.iloc[:, :2]\n",
        "expected": {"what": 1, "where": 1, "how": 1, "level": "L3",
                     "reason": "Specifies exactly what (replace 2), where (the hardcoded literal), and how (results_df.shape[1] or len)."}
    },
]


def build_user_message(instruction: str, original_code: str) -> str:
    # Build few-shot examples inline
    examples = ""
    for ex in FEW_SHOT:
        examples += f"""
Example:
Instruction: {ex['instruction']}
Original code:
```
{ex['original_code']}
```
Response: {json.dumps(ex['expected'])}
"""
    return f"""{examples}
Now annotate this one:
Instruction: {instruction}
Original code:
```
{original_code}
```"""


def annotate(instruction: str, original_code: str) -> dict:
    response = litellm.completion(
        api_key=API_KEY,
        base_url=BASE_URL,
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_user_message(instruction, original_code)},
        ],
        temperature=0,
        max_tokens=200,
    )
    content = response.choices[0].message.content.strip()
    # Strip markdown code fences if present
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    return json.loads(content.strip())


def main():
    # Load English non-test problems
    exclude = set(range(110, 133))
    problems = {}
    with open(DATA / "complete.jsonl") as f:
        for line in f:
            p = json.loads(line)
            if p["natural_language"] == "english" and p["problem_id"] not in exclude:
                problems[p["problem_id"]] = p

    print(f"Problems to annotate: {len(problems)}")

    ok = skipped = errors = 0
    for pid in sorted(problems):
        out_file = OUT_DIR / f"{pid}.json"
        if out_file.exists():
            skipped += 1
            continue

        p = problems[pid]
        try:
            result = annotate(p["instruction"], p["original_code"])
            result["problem_id"]  = pid
            result["instruction"] = p["instruction"]
            out_file.write_text(json.dumps(result, indent=2))
            ok += 1
            print(f"  [{pid:3d}] {result['level']}  what={result['what']} where={result['where']} how={result['how']}  | {p['instruction'][:60]}")
        except Exception as e:
            errors += 1
            print(f"  [{pid:3d}] ERROR: {e}")

        time.sleep(0.3)  # gentle rate limiting

    print(f"\nDone: annotated={ok}, cached={skipped}, errors={errors}")


if __name__ == "__main__":
    main()
