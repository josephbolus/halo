"""Prompt / output schema for The Reviewer (proof-carrying review).

The model receives one Python function and must return exactly one JSON
object -- no prose, no markdown fence:

    clean: {"verdict": "clean", "line": null, "bug_type": null,
            "witness": null, "reason": "no bug found"}
    buggy: {"verdict": "buggy", "line": 4, "bug_type": "off_by_one",
            "witness": "reverse_words('a b')",
            "reason": "range stop excludes the first word"}

`witness` is the judge's proof-carrying move: a single call expression
that behaves differently on the clean reference vs the buggy code. It is
execution-verifiable (see witness.py) with zero LLM-judge circularity.
parse_review() is strict on purpose: anything malformed is a format
failure, never silently coerced.
"""
from __future__ import annotations
import ast, json

BUG_TYPES = ["off_by_one","swapped_comparison","inverted_boolean","wrong_variable","swapped_arithmetic","missing_return","wrong_constant"]
FIELDS = {"verdict","line","bug_type","witness","reason"}

PROMPT_TEMPLATE = """You are a meticulous code reviewer. The Python function below may contain exactly one subtle, behavior-changing bug, or it may be clean.

Return ONLY one JSON object with exactly these fields:
- "verdict": "clean" or "buggy"
- "line": 1-based line number of the bug, or null if clean
- "bug_type": one of {bug_types}, or null if clean
- "witness": if buggy, a single call expression (e.g. func(1, 2)) whose result differs between the correct and buggy behavior; null if clean
- "reason": one short sentence (max 200 chars)

```python
{code}```
JSON:"""

def build_prompt(code: str) -> str:
    return PROMPT_TEMPLATE.format(bug_types=", ".join(BUG_TYPES), code=code.rstrip("\n"))


# --- Gate 1 fix (Dec 4, judge 19:22): numbered-line prompt representation ---
# The plain prompt above is the ckpt-198 contract and is NOT changed. The
# numbered variant is the representation fix for the OOD line-grounding
# collapse: every line carries its 1-based number, so the model reads the
# line number off the prefix instead of counting lines in long functions
# (OOD median 33 lines, max 129, vs frozen median 6). Numbers produced
# under this prompt are a NEW contract — never mix them with ckpt-198
# numbers in one table. See halo_reviewer/line_grounding.py.
PROMPT_TEMPLATE_NUMBERED = """You are a meticulous code reviewer. The Python function below may contain exactly one subtle, behavior-changing bug, or it may be clean. Every line is prefixed with its 1-based line number as "N | code"; the "line" you report is that prefix number.

Return ONLY one JSON object with exactly these fields:
- "verdict": "clean" or "buggy"
- "line": 1-based line number of the bug (the prefix number), or null if clean
- "bug_type": one of {bug_types}, or null if clean
- "witness": if buggy, a single call expression (e.g. func(1, 2)) whose result differs between the correct and buggy behavior; null if clean
- "reason": one short sentence (max 200 chars)

```python
{code}```
JSON:"""


def build_prompt_numbered(code: str) -> str:
    from halo_reviewer.line_grounding import numbered_code

    return PROMPT_TEMPLATE_NUMBERED.format(
        bug_types=", ".join(BUG_TYPES), code=numbered_code(code)
    )

def parse_review(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        raise ValueError("format: markdown fence not allowed")
    try:
        obj = json.loads(t)
    except Exception as e:
        raise ValueError(f"format: not a single JSON object: {e}") from e
    if not isinstance(obj, dict) or set(obj) != FIELDS:
        raise ValueError(f"format: fields must be exactly {sorted(FIELDS)}")
    v = obj["verdict"]
    if v not in ("clean","buggy"):
        raise ValueError("verdict must be clean|buggy")
    reason = obj["reason"]
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 200 or "\n" in reason:
        raise ValueError("reason must be one line, 1-200 chars")
    if v == "clean":
        if obj["line"] is not None or obj["bug_type"] is not None or obj["witness"] is not None:
            raise ValueError("clean verdict requires line/bug_type/witness = null")
    else:
        if not isinstance(obj["line"], int) or isinstance(obj["line"], bool) or obj["line"] < 1:
            raise ValueError("buggy verdict requires integer line >= 1")
        if obj["bug_type"] not in BUG_TYPES:
            raise ValueError(f"bug_type must be one of {BUG_TYPES}")
        w = obj["witness"]
        if not isinstance(w, str) or not w.strip():
            raise ValueError("buggy verdict requires a witness call string")
        try:
            parsed = ast.parse(w.strip(), mode="eval")
        except SyntaxError as e:
            raise ValueError(f"witness is not a valid expression: {e}") from e
        if not isinstance(parsed.body, ast.Call):
            raise ValueError("witness must be a single call expression")
    return obj

def format_target(item: dict, witness: str | None = None) -> str:
    if item["status"] == "clean":
        obj = {"verdict":"clean","line":None,"bug_type":None,"witness":None,"reason":"no bug found"}
    else:
        obj = {"verdict":"buggy","line":item["bug_line"],"bug_type":item["bug_type"],"witness":witness,"reason":item["explanation"]}
    return json.dumps(obj, sort_keys=False)


FEWSHOT_HEADER = """The examples below show the exact output format. Study them, then review the final function the same way.

"""

def build_fewshot_prompt(code: str, examples: list[tuple[str, str]]) -> str:
    """Schema-guided few-shot prompt (judge gap #3, Dec 2 05:21 pass).

    `examples` are (code, target_json) pairs that MUST come from the
    training split only -- never from any eval item. The final block is
    the standard zero-shot prompt for `code`, so the only difference
    from build_prompt() is the worked examples: any score gap between
    the two isolates schema compliance from detection ability.
    """
    if not examples:
        raise ValueError("few-shot prompt requires at least one example")
    parts = [FEWSHOT_HEADER]
    for ex_code, ex_target in examples:
        parts.append("Example:\n```python\n" + ex_code.rstrip("\n") + "\n```\nJSON: " + ex_target + "\n\n")
    parts.append("Now review this function:\n" + build_prompt(code))
    return "".join(parts)
