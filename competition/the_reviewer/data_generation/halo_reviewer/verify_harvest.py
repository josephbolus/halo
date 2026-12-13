"""Execution gate for harvested bug-fix candidates (queue #1, Dec 1 2026).

``harvest.py`` candidates carry ``verified: False`` on purpose: a commit
message saying "fix" proves nothing (the first more-itertools hit was a
documentation edit). This module promotes a candidate only when the
function's *own documented behavior* proves the bug:

- doctest examples are extracted from the post-fix (clean) docstring;
- each example that is a single call expression is executed, in the
  subprocess sandbox, on both the pre-fix (buggy) and post-fix (clean)
  function;
- the candidate is verified iff some example's result on the clean code
  matches its documented expected output AND differs on the buggy code.
  That example is stored as the item's execution-verified witness —
  the same proof-carrying standard as the synthetic dataset.
- the function's signature must be identical in both versions: a
  witness that only differs because the pre-fix code lacks a newly
  added parameter proves a feature addition, not a bug (the first real
  run verified 8 candidates, 6 of them exactly this artifact).

Anything else — no doctests, unresolvable names (the function needs its
module's imports), generator reprs with addresses, expected tracebacks,
timeouts — stays unverified. The gate is deliberately strict: a small
verified real-world set beats a large unverified one.

Usage:
    python -m halo_reviewer.verify_harvest \
        --in data/harvest_more-itertools.jsonl \
        --out data/ood_verified.jsonl
"""
from __future__ import annotations

import argparse
import ast
import doctest
import json
import subprocess
import sys
from pathlib import Path

_CHILD = r"""
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))

def run(code, calls):
    ns = {}
    try:
        exec(compile(code, "<candidate>", "exec"), ns)
    except BaseException as e:
        return [["error", type(e).__name__]] * len(calls)
    out = []
    for call in calls:
        try:
            result = eval(compile(call, "<example>", "eval"), ns)
            out.append(["value", repr(result)])
        except BaseException as e:
            out.append(["error", type(e).__name__])
    return out

payload = json.loads(sys.stdin.read())
out = {"clean": run(payload["clean"], payload["calls"]),
       "buggy": run(payload["buggy"], payload["calls"])}
sys.stdout.write(json.dumps(out))
"""


def _call_examples(code: str) -> list[tuple[str, str]]:
    """(source, want) doctest examples that are single call expressions."""
    try:
        tree = ast.parse(code)
        doc = ast.get_docstring(tree.body[0]) if tree.body else None
    except SyntaxError:
        return []
    if not doc:
        return []
    try:
        examples = doctest.DocTestParser().get_examples(doc)
    except ValueError:  # malformed docstring in the wild: no usable examples
        return []
    out: list[tuple[str, str]] = []
    for ex in examples:
        src = ex.source.strip()
        want = ex.want.strip()
        if not want or want.startswith("Traceback"):
            continue
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            continue
        if isinstance(tree.body, ast.Call):
            out.append((src, want))
    return out


def _run_pair(clean: str, buggy: str, calls: list[str], timeout: float = 6.0):
    payload = json.dumps({"clean": clean, "buggy": buggy, "calls": calls})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _CHILD],
            input=payload, capture_output=True, text=True,
            timeout=timeout, env={"PATH": "/usr/bin:/bin"},
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def _signature(code: str):
    try:
        fn = ast.parse(code).body[0]
    except (SyntaxError, IndexError):
        return None
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    a = fn.args
    return (
        [x.arg for x in a.args],
        [x.arg for x in a.kwonlyargs],
        bool(a.vararg),
        bool(a.kwarg),
    )


def verify_candidate(cand: dict) -> dict | None:
    """Return a promoted copy of a bug-fix candidate, or None."""
    if cand.get("kind") != "bugfix" or not cand.get("clean_code"):
        return None
    sig_clean = _signature(cand["clean_code"])
    if sig_clean is None or sig_clean != _signature(cand["code"]):
        return None  # signature changed: feature evolution, not a bug fix
    examples = _call_examples(cand["clean_code"])
    if not examples:
        return None
    calls = [src for src, _ in examples]
    res = _run_pair(cand["clean_code"], cand["code"], calls)
    if res is None:
        return None
    for (src, want), clean_r, buggy_r in zip(examples, res["clean"], res["buggy"]):
        if clean_r[0] != "value" or " object at 0x" in clean_r[1]:
            continue
        if clean_r[1] != want:  # clean code must match its own docs
            continue
        if buggy_r != clean_r:  # and the buggy code must differ
            return {
                **cand,
                "verified": True,
                "witness": src,
                "verify_method": "doctest_differential_sandboxed",
            }
    return None


def verify_file(rows: list[dict]) -> tuple[list[dict], dict]:
    promoted: list[dict] = []
    stats = {"bugfix_candidates": 0, "with_call_examples": 0, "verified": 0}
    for cand in rows:
        if cand.get("kind") != "bugfix":
            continue
        stats["bugfix_candidates"] += 1
        if cand.get("clean_code") and _call_examples(cand["clean_code"]):
            stats["with_call_examples"] += 1
        got = verify_candidate(cand)
        if got is not None:
            promoted.append(got)
            stats["verified"] += 1
    return promoted, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execution-verify harvest candidates.")
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(l) for l in Path(args.inp).read_text().splitlines() if l.strip()]
    promoted, stats = verify_file(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for row in promoted:
            fh.write(json.dumps(row) + "\n")
    print(f"bug-fix candidates: {stats['bugfix_candidates']}, "
          f"with doctest call examples: {stats['with_call_examples']}, "
          f"execution-verified: {stats['verified']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
