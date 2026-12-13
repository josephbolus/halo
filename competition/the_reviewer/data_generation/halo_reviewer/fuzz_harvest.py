"""Differential fuzzing gate for harvested history diffs (queue #1).

The doctest gate (verify_harvest.py) verified only 2/293 candidates:
most real functions have no doctest call examples. This gate needs no
docs: for every signature-identical single-function diff it generates
candidate inputs (seeded by doctest calls when present, plus typed
probes inferred from parameter names/defaults/annotations), executes
them in ONE sandboxed subprocess per candidate on both versions, and:

- a diverging input -> the candidate is a verified real bug; the
  shortest diverging call is kept as its execution-verified witness;
- no divergence across the whole probe set -> for refactor-kind
  candidates, evidence (not proof) of a real-world hard negative.

Fail closed everywhere: unparseable code, exec errors on the clean
version, timeouts and sandbox crashes all leave the candidate
unverified. Generator results are materialized with list() in the
child so iterator-returning functions compare by value.
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import subprocess
import sys
from pathlib import Path

from .verify_harvest import _call_examples, _signature

_CHILD = r"""
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))

def norm(v):
    if hasattr(v, "__next__"):
        return ["iter", repr(list(v))]
    return ["value", repr(v)]

def run(code, calls):
    ns = {}
    try:
        exec(compile(code, "<candidate>", "exec"), ns)
    except BaseException as e:
        return [["exec_error", type(e).__name__]] * len(calls)
    out = []
    for call in calls:
        try:
            out.append(norm(eval(compile(call, "<probe>", "eval"), ns)))
        except BaseException as e:
            out.append(["error", type(e).__name__])
    return out

payload = json.loads(sys.stdin.read())
out = {"clean": run(payload["clean"], payload["calls"]),
       "buggy": run(payload["buggy"], payload["calls"])}
sys.stdout.write(json.dumps(out))
"""

_INT_PROBES = [0, 1, -1, 2, 3, 10, -10]
_STR_PROBES = ["", "a", "ab", "aab", "hello", "a b c"]
_LIST_PROBES = ["[]", "[1]", "[1, 2]", "[3, 1, 2]", "[1, 1, 2]", "['a', 'b']", "[0, -1, 5]"]


def _probe_pool(param: ast.arg, default: ast.expr | None) -> list[str]:
    name = param.arg.lower()
    ann = ast.unparse(param.annotation) if param.annotation else ""
    if default is not None:
        try:
            d = ast.literal_eval(default)
        except (ValueError, SyntaxError):
            d = None
        if isinstance(d, bool):
            return ["True", "False"]
        if isinstance(d, int):
            return [repr(x) for x in (d, 0, 1, -1, d + 1, d - 1)]
        if isinstance(d, str):
            return [repr(x) for x in (d, "", "a", "ab")]
        if d is None:
            return ["None", "0", "1", "'a'", "[1, 2]"]
    if "str" in ann or any(k in name for k in ("s", "text", "string", "word", "name", "sep", "prefix", "suffix")) and "list" not in ann:
        return [repr(x) for x in _STR_PROBES] if name not in ("n", "size", "count") else [str(x) for x in _INT_PROBES]
    if "list" in ann or "Iterable" in ann or any(k in name for k in ("iterable", "items", "seq", "lst", "arr", "values", "data")):
        return list(_LIST_PROBES)
    if "int" in ann or name in ("n", "size", "count", "k", "limit", "num", "index", "start", "stop", "step"):
        return [str(x) for x in _INT_PROBES]
    return [repr(x) for x in (0, 1, "a", [1, 2], "ab", None, True)]


def generate_calls(clean_code: str, max_calls: int = 120) -> list[str]:
    try:
        fn = ast.parse(clean_code).body[0]
    except (SyntaxError, IndexError):
        return []
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    calls: list[str] = [src for src, _ in _call_examples(clean_code)]
    params = list(fn.args.args)
    defaults = [None] * (len(params) - len(fn.args.defaults)) + list(fn.args.defaults)
    required = [p for p, d in zip(params, defaults) if d is None and p.arg not in ("self", "cls")]
    optional = [(p, d) for p, d in zip(params, defaults) if d is not None]
    pools = [_probe_pool(p, None) for p in required]
    combos: list[tuple[str, ...]] = []
    if pools:
        # diagonal + pairwise-ish sweep, capped
        width = max(len(p) for p in pools)
        for i in range(width):
            combos.append(tuple(p[min(i, len(p) - 1)] for p in pools))
        for combo in itertools.product(*[p[:3] for p in pools]):
            combos.append(combo)
    else:
        combos = [()]
    seen: set[str] = set()
    for combo in combos:
        args = list(combo)
        # also try filling the first optional arg with a probe
        variants = [args]
        if optional:
            p0, d0 = optional[0]
            for extra in _probe_pool(p0, d0)[:2]:
                variants.append(args + [extra])
        for v in variants:
            call = f"{fn.name}({', '.join(v)})"
            if call not in seen:
                seen.add(call)
                calls.append(call)
    return calls[:max_calls]


def _run_pair(clean: str, buggy: str, calls: list[str], timeout: float = 8.0):
    payload = json.dumps({"clean": clean, "buggy": buggy, "calls": calls})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _CHILD], input=payload,
            capture_output=True, text=True, timeout=timeout,
            env={"PATH": "/usr/bin:/bin"})
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def fuzz_candidate(cand: dict) -> dict | None:
    """Promote a candidate with a fuzz-found witness, or None."""
    clean = cand.get("clean_code")
    buggy = cand.get("code")
    if not clean or not buggy or cand.get("kind") not in ("bugfix", "refactor"):
        return None
    sig = _signature(clean)
    if sig is None or sig != _signature(buggy):
        return None
    calls = generate_calls(clean)
    if not calls:
        return None
    res = _run_pair(clean, buggy, calls)
    if res is None:
        return None
    diverging = []
    for call, cr, br in zip(calls, res["clean"], res["buggy"]):
        if cr[0] == "exec_error" or " object at 0x" in cr[1]:
            continue
        if cr != br:
            diverging.append(call)
    if diverging:
        from .sandbox import verify_witness_sandboxed

        witness = min(diverging, key=len)
        # The eval harness verifies witnesses with sandbox.py, which does
        # not materialize iterators: prefer a witness form that the
        # harness itself re-verifies (list(...) wrap for generators).
        if not verify_witness_sandboxed(clean, buggy, witness):
            wrapped = f"list({witness})"
            if verify_witness_sandboxed(clean, buggy, wrapped):
                witness = wrapped
            else:
                return None  # fuzzer-only divergence the harness can't score
        return {**cand, "verified": True, "witness": witness,
                "verify_method": "differential_fuzz_sandboxed",
                "status": "buggy", "kind": "bugfix"}
    if cand.get("kind") == "refactor":
        return {**cand, "verified": False, "fuzz_no_divergence": True,
                "verify_method": "differential_fuzz_sandboxed"}
    return None


def fuzz_file(rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    verified, negatives, stats = [], [], {"candidates": 0, "verified": 0, "no_divergence": 0}
    for cand in rows:
        if not cand.get("clean_code"):
            continue
        stats["candidates"] += 1
        got = fuzz_candidate(cand)
        if got is None:
            continue
        if got.get("verified"):
            key = (got.get("function"), got.get("witness"))
            if key in {(v.get("function"), v.get("witness")) for v in verified}:
                stats["dupes_skipped"] = stats.get("dupes_skipped", 0) + 1
                continue
            verified.append(got)
            stats["verified"] += 1
        elif got.get("fuzz_no_divergence"):
            negatives.append(got)
            stats["no_divergence"] += 1
    return verified, negatives, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Differential-fuzz harvest candidates.")
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--negatives-out")
    args = parser.parse_args(argv)
    rows = [json.loads(l) for l in Path(args.inp).read_text().splitlines() if l.strip()]
    verified, negatives, stats = fuzz_file(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w") as fh:
        for row in verified:
            fh.write(json.dumps(row) + "\n")
    if args.negatives_out:
        with Path(args.negatives_out).open("w") as fh:
            for row in negatives:
                fh.write(json.dumps(row) + "\n")
    print(f"candidates with both versions: {stats['candidates']}, "
          f"fuzz-verified buggy: {stats['verified']}, "
          f"no-divergence negatives: {stats['no_divergence']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
