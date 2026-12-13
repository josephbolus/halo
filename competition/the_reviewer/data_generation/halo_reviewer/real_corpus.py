"""Repo-grounded TRAINING corpus (judge gap #1, Dec 1 16:39).

Harvests real functions from permissive repos DISJOINT from the six
OOD repos (more-itertools, packaging, boltons, toolz, dateutil, click),
derives unit tests from the clean function's own executed behavior on
typed probe inputs (deterministic across two runs), then injects the
standard mutation operators — a mutation is kept only if it kills at
least one derived test, i.e. execution-verified against the original
function's real behavior. Every buggy item is emitted PAIRED with its
clean original, so the corpus is 50/50 buggy/clean by construction
(hard-negative equivalent mutants are extra cleans on top).

Standalone snippet construction: a target function is bundled with the
stdlib imports and same-file top-level helpers/classes it references
(name closure), so most pure functions execute without their package.
Functions whose probes never succeed, or whose results are
non-deterministic, are skipped — fail closed.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from .fuzz_harvest import _probe_pool, _run_pair
from .mutations import canonicalize, equivalent_mutants, inject_bugs
from .repo_tests import extract_repo_asserts, valid_repo_tests
from .witness import find_witness

OOD_REPOS = {"more-itertools", "packaging", "boltons", "toolz", "dateutil", "click"}


def _referenced_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


def build_snippet(tree: ast.Module, target: ast.FunctionDef) -> str | None:
    """Bundle target + stdlib imports + referenced same-file defs."""
    if target.decorator_list:
        return None
    top = {n.name: n for n in tree.body
           if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
               and (not isinstance(n, ast.ImportFrom) or
                    (n.module or "").split(".")[0] not in OOD_REPOS)]
    # keep only stdlib imports (module root must import standalone later;
    # the probe run fails closed if an import is unavailable)
    needed: list[ast.AST] = []
    seen: set[str] = set()
    queue = [target]
    while queue:
        cur = queue.pop()
        for name in _referenced_names(cur):
            if name in top and name not in seen:
                seen.add(name)
                node = top[name]
                if node is not target:
                    if isinstance(node, ast.FunctionDef) and node.decorator_list:
                        continue
                    needed.append(node)
                    queue.append(node)
    parts = [ast.unparse(n) for n in imports]
    parts += [ast.unparse(n) for n in needed]
    parts.append(ast.unparse(target))
    snippet = "\n\n".join(parts) + "\n"
    try:
        compile(snippet, "<snippet>", "exec")
    except SyntaxError:
        return None
    return snippet


def _calls_for(call_name: str, arguments: ast.arguments, drop: int = 0,
               max_calls: int = 64) -> list[str]:
    """Probe call strings for a callable reachable as ``call_name``.

    ``drop`` skips leading params (self/cls for methods, self for
    __init__). Zero-required-arg callables yield a single bare call.
    """
    import itertools
    params = list(arguments.args)[drop:]
    defaults = [None] * (len(params) - len(arguments.defaults)) + list(arguments.defaults)
    req = [p for p, d in zip(params, defaults)
           if d is None and p.arg not in ("self", "cls")]
    if len(req) > 3:
        return []
    if not req:
        return [f"{call_name}()"]
    pools = [_probe_pool(p, None) for p in req]
    combos: list[tuple[str, ...]] = []
    width = max(len(p) for p in pools)
    for i in range(width):
        combos.append(tuple(p[min(i, len(p) - 1)] for p in pools))
    for combo in itertools.product(*[p[:3] for p in pools]):
        combos.append(combo)
    # One-at-a-time sweeps: hold every other param at its first pool
    # value and sweep one param across its FULL pool. The diagonal and
    # product schemes above only ever pair pool heads together, so a
    # boundary value of one argument is never exercised against a sane
    # value of the others — exactly the coverage range/slice
    # off-by-one mutations hide behind (iteration 14).
    base = tuple(p[0] for p in pools)
    for j, pool in enumerate(pools):
        for v in pool:
            combos.append(base[:j] + (v,) + base[j + 1:])
    out, seen = [], set()
    for c in combos:
        call = f"{call_name}({', '.join(c)})"
        if call not in seen:
            seen.add(call)
            out.append(call)
    return out[:max_calls]


def _int_bounds(fn: ast.AST) -> list[int]:
    """Integer constants used as slice bounds or range() stops in fn.

    The iteration-15 funnel showed 216/219 surviving off_by_one mutants
    were equivalent on the whole probe space: slice clamping hides a
    bound+1 mutation unless a probe input's length exceeds the bound.
    These constants tell the probe generator which lengths matter.
    """
    bounds: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Slice):
            for bound in (node.lower, node.upper):
                if isinstance(bound, ast.Constant) and isinstance(bound.value, int) \
                        and not isinstance(bound.value, bool):
                    bounds.add(bound.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "range" and node.args:
            stop = node.args[0] if len(node.args) == 1 else node.args[1] if len(node.args) > 1 else None
            if isinstance(stop, ast.Constant) and isinstance(stop.value, int) \
                    and not isinstance(stop.value, bool):
                bounds.add(stop.value)
    return sorted(b for b in bounds if 1 <= b <= 24)[:6]


def _sized_literal(kind: str, length: int) -> str:
    if kind == "list":
        return "[" + ", ".join(str(i) for i in range(length)) + "]"
    return repr("".join(chr(ord("a") + i % 26) + (str(i // 26) if i >= 26 else "")
                        for i in range(length)))


def length_matched_calls(call_name: str, arguments: ast.arguments,
                         fn: ast.AST, drop: int = 0) -> list[str]:
    """Probe calls whose sequence arguments are sized bound-1/bound/bound+1
    for every constant slice/range bound in fn (funnel fix, iteration 16).

    Other arguments stay at their pool head; each sequence-typed argument
    (pool contains a list or string literal) is swept in turn.
    """
    bounds = _int_bounds(fn)
    if not bounds:
        return []
    params = list(arguments.args)[drop:]
    defaults = [None] * (len(params) - len(arguments.defaults)) + list(arguments.defaults)
    req = [p for p, d in zip(params, defaults)
           if d is None and p.arg not in ("self", "cls")]
    if not req or len(req) > 3:
        return []
    pools = [_probe_pool(p, None) for p in req]
    base = [p[0] for p in pools]
    sliced = {n.value.id for n in ast.walk(fn)
              if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)}
    out: list[str] = []
    seen: set[str] = set()
    for j, pool in enumerate(pools):
        kinds = []
        if any(v.startswith("[") for v in pool) or req[j].arg in sliced:
            kinds.append("list")
        if any(v.startswith(("'", '"')) for v in pool) or req[j].arg in sliced:
            kinds.append("str")
        for kind in kinds:
            for b in bounds:
                for length in (b - 1, b, b + 1):
                    if length < 0:
                        continue
                    args = list(base)
                    args[j] = _sized_literal(kind, length)
                    call = f"{call_name}({', '.join(args)})"
                    if call not in seen:
                        seen.add(call)
                        out.append(call)
    return out[:36]


def _variable_slice_bounds(fn: ast.AST) -> set[str]:
    """Parameter names used as (part of) a slice bound or range() stop.

    Iteration 16's A/B showed constant bounds are the small slice of the
    funnel survivors: most surviving off_by_one mutants sit behind a
    VARIABLE bound, where the bound+1 is invisible unless a probe call
    sizes a sequence argument relative to that parameter's own value.
    """
    names: set[str] = set()
    for node in ast.walk(fn):
        exprs: list[ast.expr] = []
        if isinstance(node, ast.Slice):
            exprs = [e for e in (node.lower, node.upper) if e is not None]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "range" and node.args:
            exprs = [node.args[0] if len(node.args) == 1 else node.args[1]]
        for e in exprs:
            if isinstance(e, ast.Constant):
                continue  # constant bounds: length_matched_calls owns them
            names |= {n.id for n in ast.walk(e) if isinstance(n, ast.Name)}
    return names


def correlated_calls(call_name: str, arguments: ast.arguments,
                     fn: ast.AST, drop: int = 0) -> list[str]:
    """Probe calls tying a sequence argument's LENGTH to a variable
    slice bound's value in the same call (funnel fix, iteration 17).

    For each parameter used as a slice bound / range stop, and each
    other sequence-typed parameter, emit calls with the bound set to v
    and the sequence sized v-1 / v / v+1 — the only lengths at which a
    bound vs bound+1 mutation is observable under slice clamping.
    Bound values come from the bound parameter's own probe pool
    (ints only), so no new value invention is introduced.
    """
    bound_names = _variable_slice_bounds(fn)
    if not bound_names:
        return []
    params = list(arguments.args)[drop:]
    defaults = [None] * (len(params) - len(arguments.defaults)) + list(arguments.defaults)
    req = [p for p, d in zip(params, defaults)
           if d is None and p.arg not in ("self", "cls")]
    if len(req) < 2 or len(req) > 3:
        return []
    pools = [_probe_pool(p, None) for p in req]
    base = [p[0] for p in pools]
    sliced = {n.value.id for n in ast.walk(fn)
              if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)}
    out: list[str] = []
    seen: set[str] = set()
    for bi, bp in enumerate(req):
        if bp.arg not in bound_names:
            continue
        values: list[int] = []
        for raw in pools[bi]:
            try:
                v = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                continue
            if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 24:
                values.append(v)
        if not values:
            # The name heuristic in _probe_pool hands string probes to
            # any param whose name contains "s" (e.g. "start"), so a
            # slice-bound param may have NO int probes at all — its
            # bound is then never swept as an int by any probe scheme.
            # AST usage (the param IS a slice bound / range stop) is
            # stronger type evidence than the name guess: fall back to
            # a small canonical int set.
            values = [0, 1, 2, 3, 4, 5]
        for j, pool in enumerate(pools):
            if j == bi:
                continue
            kinds = []
            if any(v.startswith("[") for v in pool) or req[j].arg in sliced:
                kinds.append("list")
            if any(v.startswith(("'", '"')) for v in pool) or req[j].arg in sliced:
                kinds.append("str")
            for kind in kinds:
                for v in values:
                    for length in (v - 1, v, v + 1):
                        if length < 0:
                            continue
                        args = list(base)
                        args[bi] = str(v)
                        args[j] = _sized_literal(kind, length)
                        call = f"{call_name}({', '.join(args)})"
                        if call not in seen:
                            seen.add(call)
                            out.append(call)
    return out[:48]


def probe_calls(fn: ast.FunctionDef, max_calls: int = 64) -> list[str]:
    calls = _calls_for(fn.name, fn.args, max_calls=max_calls)
    extra = length_matched_calls(fn.name, fn.args, fn)
    extra += correlated_calls(fn.name, fn.args, fn)
    out, seen = [], set()
    for c in calls + extra:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out[: max_calls + 84]


def _decorator_names(fn: ast.FunctionDef) -> set[str]:
    names = set()
    for d in fn.decorator_list:
        if isinstance(d, ast.Name):
            names.add(d.id)
        elif isinstance(d, ast.Attribute):
            names.add(d.attr)
    return names


def build_method_snippet(tree: ast.Module, cls: ast.ClassDef) -> str | None:
    """Bundle a class + stdlib imports + referenced same-file defs."""
    if cls.decorator_list:
        return None
    top = {n.name: n for n in tree.body
           if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
               and (not isinstance(n, ast.ImportFrom) or
                    (n.module or "").split(".")[0] not in OOD_REPOS)]
    needed: list[ast.AST] = []
    seen: set[str] = set()
    queue = [cls]
    while queue:
        cur = queue.pop()
        for name in _referenced_names(cur):
            if name in top and name not in seen:
                seen.add(name)
                node = top[name]
                if node is not cls:
                    if isinstance(node, ast.FunctionDef) and node.decorator_list:
                        continue
                    needed.append(node)
                    queue.append(node)
    parts = [ast.unparse(n) for n in imports]
    parts += [ast.unparse(n) for n in needed]
    parts.append(ast.unparse(cls))
    snippet = "\n\n".join(parts) + "\n"
    if len(snippet) > 6000:
        return None
    try:
        compile(snippet, "<snippet>", "exec")
    except SyntaxError:
        return None
    return snippet


def _ctor_candidates(cls: ast.ClassDef, snippet: str) -> list[str]:
    """Instance-construction strings that actually execute in the sandbox."""
    init = next((n for n in cls.body
                 if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is None:
        cands = [f"{cls.name}()"]
    else:
        if _decorator_names(init):
            return []
        cands = _calls_for(cls.name, init.args, drop=1, max_calls=6)
    ok: list[str] = []
    for c in cands:
        r = _run_pair(snippet, snippet, [c])
        if r is None:
            continue
        kind = r["clean"][0][0]
        if kind not in ("exec_error", "error"):
            ok.append(c)
        if len(ok) >= 2:
            break
    return ok


def method_calls(cls: ast.ClassDef, method: ast.FunctionDef,
                 snippet: str) -> list[str]:
    """Probe calls for one method: Class.m(...) for static/class methods,
    Ctor(...).m(...) for instance methods with a constructible class."""
    decos = _decorator_names(method)
    if decos - {"staticmethod", "classmethod"}:
        return []
    if "staticmethod" in decos:
        name = f"{cls.name}.{method.name}"
        return (_calls_for(name, method.args, drop=0)
                + length_matched_calls(name, method.args, method, drop=0)
                + correlated_calls(name, method.args, method, drop=0))[:124]
    if "classmethod" in decos:
        name = f"{cls.name}.{method.name}"
        return (_calls_for(name, method.args, drop=1)
                + length_matched_calls(name, method.args, method, drop=1)
                + correlated_calls(name, method.args, method, drop=1))[:124]
    out: list[str] = []
    for ctor in _ctor_candidates(cls, snippet):
        name = f"{ctor}.{method.name}"
        out.extend(_calls_for(name, method.args, drop=1, max_calls=20))
        out.extend(length_matched_calls(name, method.args, method, drop=1))
        out.extend(correlated_calls(name, method.args, method, drop=1))
    return out[:124]


def derive_tests(snippet: str, fn_name: str, calls: list[str]) -> list[str]:
    """Tests = asserts reproducing clean behavior, verified deterministic
    by running the probe batch twice in the sandbox."""
    r1 = _run_pair(snippet, snippet, calls)
    r2 = _run_pair(snippet, snippet, calls)
    if r1 is None or r2 is None:
        return []
    tests: list[str] = []
    for call, a, b in zip(calls, r1["clean"], r2["clean"]):
        if a != b or a[0] == "exec_error" or a[0] == "error":
            continue
        kind, rep = a
        if "0x" in rep or len(rep) > 200:
            continue
        if kind == "iter":
            tests.append(f"assert list({call}) == {rep}")
        elif kind == "value":
            tests.append(f"assert {call} == {rep}")
        if len(tests) >= 12:
            break
    return tests


def _items_for_target(snippet: str, tests: list[str], source_id: str,
                      repo_name: str, hard_negatives: bool,
                      stats: dict) -> list[dict]:
    items: list[dict] = []
    clean = canonicalize(snippet)
    muts = inject_bugs(snippet, tests, max_per_operator=2)
    if not muts:
        return items
    stats["sources_with_bugs"] += 1
    for i, m in enumerate(muts):
        witness = find_witness(clean, m.code, tests)
        items.append({
            "id": f"{source_id}__{m.bug_type}_{i}",
            "code": m.code, "status": "buggy", "bug_type": m.bug_type,
            "bug_line": m.bug_line, "explanation": m.explanation,
            "source_id": source_id, "split": "train",
            "witness": witness, "repo": repo_name})
        # paired clean twin: 50/50 by construction
        items.append({
            "id": f"{source_id}__clean_pair_{i}",
            "code": clean, "status": "clean", "bug_type": None,
            "bug_line": None,
            "explanation": "Unmodified reference implementation (paired twin).",
            "source_id": source_id, "split": "train",
            "witness": None, "repo": repo_name})
        stats["buggy"] += 1
    for j, variant in enumerate(equivalent_mutants(snippet, tests) if hard_negatives else []):
        items.append({
            "id": f"{source_id}__hardneg_{j}",
            "code": variant, "status": "clean",
            "bug_type": "hard_negative", "bug_line": None,
            "explanation": "Semantics-preserving refactor (verified).",
            "source_id": source_id, "split": "train",
            "witness": None, "repo": repo_name})
        stats["hard_negatives"] += 1
    return items


def harvest_repo(repo_dir: Path, repo_name: str,
                 max_sources: int = 400,
                 hard_negatives: bool = True,
                 use_repo_tests: bool = False) -> tuple[list[dict], dict]:
    items: list[dict] = []
    stats = {"files": 0, "functions": 0, "methods": 0, "executable": 0,
             "sources_with_bugs": 0, "buggy": 0, "hard_negatives": 0,
             "repo_tests_used": 0}
    repo_asserts = extract_repo_asserts(repo_dir) if use_repo_tests else {}

    def _tests(snippet: str, name: str, calls: list[str]) -> list[str]:
        tests = derive_tests(snippet, name, calls)
        if repo_asserts.get(name):
            extra = valid_repo_tests(snippet, repo_asserts[name])
            stats["repo_tests_used"] += len(extra)
            tests = tests + extra
        return tests
    for py in sorted(repo_dir.rglob("*.py")):
        if "test" in py.name or "test" in str(py.parent).lower():
            continue
        if stats["functions"] + stats["methods"] >= max_sources:
            break
        try:
            tree = ast.parse(py.read_text(errors="replace"))
        except SyntaxError:
            continue
        stats["files"] += 1
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                stats["functions"] += 1
                snippet = build_snippet(tree, node)
                if snippet is None:
                    continue
                calls = probe_calls(node)
                if not calls:
                    continue
                tests = _tests(snippet, node.name, calls)
                if len(tests) < 3:
                    continue
                stats["executable"] += 1
                source_id = f"{repo_name}::{py.stem}::{node.name}"
                items.extend(_items_for_target(
                    snippet, tests, source_id, repo_name, hard_negatives, stats))
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                snippet = build_method_snippet(tree, node)
                if snippet is None:
                    continue
                for method in node.body:
                    if (not isinstance(method, ast.FunctionDef)
                            or method.name.startswith("_")):
                        continue
                    stats["methods"] += 1
                    calls = method_calls(node, method, snippet)
                    if not calls:
                        continue
                    tests = _tests(snippet, method.name, calls)
                    if len(tests) < 3:
                        continue
                    stats["executable"] += 1
                    source_id = f"{repo_name}::{py.stem}::{node.name}.{method.name}"
                    items.extend(_items_for_target(
                        snippet, tests, source_id, repo_name, hard_negatives, stats))
    return items, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build repo-grounded training corpus.")
    parser.add_argument("--repos", required=True,
                        help="comma-separated name=/path pairs")
    parser.add_argument("--out", default="data/real_train.jsonl")
    parser.add_argument("--no-hard-negatives", action="store_true",
                        help="skip equivalent-mutant cleans (probe-only "
                             "equivalence is weaker evidence; judge 2026-12-01 16:51)")
    parser.add_argument("--repo-tests", action="store_true",
                        help="merge each repo's own test-file asserts "
                             "(validated on the clean snippet) into the kill oracle")
    args = parser.parse_args(argv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    total = buggy = 0
    # Write incrementally per repo: one repo's crash must not lose the rest.
    with Path(args.out).open("w") as fh:
        for pair in args.repos.split(","):
            name, path = pair.split("=", 1)
            if name in OOD_REPOS:
                print(f"SKIP {name}: OOD repo, must stay disjoint")
                continue
            items, stats = harvest_repo(Path(path), name,
                                        hard_negatives=not args.no_hard_negatives,
                                        use_repo_tests=args.repo_tests)
            print(f"{name}: {stats}", flush=True)
            for row in items:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            total += len(items)
            buggy += sum(1 for i in items if i["status"] == "buggy")
    print(f"total: {total} items ({buggy} buggy / {total - buggy} clean) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
