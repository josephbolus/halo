"""off_by_one funnel diagnostic (judge prescription, 2026-12-01 19:21).

Counts only — no probe/operator changes. For every source in the real
corpus, reconstruct the exact derived-test oracle the harvester used,
then walk the off_by_one funnel stage by stage:

    eligible AST sites -> mutants generated -> killed / survived,
    with survivor reasons.

Questions it answers (the judge's, verbatim in spirit):
- How many eligible range/slice sites exist across the corpus sources,
  vs the handful of off_by_one items that survived into the dataset?
- When a mutant dies, does it die by a *value* difference or only by
  raising an exception (exception-as-witness handling)?
- When a mutant survives the derived tests, does a distinguishing
  input exist among the probe calls the oracle never asserted on
  (oracle gap), or is it equivalent on the whole probe space?
- Are sites being lost to comparison contexts (</<= bucketing)?

Usage:
    python -m halo_reviewer.funnel [--data data/real_train.jsonl]
                                   [--out data/funnel_offbyone.json]
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
from collections import Counter
from pathlib import Path

from .mutations import (
    _candidates_off_by_one,
    _mutate_off_by_one,
    _ReplaceNode,
    _replace_in_parent,
    _walk,
)
from .real_corpus import derive_tests, method_calls, probe_calls
from .runner import kills_a_test
from .scorer import load_jsonl
from .witness import _eval, extract_call


def load_sources(path: str | Path = "data/real_train.jsonl") -> dict[str, str]:
    """Unique clean snippets by source_id (the paired clean twins)."""
    sources: dict[str, str] = {}
    for row in load_jsonl(path):
        if row["status"] == "clean" and row.get("bug_type") is None:
            sources.setdefault(row["source_id"], row["code"])
    return sources


def _targets(snippet: str):
    """Yield (call_name, probe_call_strings) for the snippet's target.

    build_snippet / build_method_snippet append the target last, so the
    final top-level def/class in the canonical snippet is the target.
    """
    tree = ast.parse(snippet)
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    if not defs:
        return
    target = defs[-1]
    if isinstance(target, ast.FunctionDef):
        yield target.name, probe_calls(target)
    else:
        for method in target.body:
            if isinstance(method, ast.FunctionDef) and not method.name.startswith("_"):
                calls = method_calls(target, method, snippet)
                if calls:
                    yield method.name, calls


def _site_kind(description: str, node: ast.AST, parents: dict[int, ast.AST]) -> str:
    if description == "range stop":
        kind = "range_stop"
    elif "lower" in description:
        kind = "slice_lower"
    else:
        kind = "slice_upper"
    anc = parents.get(id(node))
    while anc is not None:
        if isinstance(anc, ast.Compare):
            return kind + "_in_compare"
        anc = parents.get(id(anc))
    return kind


def _apply_mutation(tree: ast.AST, index: int, description: str) -> str | None:
    """Mirror inject_bugs' off_by_one application for one candidate."""
    target = _walk(tree)[index]
    try:
        _mutate_off_by_one(target, description)
    except _ReplaceNode as repl:
        if not _replace_in_parent(tree, target, repl.replacement):
            return None
    ast.fix_missing_locations(tree)
    try:
        mutated = ast.unparse(tree)
        compile(mutated, "<mutated>", "exec")
    except (SyntaxError, ValueError):
        return None
    return mutated + "\n"


def _kill_kind(clean: str, mutant: str, tests: list[str]) -> str:
    """Classify a kill: value difference vs exception-only."""
    for test in tests:
        call = extract_call(test)
        if not call:
            continue
        c, m = _eval(clean, call), _eval(mutant, call)
        if c != m:
            return "killed_exception" if m[0] == "error" and c[0] == "value" else "killed_value"
    return "killed_other"


def funnel_source(snippet: str) -> dict:
    """Run the funnel over one source's targets; counts are per-site."""
    out = Counter()
    tree = ast.parse(snippet)
    parents = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    candidates = list(_candidates_off_by_one(tree))
    out["eligible_sites"] += len(candidates)
    for node, desc in candidates:
        out[f"site_{_site_kind(desc, node, parents)}"] += 1
    if not candidates:
        return dict(out)
    targets = list(_targets(snippet))
    if not targets:
        out["no_probe_calls"] += len(candidates)
        return dict(out)
    # One oracle per source: union of derived tests across its targets.
    tests: list[str] = []
    calls: list[str] = []
    for name, tcalls in targets:
        calls.extend(tcalls)
        tests.extend(derive_tests(snippet, name, tcalls))
    if len(tests) < 3:  # the harvester's own gate
        out["oracle_too_weak"] += len(candidates)
        return dict(out)
    out["oracle_tests"] += len(tests)
    clean = snippet if snippet.endswith("\n") else snippet + "\n"
    for node, desc in candidates:
        index = _walk(tree).index(node)
        mutant = _apply_mutation(copy.deepcopy(tree), index, desc)
        if mutant is None:
            out["compile_fail"] += 1
            continue
        if mutant == clean:
            out["identical_noop"] += 1
            continue
        out["mutants_generated"] += 1
        if kills_a_test(mutant, tests):
            out[_kill_kind(clean, mutant, tests)] += 1
            continue
        # Survivor: is there a distinguishing probe input at all?
        divergent = any(
            _eval(clean, c) != _eval(mutant, c) for c in calls
        )
        out["survived_oracle_gap" if divergent else "survived_equivalent_on_probes"] += 1
    return dict(out)


def _ancestors(tree: ast.AST) -> dict[int, ast.AST]:
    return {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}


def _containing_function(tree: ast.AST, node: ast.AST,
                         parents: dict[int, ast.AST]) -> ast.FunctionDef | None:
    anc = parents.get(id(node))
    while anc is not None:
        if isinstance(anc, ast.FunctionDef):
            return anc
        anc = parents.get(id(anc))
    return None


def _function_scope(fn: ast.FunctionDef) -> tuple[set[str], set[str], set[str], int]:
    """(all params, defaulted params, locally assigned names, required count)."""
    args = fn.args
    positional = list(args.posonlyargs) + list(args.args)
    defaults_at = len(positional) - len(args.defaults)
    params = {a.arg for a in positional} | {a.arg for a in args.kwonlyargs}
    if args.vararg:
        params.add(args.vararg.arg)
    if args.kwarg:
        params.add(args.kwarg.arg)
    defaulted = {a.arg for i, a in enumerate(positional) if i >= defaults_at}
    defaulted |= {a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None}
    locals_ = {
        n.id for n in ast.walk(fn)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    } - params
    required = defaults_at + sum(1 for d in args.kw_defaults if d is None)
    return params, defaulted, locals_, required


def _classify_expr(expr: ast.AST, params: set[str], defaulted: set[str],
                   locals_: set[str]) -> str:
    if isinstance(expr, ast.Constant):
        return "constant"
    if isinstance(expr, ast.Name):
        if expr.id in defaulted:
            return "param_defaulted"
        if expr.id in params:
            return "param_plain"
        if expr.id in locals_:
            return "local_name"
        return "free_name"
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id == "len":
            return "len_call"
        return "call_expr"
    if isinstance(expr, ast.BinOp):
        return "binop_expr"
    if isinstance(expr, ast.Attribute):
        return "attribute"
    if isinstance(expr, ast.Subscript):
        return "subscript_expr"
    if isinstance(expr, ast.UnaryOp):
        return "unary_expr"
    return "other_expr"


def classify_site(tree: ast.AST, node: ast.AST, description: str) -> dict[str, str]:
    """Shape of one off_by_one candidate site, in its containing function.

    Returns bound_kind (what the nudged expression is), sliced_kind (what
    object is being sliced; "range_stop" for range sites), and the arity
    bucket of the containing function. Pure AST inspection — no execution.
    """
    parents = _ancestors(tree)
    fn = _containing_function(tree, node, parents)
    if fn is None:
        return {"bound_kind": "no_function", "sliced_kind": "no_function",
                "arity": "unknown"}
    params, defaulted, locals_, required = _function_scope(fn)
    arity = "arity_gt3" if required > 3 else "arity_le3"
    if description == "range stop":
        stop = node.args[1] if len(node.args) >= 2 else node.args[0]
        return {"bound_kind": _classify_expr(stop, params, defaulted, locals_),
                "sliced_kind": "range_stop", "arity": arity}
    # Slice bound: node is the bound expression; its parent is the Slice,
    # whose parent Subscript holds the sliced object.
    sliced_kind = "unknown"
    slice_node = parents.get(id(node))
    if isinstance(slice_node, ast.Slice):
        subscript = parents.get(id(slice_node))
        if isinstance(subscript, ast.Subscript):
            obj = _classify_expr(subscript.value, params, defaulted, locals_)
            sliced_kind = f"sliced_{obj}"
    return {"bound_kind": _classify_expr(node, params, defaulted, locals_),
            "sliced_kind": sliced_kind, "arity": arity}


def survivor_shapes(snippet: str) -> Counter:
    """Classify every equivalent-on-probes survivor site by shape.

    Mirrors funnel_source's oracle reconstruction; only survivors that no
    probe call distinguishes are classified (oracle-gap survivors are
    counted separately — they need test selection, not new probe shapes).
    """
    out: Counter = Counter()
    tree = ast.parse(snippet)
    candidates = list(_candidates_off_by_one(tree))
    if not candidates:
        return out
    targets = list(_targets(snippet))
    if not targets:
        return out
    tests: list[str] = []
    calls: list[str] = []
    for name, tcalls in targets:
        calls.extend(tcalls)
        tests.extend(derive_tests(snippet, name, tcalls))
    if len(tests) < 3:
        return out
    clean = snippet if snippet.endswith("\n") else snippet + "\n"
    for node, desc in candidates:
        index = _walk(tree).index(node)
        mutant = _apply_mutation(copy.deepcopy(tree), index, desc)
        if mutant is None or mutant == clean:
            continue
        if kills_a_test(mutant, tests):
            continue
        if any(_eval(clean, c) != _eval(mutant, c) for c in calls):
            out["survivor_oracle_gap"] += 1
            continue
        shape = classify_site(tree, node, desc)
        out[f"bound_{shape['bound_kind']}"] += 1
        out[f"{shape['sliced_kind']}"] += 1
        out[f"{shape['arity']}"] += 1
        out[f"shape_{shape['bound_kind']}__{shape['sliced_kind']}"] += 1
    return out


def run_shape_diagnostic(path: str | Path = "data/real_train.jsonl") -> dict:
    sources = load_sources(path)
    total: Counter = Counter()
    per_source: dict[str, dict] = {}
    for source_id, snippet in sorted(sources.items()):
        counts = survivor_shapes(snippet)
        if counts:
            per_source[source_id] = dict(counts)
        total.update(counts)
    return {"sources": len(sources), "totals": dict(total),
            "per_source": per_source}


def run_funnel(path: str | Path = "data/real_train.jsonl") -> dict:
    sources = load_sources(path)
    total = Counter()
    per_source: dict[str, dict] = {}
    for source_id, snippet in sorted(sources.items()):
        counts = funnel_source(snippet)
        per_source[source_id] = counts
        total.update(counts)
    killed = total["killed_value"] + total["killed_exception"] + total["killed_other"]
    return {
        "sources": len(sources),
        "totals": dict(total),
        "killed_total": killed,
        "per_source": per_source,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="off_by_one funnel diagnostic (counts only).")
    p.add_argument("--data", default="data/real_train.jsonl")
    p.add_argument("--out", default="data/funnel_offbyone.json")
    p.add_argument("--shapes", action="store_true",
                   help="classify equivalent survivors by site shape instead")
    a = p.parse_args(argv)
    if a.shapes:
        report = run_shape_diagnostic(a.data)
        out_path = a.out if a.out != "data/funnel_offbyone.json" else "data/funnel_shapes.json"
        Path(out_path).write_text(json.dumps(report, indent=2))
        print(json.dumps({"sources": report["sources"],
                          "totals": report["totals"]}, indent=2))
        print(f"full report -> {out_path}")
        return 0
    report = run_funnel(a.data)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({"sources": report["sources"],
                      "totals": report["totals"],
                      "killed_total": report["killed_total"]}, indent=2))
    print(f"full report -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
