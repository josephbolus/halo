"""AST-based bug injection for Python functions.

Each mutation operator finds candidate AST nodes in a clean function,
rewrites exactly one of them, and returns the mutated source together with
metadata (operator name, line, human-readable explanation). A mutation is
only *kept* by the dataset builder when it is verified: the mutated code
must still parse and must change behavior (fail at least one of the source
function's unit tests). Unverifiable mutations are discarded, so every
"buggy" label in the dataset is ground truth by construction.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass

from .runner import kills_a_test, passes_all


@dataclass
class Mutation:
    code: str
    bug_type: str
    bug_line: int
    explanation: str


def canonicalize(code: str) -> str:
    """Canonical form applied to BOTH clean and buggy code.

    Clean items must pass through the exact same ``ast.unparse`` pipeline
    as mutated items; otherwise formatting (trailing newline, quote style)
    leaks the label perfectly. Canonical form = unparse + trailing newline.
    """
    return ast.unparse(ast.parse(code)) + "\n"


def diff_bug_line(clean_code: str, buggy_code: str) -> int:
    """1-indexed first line where buggy differs from clean (both canonical).

    Gold line numbers must be computed on the FINAL emitted code, never on
    the pre-unparse tree: unparsing collapses blank lines and shifts lines.
    """
    clean_lines = clean_code.splitlines()
    buggy_lines = buggy_code.splitlines()
    for i, (a, b) in enumerate(zip(clean_lines, buggy_lines)):
        if a != b:
            return i + 1
    if len(buggy_lines) != len(clean_lines):
        return min(len(clean_lines), len(buggy_lines)) + 1
    raise ValueError("buggy code is identical to clean code")


# ---------------------------------------------------------------------------
# Candidate finders: each yields (node, description) pairs for one operator.
# Nodes are located in a fresh parse; mutation happens on a deep copy where
# the candidate is re-located by its index in a deterministic walk order.
# ---------------------------------------------------------------------------

def _walk(root: ast.AST):
    return list(ast.walk(root))


def _candidates_off_by_one(tree: ast.AST):
    for node in _walk(tree):
        # range(...) call: nudge the stop argument (args[0] for the
        # single-arg form range(stop), args[1] for range(start, stop)).
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and len(node.args) >= 1
            and not node.keywords
        ):
            yield node, "range stop"
        # slice bound: nudge any bound expression (literal, name, or
        # computed) — variable bounds like s[:n] are the common case in
        # real code and were previously invisible to this operator.
        if isinstance(node, ast.Slice):
            for bound_name, bound in (("lower", node.lower), ("upper", node.upper)):
                if bound is None:
                    continue
                if isinstance(bound, ast.Constant) and not (
                    isinstance(bound.value, int) and not isinstance(bound.value, bool)
                ):
                    continue  # only int literals are nudged directly
                yield bound, f"slice {bound_name} bound"


_COMPARISON_SWAP = {
    ast.Lt: ast.Gt, ast.Gt: ast.Lt,
    ast.LtE: ast.GtE, ast.GtE: ast.LtE,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
}
_COMPARISON_NAMES = {
    ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">=",
    ast.Eq: "==", ast.NotEq: "!=",
}


def _candidates_swap_comparison(tree: ast.AST):
    for node in _walk(tree):
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if type(op) in _COMPARISON_SWAP:
                    yield node, f"comparison {_COMPARISON_NAMES[type(op)]}"
                    break


def _candidates_invert_boolean(tree: ast.AST):
    for node in _walk(tree):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            yield node, "boolean operator (and/or)"
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            yield node, "removed 'not'"
        elif isinstance(node, (ast.If, ast.While)):
            yield node, "negated branch condition"


def _candidates_wrong_variable(tree: ast.AST):
    names = {
        n.id for n in _walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    if len(names) < 2:
        return
    for node in _walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            yield node, f"variable '{node.id}'"


_ARITHMETIC_SWAP = {
    ast.Add: ast.Sub, ast.Sub: ast.Add,
    ast.Mult: ast.Div, ast.Div: ast.Mult,
}
_ARITHMETIC_NAMES = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def _candidates_swap_arithmetic(tree: ast.AST):
    for node in _walk(tree):
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC_SWAP:
            yield node, f"arithmetic operator '{_ARITHMETIC_NAMES[type(node.op)]}'"


def _candidates_missing_return(tree: ast.AST):
    for node in _walk(tree):
        if isinstance(node, ast.Return) and node.value is not None and not (
            isinstance(node.value, ast.Constant) and node.value.value is None
        ):
            yield node, "return value replaced with None"


def _candidates_wrong_constant(tree: ast.AST):
    for node in _walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ):
            yield node, f"constant {node.value}"


# ---------------------------------------------------------------------------
# Mutators: apply the operator's rewrite to the located node in-place.
# ---------------------------------------------------------------------------

def _mutate_off_by_one(node, description: str) -> str:
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "range" and node.args):  # range(...)
        # range(stop): stop is args[0]. range(start, stop[, step]): stop
        # is args[1]; args[-1] would be the step and must never be nudged.
        idx = 0 if len(node.args) == 1 else 1
        stop = node.args[idx]
        node.args[idx] = ast.BinOp(left=stop, op=ast.Add(), right=ast.Constant(value=1))
        return "range stop increased by 1 (off-by-one)"
    if isinstance(node, ast.Constant):  # slice bound literal
        node.value = node.value + 1
        return f"{description} increased by 1 (off-by-one)"
    # slice bound expression (name / computed): wrap it in +1 via node
    # replacement in the parent (Slice.lower / Slice.upper field).
    raise _ReplaceNode(
        ast.BinOp(left=node, op=ast.Add(), right=ast.Constant(value=1)),
        detail=f"{description} increased by 1 (off-by-one)",
    )


def _mutate_swap_comparison(node, description: str) -> str:
    for i, op in enumerate(node.ops):
        if type(op) in _COMPARISON_SWAP:
            new_op = _COMPARISON_SWAP[type(op)]()
            node.ops[i] = new_op
            return (
                f"comparison operator swapped: "
                f"{_COMPARISON_NAMES[type(op)]} became {_COMPARISON_NAMES[type(new_op)]}"
            )
    raise AssertionError("no swappable comparison")


def _mutate_invert_boolean(node, description: str) -> str:
    if isinstance(node, ast.BoolOp):
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        return "boolean operator inverted (and <-> or)"
    if isinstance(node, ast.UnaryOp):  # `not x` handled by replacement below
        raise _ReplaceNode(node.operand)
    node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)  # If / While
    return "branch condition negated"


def _mutate_wrong_variable(node, all_names: list[str]) -> str:
    replacement = next(n for n in all_names if n != node.id)
    old = node.id
    node.id = replacement
    return f"wrong variable: '{old}' replaced with '{replacement}'"


def _mutate_swap_arithmetic(node, description: str) -> str:
    new_op = _ARITHMETIC_SWAP[type(node.op)]()
    old_name = _ARITHMETIC_NAMES[type(node.op)]
    node.op = new_op
    return f"arithmetic operator swapped: '{old_name}' became '{_ARITHMETIC_NAMES[type(new_op)]}'"


def _mutate_missing_return(node, description: str) -> str:
    node.value = ast.Constant(value=None)
    return "function returns None instead of its computed value"


def _mutate_wrong_constant(node, description: str) -> str:
    old = node.value
    node.value = old + 1
    return f"constant changed: {old} became {old + 1}"


class _ReplaceNode(Exception):
    """Internal: replace the located node with ``args[0]`` in its parent."""

    def __init__(self, replacement: ast.AST, detail: str = "negation removed ('not' dropped)"):
        self.replacement = replacement
        self.detail = detail


def _replace_in_parent(tree: ast.AST, target: ast.AST, replacement: ast.AST) -> bool:
    for parent in ast.walk(tree):
        for field, value in ast.iter_fields(parent):
            if value is target:
                setattr(parent, field, replacement)
                return True
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if item is target:
                        value[i] = replacement
                        return True
    return False


OPERATORS = {
    "off_by_one": (_candidates_off_by_one, _mutate_off_by_one),
    "swapped_comparison": (_candidates_swap_comparison, _mutate_swap_comparison),
    "inverted_boolean": (_candidates_invert_boolean, _mutate_invert_boolean),
    "wrong_variable": (_candidates_wrong_variable, None),  # special-cased
    "swapped_arithmetic": (_candidates_swap_arithmetic, _mutate_swap_arithmetic),
    "missing_return": (_candidates_missing_return, _mutate_missing_return),
    "wrong_constant": (_candidates_wrong_constant, _mutate_wrong_constant),
}


def inject_bugs(code: str, tests: list[str], max_per_operator: int = 1) -> list[Mutation]:
    """Return verified mutations of ``code``, at most ``max_per_operator`` each.

    The original must pass all of its tests; a mutation is kept only when
    the mutated code parses and fails at least one test.
    """
    if not passes_all(code, tests):
        return []
    try:
        base_tree = ast.parse(code)
    except SyntaxError:
        return []

    all_names = sorted(
        {n.id for n in ast.walk(base_tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    )
    canonical_clean = canonicalize(code)
    # Node identities (by walk index) that are a call's function name:
    # swapping those yields absurdities like ``for i in i(...)``.
    func_node_ids = {
        id(n.func) for n in ast.walk(base_tree) if isinstance(n, ast.Call)
    }
    results: list[Mutation] = []

    for bug_type, (finder, mutator) in OPERATORS.items():
        candidates = list(finder(base_tree))
        kept = 0
        seen_code: set[str] = set()
        for cand_node, description in candidates:
            if kept >= max_per_operator:
                break
            if bug_type == "wrong_variable" and id(cand_node) in func_node_ids:
                continue
            tree = copy.deepcopy(base_tree)
            # Re-locate the same node in the copy by walk-order index.
            index = _walk(base_tree).index(cand_node)
            target = _walk(tree)[index]
            try:
                if bug_type == "wrong_variable":
                    detail = _mutate_wrong_variable(target, all_names)
                else:
                    detail = mutator(target, description)
            except _ReplaceNode as repl:
                if not _replace_in_parent(tree, target, repl.replacement):
                    continue
                detail = repl.detail
            ast.fix_missing_locations(tree)
            try:
                mutated = ast.unparse(tree)
                compile(mutated, "<mutated>", "exec")
            except (SyntaxError, ValueError):
                continue
            if mutated in seen_code:
                continue
            seen_code.add(mutated)
            mutated = mutated + "\n"  # match canonicalize() trailing newline
            if kills_a_test(mutated, tests):
                results.append(
                    Mutation(
                        code=mutated,
                        bug_type=bug_type,
                        bug_line=diff_bug_line(canonical_clean, mutated),
                        explanation=detail,
                    )
                )
                kept += 1
    return results


# --- Equivalent mutants: semantics-preserving transforms, labeled CLEAN ---
_FLIP = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE, ast.Eq: ast.Eq, ast.NotEq: ast.NotEq}

def equivalent_mutants(code: str, tests: list[str], max_variants: int = 2) -> list[str]:
    """Return canonical code variants that LOOK edited but are verified
    semantically equivalent (pass all tests). Used as hard negatives:
    they teach the model to judge behavior, not 'code looks mutated'.
    Transforms: commutative operand swap (a+b -> b+a, a*b -> b*a) and
    comparison flip with operand swap (a < b -> b > a)."""
    if not passes_all(code, tests):
        return []
    base = ast.parse(code)
    canon = canonicalize(code)
    out: list[str] = []
    seen: set[str] = set()
    for idx, node in enumerate(_walk(base)):
        is_comm = isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult))
        is_cmp = isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _FLIP and len(node.comparators) == 1
        if not (is_comm or is_cmp):
            continue
        tree = copy.deepcopy(base)
        t = _walk(tree)[idx]
        if is_comm:
            t.left, t.right = t.right, t.left
        else:
            t.ops[0] = _FLIP[type(t.ops[0])]()
            left = t.left; t.left = t.comparators[0]; t.comparators[0] = left
        ast.fix_missing_locations(tree)
        try:
            variant = ast.unparse(tree) + "\n"
            compile(variant, "<eq>", "exec")
        except Exception:
            continue
        if variant == canon or variant in seen:
            continue
        seen.add(variant)
        if passes_all(variant, tests):
            out.append(variant)
        if len(out) >= max_variants:
            break
    return out
