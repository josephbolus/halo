"""Gate 1 (judge, Dec 4 19:22): root-cause + fix for the OOD line-grounding
collapse (ckpt-198 OOD 14/19 in-bounds, mean line delta +16.5, vs frozen
42/44, +0.02).

Measured root causes (see GATE1_LINE_GROUNDING.md, data/line_grounding_reeval.json):

1. GOLD ILL-POSEDNESS (dominant). OOD gold `bug_line` is the FIRST line that
   differs from the post-fix twin (harvest.py `_first_diff_line`). Real
   bug-fix commits are often multi-line rewrites or feature changes, so for
   42/54 OOD buggy items a single "bug line" is not well defined: the diff
   spans many lines, the first differing line is a def/docstring/comment
   line, the gold line is not in the buggy-side diff at all (pure insertions
   in the fix), or the gold line is out of bounds for the snippet.
2. UNNUMBERED PROMPT ON LONG FUNCTIONS. build_prompt shows raw code with
   no line numbers; the model must count. Frozen functions are a median of
   6 lines; OOD functions a median of 33 (max 129), mostly docstring. Only
   6/19 OOD true-positive lines even fall inside the buggy-vs-fix diff
   range, so counting drift on long inputs is real, not just gold noise.

Fixes in this module (representation invariant, Gate 2 prerequisite):
- `numbered_code()` renders code with explicit 1-based line prefixes; the
  invariant is machine-checked: stripping the prefixes reproduces the raw
  code exactly, so line N in the numbered view IS line N in the raw code.
- `classify_pair()` / `grounding_report()` separate well-posed localization
  targets (single buggy-side diff line, in bounds, an executable AST line)
  from ill-posed ones, so localization is reported on the subset where it
  is defined, while detection on all items is unchanged.

This module is additive diagnostics + a new prompt representation. The
frozen scorer and the ckpt-198 prompt contract are NOT changed; numbers
produced under the numbered prompt are a new contract and must never be
mixed with ckpt-198 numbers in one table.
"""
from __future__ import annotations

import ast
import difflib
import json
from pathlib import Path

PREFIX = "{n:>4} | "


def numbered_code(code: str) -> str:
    """Render `code` with a 1-based line-number prefix on every line."""
    lines = code.rstrip("\n").splitlines()
    return "\n".join(PREFIX.format(n=i + 1) + line for i, line in enumerate(lines))


def strip_numbering(numbered: str) -> str:
    """Inverse of numbered_code(); raises if any prefix is malformed or
    out of sequence — the representation invariant is fail-closed."""
    out = []
    for i, line in enumerate(numbered.splitlines()):
        prefix = PREFIX.format(n=i + 1)
        if not line.startswith(prefix):
            raise ValueError(f"line {i + 1}: bad numbering prefix")
        out.append(line[len(prefix):])
    return "\n".join(out)


def _diff_lines_buggy(buggy_code: str, clean_code: str) -> set[int]:
    bl, cl = buggy_code.splitlines(), clean_code.splitlines()
    sm = difflib.SequenceMatcher(None, bl, cl, autojunk=False)
    diff: set[int] = set()
    for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
        if tag != "equal":
            diff.update(range(i1 + 1, i2 + 1))
    return diff


def _executable_lines(code: str) -> set[int]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    lines = {n.lineno for n in ast.walk(tree) if hasattr(n, "lineno")}
    # Docstrings parse as Expr nodes but are not executable bug sites —
    # a gold line inside a docstring is a first-diff artifact, not a bug.
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                doc = body[0]
                lines.difference_update(range(doc.lineno, (doc.end_lineno or doc.lineno) + 1))
    return lines


def classify_pair(buggy: dict, clean: dict) -> dict:
    """Classify one OOD buggy/clean pair's gold line as a localization
    target. Well-posed iff exactly one buggy-side diff line, the gold line
    is that line, in bounds, and an executable (AST) line."""
    code = buggy["code"]
    nlines = len(code.splitlines())
    gold = buggy.get("bug_line")
    diff = _diff_lines_buggy(code, clean["code"])
    reasons: list[str] = []
    if not isinstance(gold, int) or not (1 <= gold <= nlines):
        reasons.append("gold_out_of_bounds")
    if len(diff) != 1:
        reasons.append(f"diff_not_single_line:{len(diff)}")
    if isinstance(gold, int) and gold not in diff:
        reasons.append("gold_not_in_diff")
    if isinstance(gold, int) and gold not in _executable_lines(code):
        reasons.append("gold_not_executable_line")
    return {
        "source_id": buggy.get("source_id") or buggy.get("id"),
        "gold_line": gold,
        "nlines": nlines,
        "n_diff_lines": len(diff),
        "well_posed": not reasons,
        "reasons": reasons,
    }


def grounding_report(gold_items: list[dict], predictions: list[dict]) -> dict:
    """Localization report split by gold well-posedness.

    `gold_items` is the paired OOD set (buggy + clean twins); predictions
    are scorer-format rows keyed by item id. Detection counts are reported
    on all buggy items; exact-line accuracy is reported overall AND on the
    well-posed subset, plus pred-in-diff-set / pred-in-diff-range rates
    over true positives."""
    preds = {p["id"]: p for p in predictions}
    pairs: dict[str, dict] = {}
    for item in gold_items:
        pairs.setdefault(item.get("source_id") or item["id"], {})[item["status"]] = item
    cls = {}
    for sid, d in pairs.items():
        if "buggy" in d and "clean" in d:
            cls[sid] = classify_pair(d["buggy"], d["clean"])
    tp = exact_all = exact_well = n_well_tp = in_set = in_range = 0
    for sid, c in cls.items():
        p = preds.get(pairs[sid]["buggy"]["id"], {})
        if p.get("verdict") != "buggy" or not isinstance(p.get("line"), int):
            continue
        tp += 1
        if p["line"] == c["gold_line"]:
            exact_all += 1
        diff = _diff_lines_buggy(pairs[sid]["buggy"]["code"], pairs[sid]["clean"]["code"])
        if p["line"] in diff:
            in_set += 1
        if diff and min(diff) <= p["line"] <= max(diff):
            in_range += 1
        if c["well_posed"]:
            n_well_tp += 1
            if p["line"] == c["gold_line"]:
                exact_well += 1
    n_well = sum(1 for c in cls.values() if c["well_posed"])
    reason_counts: dict[str, int] = {}
    for c in cls.values():
        for r in c["reasons"]:
            key = r.split(":")[0]
            reason_counts[key] = reason_counts.get(key, 0) + 1
    return {
        "n_pairs": len(cls),
        "n_well_posed": n_well,
        "n_ill_posed": len(cls) - n_well,
        "ill_posed_reasons": reason_counts,
        "true_positives": tp,
        "exact_line_overall_tp": (exact_all / tp) if tp else None,
        "exact_line_well_posed_tp": (exact_well / n_well_tp) if n_well_tp else None,
        "n_well_posed_tp": n_well_tp,
        "pred_in_diff_set_tp": (in_set / tp) if tp else None,
        "pred_in_diff_range_tp": (in_range / tp) if tp else None,
        "per_pair": [cls[sid] for sid in sorted(cls)],
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Gate 1 line-grounding report.")
    ap.add_argument("--gold", default="data/ood_paired.jsonl")
    ap.add_argument("--preds", default="data/preds_reeval_ckpt198_ood.jsonl")
    ap.add_argument("--out", default="data/line_grounding_reeval.json")
    args = ap.parse_args(argv)
    load = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
    report = grounding_report(load(args.gold), load(args.preds))
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    summary = {k: v for k, v in report.items() if k != "per_pair"}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
