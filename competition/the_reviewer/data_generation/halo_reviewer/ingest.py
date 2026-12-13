"""Colab artifact ingester (queue #-6, judge order Dec 1 23:21).

One command turns raw Colab output into scored, report-ready results:

    python -m halo_reviewer.ingest --preds raw.jsonl \
        --gold data/eval.jsonl --ood data/ood_paired.jsonl \
        --label "SFT v1 (proxy)" [--report REPORT.md] [--out out.json]

Input rows may be either scorer-format predictions
({id, verdict, line, bug_type, witness}) or raw model text
({id, output|text|response}) — raw text goes through the strict schema
parser and a parse failure becomes a format_error row (INVALID in the
frozen scorer, never silently clean).

Scoring reuses the FROZEN scorer unchanged. Witnesses on the synthetic
eval are execution-scored by the scorer itself; witnesses on the OOD
set are verified here against each buggy item's paired clean twin
(the scorer's corpus lookup does not cover OOD source ids), through
the same subprocess sandbox, fail-closed.

With --report, the labelled row of the locked REPORT.md ablation grid
is filled in place (synth det / joint EM / FPR, OOD det / FPR,
witness-verified rate). An unknown label fails closed — nothing is
written. The OOD FPR is always reported with its framing: OOD items
are single-function excerpts without module imports/globals, so a raw
excerpt FPR overstates deployment FPR (see REPORT.md section 6).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .schema import parse_review
from .scorer import load_jsonl, score

RAW_KEYS = ("output", "text", "response", "completion")


def normalize_rows(rows: list[dict]) -> list[dict]:
    """Raw model text -> prediction rows; prediction rows pass through."""
    out = []
    for row in rows:
        if "verdict" in row:
            kept = {k: row.get(k) for k in
                    ("id", "verdict", "line", "bug_type", "witness")}
            if row.get("format_error"):
                # A structured row that failed to parse upstream is INVALID
                # in the frozen scorer, never a silent "clean" verdict.
                kept["format_error"] = True
            out.append(kept)
            continue
        raw = next((row[k] for k in RAW_KEYS if isinstance(row.get(k), str)), None)
        if raw is None:
            out.append({"id": row.get("id"), "verdict": "clean", "line": None,
                        "bug_type": None, "witness": None, "format_error": True})
            continue
        try:
            parsed = parse_review(raw)
            out.append({"id": row.get("id"), "verdict": parsed["verdict"],
                        "line": parsed["line"], "bug_type": parsed["bug_type"],
                        "witness": parsed["witness"]})
        except Exception:
            out.append({"id": row.get("id"), "verdict": "clean", "line": None,
                        "bug_type": None, "witness": None, "format_error": True})
    return out


def verify_ood_witnesses(gold: list[dict], preds: list[dict]) -> dict:
    """Execution-verify OOD witnesses against the paired clean twin."""
    from .sandbox import verify_witness_sandboxed

    by_id = {g["id"]: g for g in gold}
    pred_by_id = {p["id"]: p for p in preds}
    scored = verified = 0
    for item in gold:
        if item.get("status") != "buggy":
            continue
        pred = pred_by_id.get(item["id"])
        if not pred or pred.get("format_error") or pred.get("verdict") != "buggy":
            continue
        witness = pred.get("witness")
        if not witness:
            continue
        twin = by_id.get(item["id"].replace("__buggy", "__clean"))
        if twin is None:
            continue
        scored += 1
        if verify_witness_sandboxed(twin["code"], item["code"], witness):
            verified += 1
    return {"witness_scored": scored, "witness_verified": verified,
            "witness_verified_rate": (verified / scored) if scored else None}


def error_breakdown(gold: list[dict], preds: list[dict]) -> dict:
    pred_by_id = {p["id"]: p for p in preds}
    fp, fn, fmt, wrong_line = [], [], [], []
    for item in gold:
        pred = pred_by_id.get(item["id"])
        if pred is not None and pred.get("format_error"):
            fmt.append(item["id"])
            continue
        verdict = pred.get("verdict") if pred else "clean"
        if item["status"] == "clean" and verdict == "buggy":
            fp.append(item["id"])
        elif item["status"] == "buggy" and verdict != "buggy":
            fn.append(item["id"])
        elif (item["status"] == "buggy" and verdict == "buggy"
              and pred.get("line") != item.get("bug_line")):
            wrong_line.append(item["id"])
    return {"false_positives": fp, "false_negatives": fn,
            "format_failures": fmt, "wrong_line": wrong_line}


def fill_report(report_path: Path, label: str, synth: dict, ood: dict,
                witness_rate) -> bool:
    """Fill the labelled ablation-grid row in REPORT.md. Fail closed."""
    lines = report_path.read_text().splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not cells or cells[0] != label:
            continue
        if len(cells) != 7:
            raise ValueError(f"ablation row for {label!r} has {len(cells)} cells")
        wr = "—" if witness_rate is None else f"{witness_rate:.3f}"
        lines[i] = (f"| {label} | {synth['detection_accuracy']:.3f} | "
                    f"{synth['joint_exact_match']:.3f} | "
                    f"{synth['false_positive_rate']:.3f} | "
                    f"{ood['detection_accuracy']:.3f} | "
                    f"{ood['false_positive_rate']:.3f} | {wr} |")
        report_path.write_text("\n".join(lines) + "\n")
        return True
    raise ValueError(f"ablation row not found for label {label!r}")


def _require_full_coverage(metrics: dict, which: str) -> None:
    missing = metrics.get("missing_predictions", 0)
    if missing:
        raise ValueError(
            f"{which}: {missing} gold items have no prediction — a preds "
            "file that does not cover the gold silently scores as "
            "always-clean; pass the matching preds file (see --ood-preds)")


def ingest(preds_path, gold_path, ood_path=None, label=None,
           report_path=None, ood_preds_path=None) -> dict:
    preds = normalize_rows(load_jsonl(preds_path))
    gold = load_jsonl(gold_path)
    synth = score(gold, preds)
    _require_full_coverage(synth, "synth")
    result = {"label": label, "synth": synth,
              "synth_errors": error_breakdown(gold, preds)}
    ood_metrics = None
    if ood_path:
        ood_gold = load_jsonl(ood_path)
        ood_preds = (normalize_rows(load_jsonl(ood_preds_path))
                     if ood_preds_path else preds)
        ood_metrics = score(ood_gold, ood_preds)
        _require_full_coverage(ood_metrics, "OOD")
        ood_metrics.update(verify_ood_witnesses(ood_gold, ood_preds))
        ood_metrics["fpr_framing"] = (
            "OOD items are single-function excerpts without module "
            "imports/globals; excerpt FPR overstates deployment FPR "
            "(see REPORT.md section 6).")
        result["ood"] = ood_metrics
        result["ood_errors"] = error_breakdown(ood_gold, ood_preds)
    if report_path:
        if not label or ood_metrics is None:
            raise ValueError("--report requires --label and --ood")
        witness_rate = ood_metrics.get("witness_verified_rate")
        if witness_rate is None:
            witness_rate = synth.get("witness_verified_rate")
        fill_report(Path(report_path), label, synth, ood_metrics, witness_rate)
        result["report_filled"] = True
    return result


def format_summary(result: dict) -> str:
    s = result["synth"]
    lines = [
        f"label: {result.get('label') or '(none)'}",
        f"synth: det {s['detection_accuracy']:.3f} "
        f"CI [{s['detection_accuracy_ci95'][0]:.3f}, {s['detection_accuracy_ci95'][1]:.3f}] "
        f"joint {s['joint_exact_match']:.3f} FPR {s['false_positive_rate']:.3f} "
        f"fmt-fail {s['format_failure_rate']:.3f}",
    ]
    if "witness_verified_rate" in s:
        lines.append(f"synth witnesses: {s['witness_verified']}/{s['witness_scored']} "
                     f"verified ({s['witness_verified_rate']:.3f})")
    lines.append("per-bug-type (synth): " + ", ".join(
        f"{op} recall {v['recall']:.2f} (n={v['n']})"
        for op, v in s.get("per_operator", {}).items()))
    e = result["synth_errors"]
    lines.append(f"synth errors: FP {len(e['false_positives'])}, "
                 f"FN {len(e['false_negatives'])}, wrong-line {len(e['wrong_line'])}, "
                 f"format {len(e['format_failures'])}")
    if "ood" in result:
        o = result["ood"]
        lines.append(
            f"OOD: det {o['detection_accuracy']:.3f} "
            f"CI [{o['detection_accuracy_ci95'][0]:.3f}, {o['detection_accuracy_ci95'][1]:.3f}] "
            f"FPR {o['false_positive_rate']:.3f} balanced {o['balanced_accuracy']:.3f}")
        if o.get("witness_scored"):
            lines.append(f"OOD witnesses: {o['witness_verified']}/{o['witness_scored']} "
                         f"verified ({o['witness_verified_rate']:.3f})")
        lines.append("OOD FPR framing: " + o["fpr_framing"])
        oe = result["ood_errors"]
        lines.append(f"OOD errors: FP {len(oe['false_positives'])}, "
                     f"FN {len(oe['false_negatives'])}, wrong-line {len(oe['wrong_line'])}, "
                     f"format {len(oe['format_failures'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ingest raw Colab predictions.")
    p.add_argument("--preds", required=True)
    p.add_argument("--gold", required=True)
    p.add_argument("--ood")
    p.add_argument("--ood-preds",
                   help="separate preds file for the OOD gold (the Colab "
                        "runbook writes one preds file per eval)")
    p.add_argument("--label")
    p.add_argument("--report")
    p.add_argument("--out")
    a = p.parse_args(argv)
    result = ingest(a.preds, a.gold, a.ood, a.label, a.report,
                    ood_preds_path=a.ood_preds)
    print(format_summary(result))
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
