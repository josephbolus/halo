"""Eval harness scorer — RIGOR FIX (deliberate foundation change, Dec 1 2026).

Foundation-change note: this scorer expansion was called out in program.md
queue #3 and ITERATION_LOG.md as a deliberate, separately committed rigor
fix. It does NOT change the eval split, gold labels, or any existing metric
definition — all v1 keys keep identical semantics. It only ADDS metrics the
judge demanded: bug_type accuracy, joint exact-match (verdict+line+type),
balanced accuracy, precision/F1, per-operator breakdown, and deterministic
bootstrap confidence intervals, so a small eval can no longer hide behind
a single headline number.

Predictions are JSONL rows: {id, verdict, line, bug_type?, witness?, format_error?}.

Second rigor fix (same day, separately committed): a prediction flagged
``format_error`` is INVALID, never silently counted as "clean"; witnesses
on buggy-flagged predictions are execution-scored against the clean
corpus reference (proof-carrying review). Well-formed predictions keep
identical v1 semantics.

Third rigor fix (same day, separately committed): witness execution in
the scorer now goes through the subprocess sandbox
(``sandbox.verify_witness_sandboxed``) instead of the in-process
verifier — model-generated witnesses are untrusted input and must never
execute inside the harness process. Semantics are unchanged: verified
iff the clean and buggy results differ; any sandbox violation, timeout,
or crash counts as not verified (fail closed).

Fourth rigor fix (Dec 4 2026, separately committed, judge-ordered OOD
benchmark hardening): gold bug_type labels in PLACEHOLDER_BUG_TYPES
(e.g. "real_history" on the git-history OOD set) are NOT a taxonomy —
no prediction in the synthetic taxonomy can ever match them, so they
are EXCLUDED from bug_type scoring (reported as N/A, never 0.000) and
from the type component of joint exact-match (verdict+line still
required). All other metric definitions are unchanged. The same fix
ADDS deterministic line-grounding telemetry (in/out-of-bounds counts
and signed pred-minus-gold line deltas over flagged buggy items) —
additive only, no existing key changes meaning.
"""
from __future__ import annotations
import argparse, json, random
from collections import defaultdict
from pathlib import Path

PLACEHOLDER_BUG_TYPES = {"real_history"}

def _as_int(v):
    try: return int(v)
    except (TypeError, ValueError): return None

def load_jsonl(path):
    with Path(path).open() as fh:
        return [json.loads(l) for l in fh if l.strip()]

def _bootstrap_ci(gold, preds, metric_fn, n_boot=500, seed=0):
    if not gold: return (0.0, 0.0)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(len(gold)) for _ in range(len(gold))]
        vals.append(metric_fn([gold[i] for i in idx], preds))
    vals.sort()
    return (vals[int(0.025*len(vals))], vals[min(len(vals)-1, int(0.975*len(vals)))])

def _det(g, p): return score_basic(g, p)["detection_accuracy"]
def _f1(g, p): return score_basic(g, p)["f1"]

def score_basic(gold, predictions):
    preds = {p["id"]: p for p in predictions}
    total=len(gold); correct=0; bt=bf=loc=0; ct=cf=0; missing=0; fmt=0; tp=fp=fn=tn=0
    for item in gold:
        pred = preds.get(item["id"])
        if pred is None: missing+=1; verdict,line="clean",None
        elif pred.get("format_error"): fmt+=1; verdict,line="invalid",pred.get("line")
        else: verdict,line = pred.get("verdict"), pred.get("line")
        if verdict==item["status"]: correct+=1
        if item["status"]=="buggy":
            bt+=1
            if verdict=="buggy":
                bf+=1; tp+=1
                if line==item["bug_line"]: loc+=1
            else: fn+=1
        else:
            ct+=1
            if verdict=="buggy": cf+=1; fp+=1
            elif verdict=="clean": tn+=1
    prec = tp/(tp+fp) if tp+fp else 0.0
    rec = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    spec = tn/(tn+fp) if tn+fp else 0.0
    return {"n":total,"missing_predictions":missing,"format_failures":fmt,
        "format_failure_rate": fmt/total if total else 0.0,
        "detection_accuracy": correct/total if total else 0.0,
        "bug_recall": bf/bt if bt else 0.0,
        "localization_accuracy": loc/bf if bf else 0.0,
        "false_positive_rate": cf/ct if ct else 0.0,
        "precision":prec,"recall":rec,"f1":f1,"specificity":spec,
        "balanced_accuracy": (rec+spec)/2}

def score(gold, predictions):
    m = score_basic(gold, predictions)
    preds = {p["id"]: p for p in predictions}
    joint=0; type_correct=0; type_total=0; type_excluded=0
    per = defaultdict(lambda: {"n":0,"flagged":0,"localized":0,"type_correct":0,"type_scored":0})
    deltas=[]; lg_in=0; lg_out=0
    for item in gold:
        pred = preds.get(item["id"])
        verdict = ("invalid" if pred.get("format_error") else pred.get("verdict")) if pred else "clean"
        line = pred.get("line") if pred else None
        btp = pred.get("bug_type") if pred else None
        if item["status"]=="clean":
            if verdict=="clean": joint+=1
        else:
            op=item.get("bug_type") or "unknown"
            placeholder = op in PLACEHOLDER_BUG_TYPES
            per[op]["n"]+=1
            if verdict=="buggy":
                per[op]["flagged"]+=1
                pl, gl = _as_int(line), _as_int(item.get("bug_line"))
                if pl is not None and gl is not None:
                    deltas.append(pl-gl)
                    n_lines = len((item.get("code") or "").splitlines())
                    if 1 <= pl <= n_lines: lg_in+=1
                    else: lg_out+=1
                if line==item["bug_line"]: per[op]["localized"]+=1
                if placeholder:
                    type_excluded+=1
                    if line==item["bug_line"]: joint+=1
                else:
                    type_total+=1; per[op]["type_scored"]+=1
                    if btp==item.get("bug_type"): per[op]["type_correct"]+=1; type_correct+=1
                    if line==item["bug_line"] and btp==item.get("bug_type"): joint+=1
    m["bug_type_accuracy"] = type_correct/type_total if type_total else None
    m["bug_type_scored"] = type_total
    m["bug_type_excluded_placeholder"] = type_excluded
    m["joint_exact_match"] = joint/len(gold) if gold else 0.0
    if deltas:
        ds = sorted(deltas)
        m["line_grounding"] = {"n": len(ds), "in_bounds": lg_in, "out_of_bounds": lg_out,
            "in_bounds_rate": lg_in/len(ds),
            "delta_mean": sum(ds)/len(ds), "delta_median": ds[len(ds)//2],
            "delta_min": ds[0], "delta_max": ds[-1],
            "exact": sum(1 for d in ds if d==0)}
    m["per_operator"] = {k: {"n":v["n"],
        "recall": v["flagged"]/v["n"] if v["n"] else 0.0,
        "localization_accuracy": v["localized"]/v["flagged"] if v["flagged"] else 0.0,
        "bug_type_accuracy": (v["type_correct"]/v["type_scored"] if v["type_scored"] else None)}
        for k,v in sorted(per.items())}
    # Execution-scored witnesses (only when a prediction carries one).
    flagged=[(it,preds[it["id"]]["witness"]) for it in gold if it["id"] in preds and not preds[it["id"]].get("format_error") and preds[it["id"]].get("verdict")=="buggy" and preds[it["id"]].get("witness") and it["status"]=="buggy" and it.get("source_id")]
    if flagged:
        from .corpus import CORPUS as _C
        from .mutations import canonicalize as _canon
        from .sandbox import verify_witness_sandboxed as _vw
        _clean={e["source_id"]:_canon(e["code"]) for e in _C}
        _sc=[(it,w) for it,w in flagged if it["source_id"] in _clean]
        _ver=sum(1 for it,w in _sc if _vw(_clean[it["source_id"]], it["code"], w))
        if _sc: m.update({"witness_scored":len(_sc),"witness_verified":_ver,"witness_verified_rate":_ver/len(_sc)})
    # Bootstrap CIs use basic metrics only (no recursion).
    det_ci = _bootstrap_ci(gold, predictions, _det)
    f1_ci = _bootstrap_ci(gold, predictions, _f1)
    m["detection_accuracy_ci95"] = det_ci
    m["f1_ci95"] = f1_ci
    return m

def format_report(metrics):
    lines = [
        f"items scored:          {metrics['n']} (missing predictions: {metrics['missing_predictions']})",
        f"format failures:       {metrics.get('format_failures',0)} (rate {metrics.get('format_failure_rate',0):.3f}) - INVALID, not clean",
        f"detection accuracy:    {metrics['detection_accuracy']:.3f}  95% CI [{metrics.get('detection_accuracy_ci95',(0,0))[0]:.3f}, {metrics.get('detection_accuracy_ci95',(0,0))[1]:.3f}]",
        f"bug recall:            {metrics['bug_recall']:.3f}",
        f"localization accuracy: {metrics['localization_accuracy']:.3f}",
        f"false-positive rate:   {metrics['false_positive_rate']:.3f}",
        f"precision / F1:        {metrics.get('precision',0):.3f} / {metrics.get('f1',0):.3f}  95% CI [{metrics.get('f1_ci95',(0,0))[0]:.3f}, {metrics.get('f1_ci95',(0,0))[1]:.3f}]",
        f"balanced accuracy:     {metrics.get('balanced_accuracy',0):.3f}",
        (f"bug_type accuracy:     {metrics['bug_type_accuracy']:.3f}" if metrics.get('bug_type_accuracy') is not None else f"bug_type accuracy:     N/A (excluded: {metrics.get('bug_type_excluded_placeholder',0)} placeholder gold labels, not a taxonomy)"),
        f"joint exact-match:     {metrics.get('joint_exact_match',0):.3f}",
    ]
    if "line_grounding" in metrics:
        g = metrics["line_grounding"]
        lines.append(f"line grounding:        {g['in_bounds']}/{g['n']} in-bounds (rate {g['in_bounds_rate']:.3f}), {g['out_of_bounds']} out-of-bounds, delta mean {g['delta_mean']:+.1f} median {g['delta_median']:+d} range [{g['delta_min']:+d}, {g['delta_max']:+d}], exact {g['exact']}")
    if "witness_verified_rate" in metrics:
        lines.append(f"witness execution:     {metrics['witness_verified']}/{metrics['witness_scored']} verified (rate {metrics['witness_verified_rate']:.3f})")
    if metrics.get("per_operator"):
        lines.append("per-operator (n, recall, loc, type):")
        for op, v in metrics["per_operator"].items():
            t = f"{v['bug_type_accuracy']:.2f}" if v.get('bug_type_accuracy') is not None else "N/A"
            lines.append(f"  {op:20s} n={v['n']:3d} recall={v['recall']:.2f} loc={v['localization_accuracy']:.2f} type={t}")
    return "\n".join(lines)

def main(argv=None):
    p=argparse.ArgumentParser(description="Score Reviewer predictions.")
    p.add_argument("--gold", required=True); p.add_argument("--preds", required=True)
    a=p.parse_args(argv)
    print(format_report(score(load_jsonl(a.gold), load_jsonl(a.preds))))
    return 0
if __name__=="__main__": raise SystemExit(main())
