"""Teacher-trace rejection sampling (queue #-2, judge order #3 Dec 1 16:51).

Muse Spark (Meta Model API, Standard tier) reviews train-split items
with EXACTLY the student prompt (schema.build_prompt) — no oracle hints,
no gold labels anywhere in the request. A trace is kept only if it is
fully execution/format verified against ground truth:

- parse_review passes (strict single-JSON schema);
- verdict matches the gold status;
- buggy: line == gold bug_line AND bug_type == gold bug_type AND the
  teacher's witness verifies in the subprocess sandbox against the
  item's clean reference (paired twin / corpus original);
- clean: parser already forces line/bug_type/witness = null.

Kept traces become SFT rows in the export_sft chat format, with the
teacher's own reason text (richer than the template explanations).
Selection is deterministic and balanced: equal buggy/clean, buggy
stratified round-robin across bug types. Spend is estimated from
character counts at Standard-tier rates ($1.25/1M in, $4.25/1M out,
~4 chars/token, rounded up) and accumulated in a state file; the run
refuses to start a call that would cross the $50 hard cap.
"""
from __future__ import annotations
import argparse, json, math, subprocess, sys
from collections import defaultdict
from pathlib import Path

from .corpus import CORPUS
from .mutations import canonicalize
from .sandbox import verify_witness_sandboxed
from .schema import build_prompt, parse_review
from .scorer import load_jsonl

MODEL = "muse-spark-1.3"
SYSTEM = "You are a meticulous code reviewer. Reply with exactly one JSON object and nothing else."
IN_RATE, OUT_RATE = 1.25 / 1e6, 4.25 / 1e6
CAP_USD = 50.0
HELPER = Path.home() / "workspace/custom-connectors/custom.meta-model-api/bin/meta_api.py"

_CORPUS_CLEAN = {e["source_id"]: canonicalize(e["code"]) for e in CORPUS}


def clean_reference(item: dict, by_source: dict[str, str]) -> str | None:
    if item["source_id"] in by_source:
        return by_source[item["source_id"]]
    return _CORPUS_CLEAN.get(item["source_id"])


def select_items(items: list[dict], n_per_class: int) -> list[dict]:
    """Deterministic balanced selection: n clean + n buggy (stratified)."""
    train = [i for i in items if i.get("split", "train") == "train"]
    cleans = sorted((i for i in train if i["status"] == "clean"), key=lambda i: i["id"])
    by_type: dict[str, list[dict]] = defaultdict(list)
    for i in sorted((i for i in train if i["status"] == "buggy"), key=lambda i: i["id"]):
        by_type[i["bug_type"]].append(i)
    buggy: list[dict] = []
    types = sorted(by_type)
    while len(buggy) < n_per_class and any(by_type[t] for t in types):
        for t in types:
            if by_type[t] and len(buggy) < n_per_class:
                buggy.append(by_type[t].pop(0))
    return cleans[:n_per_class] + buggy


def verify_trace(item: dict, reply: dict, clean_code: str | None) -> tuple[bool, str]:
    try:
        obj = parse_review(json.dumps(reply))
    except ValueError as e:
        return False, f"format: {e}"
    if item["status"] == "clean":
        return (obj["verdict"] == "clean"), "verdict mismatch" if obj["verdict"] != "clean" else "ok"
    if obj["verdict"] != "buggy":
        return False, "verdict mismatch"
    if obj["line"] != item["bug_line"]:
        return False, f"line mismatch {obj['line']} != {item['bug_line']}"
    if obj["bug_type"] != item["bug_type"]:
        return False, f"type mismatch {obj['bug_type']} != {item['bug_type']}"
    if clean_code is None:
        return False, "no clean reference for witness check"
    if not verify_witness_sandboxed(clean_code, item["code"], obj["witness"]):
        return False, "witness not execution-verified"
    return True, "ok"


def est_cost(user: str, reply_text: str) -> float:
    in_tok = math.ceil((len(SYSTEM) + len(user)) / 4)
    out_tok = math.ceil(len(reply_text) / 4)
    return in_tok * IN_RATE + out_tok * OUT_RATE


def live_caller(system: str, user: str) -> dict:
    payload = json.dumps({"model": MODEL, "system": system, "user": user})
    proc = subprocess.run([sys.executable, str(HELPER), "complete"],
                          input=payload, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"meta_api exit {proc.returncode}: {proc.stderr[:300]}")
    return json.loads(proc.stdout)


def generate(items: list[dict], caller, spend_state: dict,
             by_source: dict[str, str]) -> tuple[list[dict], dict]:
    rows, stats = [], {"attempted": 0, "kept": 0, "kept_buggy": 0, "kept_clean": 0,
                       "rejected": defaultdict(int), "spend_usd": 0.0}
    for item in items:
        prompt = build_prompt(item["code"])
        if spend_state["spent_usd"] + stats["spend_usd"] + 0.01 > CAP_USD:
            stats["rejected"]["budget_cap"] += 1
            break
        stats["attempted"] += 1
        try:
            reply = caller(SYSTEM, prompt)
        except Exception as e:
            stats["rejected"][f"api_error: {str(e)[:80]}"] += 1
            continue
        stats["spend_usd"] += est_cost(prompt, json.dumps(reply))
        ok, why = verify_trace(item, reply, clean_reference(item, by_source))
        if not ok:
            stats["rejected"][why.split(":")[0] if why.startswith("format") else why] += 1
            continue
        target = json.dumps(reply)
        parse_review(target)
        rows.append({"messages": [{"role": "user", "content": prompt},
                                  {"role": "assistant", "content": target}],
                     "meta": {"id": item["id"], "source_id": item["source_id"],
                              "split": item["split"], "status": item["status"],
                              "teacher": MODEL, "witness_verified": True if item["status"] == "buggy" else None}})
        stats["kept"] += 1
        stats["kept_buggy" if item["status"] == "buggy" else "kept_clean"] += 1
    stats["rejected"] = dict(stats["rejected"])
    return rows, stats


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-per-class", type=int, default=10)
    p.add_argument("--spend-state", default="data/teacher_spend.json")
    a = p.parse_args(argv)
    items: list[dict] = []
    for f in a.data:
        items.extend(load_jsonl(f))
    by_source = {i["source_id"]: i["code"] for i in items if i["status"] == "clean"}
    state_path = Path(a.spend_state)
    state = json.loads(state_path.read_text()) if state_path.exists() else {"spent_usd": 0.0, "kept_total": 0}
    selected = select_items(items, a.n_per_class)
    print(f"selected {len(selected)} items ({sum(1 for i in selected if i['status']=='buggy')} buggy); prior spend ${state['spent_usd']:.4f}")
    rows, stats = generate(selected, live_caller, state, by_source)
    state["spent_usd"] += stats["spend_usd"]
    state["kept_total"] += stats["kept"]
    state_path.write_text(json.dumps(state, indent=1))
    with Path(a.out).open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({**stats, "cumulative_spend_usd": round(state["spent_usd"], 4)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
