"""Stage-2 pair builder (judge 2026-12-02 §6.3; creative angle #10).

Turns on-policy rollouts of the SFT checkpoint on TRAIN-split items
into (a) DPO preference pairs and (b) rejection-sampled SFT (RFT) rows.
Every rollout is classified by the SAME execution verifier the teacher
pipeline uses (teacher_traces.verify_trace: strict parse, verdict +
line + type match, witness executed in the subprocess sandbox against
the item's clean reference). No LLM judge anywhere.

Pair rule (judge's wording): chosen = a verified rollout; rejected = a
PLAUSIBLE but unverified rollout for the same item (parses cleanly but
is wrong on verdict/line/type, or its witness does not execute-diverge).
Format failures are counted but never used as rejected — training
against garbage teaches nothing about plausible errors.

Fail-closed rules:
- any gold item whose split is not "train" aborts the run (the frozen
  eval must never become training signal);
- rollouts for unknown ids are counted and dropped;
- an item contributes at most one pair (first verified / first
  plausible-rejected, deterministic id order).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .schema import build_prompt, parse_review
from .scorer import load_jsonl
from .teacher_traces import clean_reference, verify_trace

_REVIEW_FIELDS = ("verdict", "line", "bug_type", "witness", "reason")


def rollout_reply(row: dict) -> tuple[dict | None, str | None]:
    """Normalize one rollout row to (reply_dict, raw_text).

    Accepts {"prediction": {...}}, {"review": {...}}, {"text"/"raw": str},
    or a flat prediction row ({verdict, line, ...} as written by predict.py).
    """
    for key in ("prediction", "review"):
        if isinstance(row.get(key), dict):
            return row[key], json.dumps(row[key])
    for key in ("text", "raw", "output"):
        if isinstance(row.get(key), str):
            try:
                return parse_review(row[key]), row[key]
            except ValueError:
                return None, row[key]
    if "verdict" in row:
        reply = {k: row.get(k) for k in _REVIEW_FIELDS}
        return reply, json.dumps(reply)
    return None, None


def classify(item: dict, row: dict, clean_code: str | None) -> tuple[str, str, dict | None]:
    """Return (kind, reason, reply): kind in verified|plausible|format."""
    if row.get("format_error"):
        return "format", "format_error flag", None
    reply, raw = rollout_reply(row)
    if reply is None:
        return "format", "unparseable rollout", None
    try:
        parse_review(json.dumps(reply))
    except ValueError as e:
        return "format", f"format: {e}", reply
    ok, why = verify_trace(item, reply, clean_code)
    if ok:
        return "verified", "ok", reply
    return "plausible", why, reply


def build_pairs(gold: list[dict], rollouts: list[dict]) -> tuple[list[dict], list[dict], dict]:
    for item in gold:
        if item.get("split", "train") != "train":
            raise ValueError(f"gold item {item.get('id')} is split={item.get('split')!r}; "
                             "Stage-2 pairs are train-split only")
    by_id = {i["id"]: i for i in gold}
    by_source = {i["source_id"]: i["code"] for i in gold if i["status"] == "clean"}
    per_item: dict[str, dict[str, dict | None]] = defaultdict(
        lambda: {"verified": None, "plausible": None, "plausible_reason": None})
    stats = Counter()
    for row in sorted(rollouts, key=lambda r: (str(r.get("id")), json.dumps(r, sort_keys=True))):
        item = by_id.get(row.get("id"))
        if item is None:
            stats["unknown_id"] += 1
            continue
        kind, why, reply = classify(item, row, clean_reference(item, by_source))
        stats[kind] += 1
        slot = per_item[item["id"]]
        if kind == "verified" and slot["verified"] is None:
            slot["verified"] = reply
        elif kind == "plausible" and slot["plausible"] is None:
            slot["plausible"] = reply
            slot["plausible_reason"] = why
    pairs, rft = [], []
    for item in sorted(gold, key=lambda i: i["id"]):
        slot = per_item.get(item["id"])
        if not slot or slot["verified"] is None:
            continue
        prompt = build_prompt(item["code"])
        chosen = json.dumps(slot["verified"])
        rft.append({"messages": [{"role": "user", "content": prompt},
                                 {"role": "assistant", "content": chosen}],
                    "meta": {"id": item["id"], "source_id": item["source_id"],
                             "split": "train", "status": item["status"],
                             "stage2": "rft", "witness_verified": True if item["status"] == "buggy" else None}})
        if slot["plausible"] is not None:
            pairs.append({"id": item["id"], "source_id": item["source_id"],
                          "prompt": prompt, "chosen": chosen,
                          "rejected": json.dumps(slot["plausible"]),
                          "rejected_reason": slot["plausible_reason"]})
    stats.update({"items": len(gold), "pairs": len(pairs), "rft_rows": len(rft)})
    return pairs, rft, dict(stats)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build Stage-2 DPO pairs + RFT rows from checkpoint rollouts.")
    p.add_argument("--gold", nargs="+", required=True)
    p.add_argument("--rollouts", required=True)
    p.add_argument("--pairs-out", required=True)
    p.add_argument("--rft-out", required=True)
    a = p.parse_args(argv)
    gold: list[dict] = []
    for f in a.gold:
        gold.extend(load_jsonl(f))
    pairs, rft, stats = build_pairs(gold, load_jsonl(a.rollouts))
    for path, rows in ((a.pairs_out, pairs), (a.rft_out, rft)):
        with Path(path).open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(json.dumps(stats, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
