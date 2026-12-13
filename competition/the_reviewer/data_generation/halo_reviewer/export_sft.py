"""Export dataset items as SFT examples (Halo/chat format).

Each row: {"messages": [user=prompt, assistant=target JSON],
"meta": {id, source_id, split, status, witness_verified}}.
Buggy targets carry an execution-verified witness derived from the
source function's own tests (find_witness); buggy items with no
distinguishing test call are exported with witness=null and flagged
witness_verified=false rather than dropped, so coverage stays visible.
NOTE: exact Halo SFT field names are unconfirmed pre-acceptance; the
messages format is the standard chat-SFT shape and meta is ours.
Usage: python -m halo_reviewer.export_sft --data data/train.jsonl --out data/sft_train.jsonl
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from .corpus import CORPUS
from .mutations import canonicalize
from .schema import build_prompt, format_target, parse_review
from .scorer import load_jsonl
from .witness import find_witness

_CLEAN = {e["source_id"]: (canonicalize(e["code"]), e["tests"]) for e in CORPUS}

def export(items: list[dict]) -> tuple[list[dict], dict]:
    rows, verified, unverified = [], 0, 0
    for item in items:
        witness = None
        if item["status"] == "buggy":
            if item["source_id"] in _CLEAN:
                clean_code, tests = _CLEAN[item["source_id"]]
                witness = find_witness(clean_code, item["code"], tests)
            else:
                # Repo-grounded items carry their harvest-verified witness.
                witness = item.get("witness")
            if witness: verified += 1
            else: unverified += 1
        target = format_target(item, witness)
        parse_review(target)  # self-check: every exported target must parse
        rows.append({"messages":[{"role":"user","content":build_prompt(item["code"])},{"role":"assistant","content":target}],
                     "meta":{"id":item["id"],"source_id":item["source_id"],"split":item["split"],"status":item["status"],"witness_verified": bool(witness) if item["status"]=="buggy" else None}})
    return rows, {"n": len(rows), "buggy_witness_verified": verified, "buggy_witness_unverified": unverified}

def main(argv=None) -> int:
    p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows, stats = export(load_jsonl(a.data))
    with Path(a.out).open("w") as fh:
        for r in rows: fh.write(json.dumps(r)+"\n")
    print(f"wrote {stats['n']} SFT rows -> {a.out} (witness verified {stats['buggy_witness_verified']}, unverified {stats['buggy_witness_unverified']})")
    return 0
if __name__ == "__main__": raise SystemExit(main())
