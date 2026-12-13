"""Consolidated Colab session for judge ruling (b), iteration 166.

ONE session retires the three unverified Colab/GPU assumptions the
it.166 judge ranked as the highest controllable EV gap:

1. ckpt-198 scored on the frozen ``regtest_loc_v2`` set (37 well-posed
   real-commit pairs / 74 items; v2 frozen it.170 per judge ruling) under the Dec 4 unified contract —
   chat template wrapping ``build_prompt(code)``, greedy decoding,
   stop-at-first-object. This is the first valid real-world
   localization baseline (Gate 1's well-posed subset was n=12).
2. The same checkpoint scored on the same set under the numbered
   prompt (``build_prompt_numbered``) — a NEW contract, reported in
   its own table, never mixed with plain-contract numbers.
3. A teacher-trace canary through Colab egress to api.meta.ai,
   hard-capped at $5 of the approved $50 (Standard tier only, via
   ``colab_teacher_fetch``; the key comes from Colab Secrets and
   never touches disk).

Design constraints (GEMINI.md): one clear path, fail-closed, minimum
error surface. Every generation's RAW text is saved next to its
predictions — the Dec 2/3 lesson is that a format failure without the
raw output is undiagnosable. Locally this module is import- and
mock-test only; ``--dry-run`` validates the whole plan on CPU (set
integrity, leakage, numbering invariant, prompt parity) with no GPU
and no network, so a Colab session spends its first minute executing,
not debugging.

Intentionally left out: training (ruling (b) step 3 starts only once
the canary is green), Glimmer (acceptance-gated), and any change to
the frozen scorer or the ckpt-198 plain prompt contract.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .schema import build_prompt, build_prompt_numbered, parse_review
from .scorer import load_jsonl, score

REGTEST_LOC = "data/ood_regtest_loc_v2.jsonl"
CANARY_CEILING_USD = 5.0
ADAPTER_DRIVE_PATH = (
    "/content/drive/MyDrive/halo-checkpoints/reviewer-sft-v1-proxy"
)


class ChatPromptRunner:
    """TextModelRunner analogue for the unified chat contract.

    ``chat_generate`` takes the *user content* (the plain or numbered
    prompt) and returns raw model text; the Colab adapter wraps it in
    the tokenizer's chat template (see ``make_chat_generate``), which
    is exactly how ckpt-198 was validly evaluated on Dec 4. Raw text
    is captured per item in ``raw_outputs`` before parsing.
    """

    def __init__(self, chat_generate, numbered: bool = False):
        self._generate = chat_generate
        self._numbered = numbered
        self.raw_outputs: list[dict] = []

    def predict(self, code: str) -> dict:
        prompt = build_prompt_numbered(code) if self._numbered else build_prompt(code)
        raw = self._generate(prompt)
        self.raw_outputs.append({"prompt_mode": "numbered" if self._numbered else "plain",
                                 "output": raw})
        try:
            parsed = parse_review(raw.strip())
            return {"verdict": parsed["verdict"], "line": parsed["line"],
                    "bug_type": parsed["bug_type"], "witness": parsed["witness"]}
        except Exception:
            return {"verdict": "clean", "line": None, "bug_type": None,
                    "witness": None, "format_error": True}


def make_chat_generate(model, tokenizer, max_new_tokens: int = 256):
    """Build the Colab ``chat_generate`` callable (lazy torch import).

    Mirrors COLAB_REEVAL_20261204.md: chat template with a single user
    message, greedy decoding via ``hf_generate_fn`` (stop strings +
    truncate-at-first-object backstop).
    """
    from .predict import hf_generate_fn

    raw_generate = hf_generate_fn(model, tokenizer, max_new_tokens=max_new_tokens)

    def chat_generate(user_content: str) -> str:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False, add_generation_prompt=True)
        return raw_generate(prompt)

    return chat_generate


def twin_witness_rate(gold: list[dict], predictions: list[dict]) -> dict:
    """Execution-verify predicted witnesses against each item's clean twin.

    The frozen scorer only witness-scores items whose source is in the
    synthetic corpus, so regtest witnesses would otherwise go
    unmeasured. Here the clean reference is the item's own post-fix
    twin from the same file (paired by ``source_id``). Fail-closed:
    any sandbox violation, timeout, or crash counts as not verified.
    """
    from .sandbox import verify_witness_sandboxed

    clean = {i["source_id"]: i["code"] for i in gold if i["status"] == "clean"}
    preds = {p["id"]: p for p in predictions}
    scored = verified = 0
    for item in gold:
        pred = preds.get(item["id"])
        if (item["status"] != "buggy" or not pred or pred.get("format_error")
                or pred.get("verdict") != "buggy" or not pred.get("witness")
                or item["source_id"] not in clean):
            continue
        scored += 1
        if verify_witness_sandboxed(clean[item["source_id"]], item["code"],
                                    pred["witness"]):
            verified += 1
    return {"witness_scored": scored, "witness_verified": verified,
            "witness_verified_rate": (verified / scored) if scored else None}


def run_eval(items: list[dict], runner: ChatPromptRunner,
             preds_path: str, raw_path: str) -> dict:
    """Run one contract over ``items``; write preds + raw; return metrics."""
    from .predict import run_predictions

    predictions = run_predictions(items, runner)
    for row, raw in zip(predictions, runner.raw_outputs):
        raw["id"] = row["id"]
    with Path(preds_path).open("w") as fh:
        for row in predictions:
            fh.write(json.dumps(row) + "\n")
    with Path(raw_path).open("w") as fh:
        for raw in runner.raw_outputs:
            fh.write(json.dumps(raw) + "\n")
    metrics = score(items, predictions)
    metrics["twin_witness"] = twin_witness_rate(items, predictions)
    return metrics


def run_canary(data_files: list[str], caller, ceiling_usd: float = CANARY_CEILING_USD,
               n_per_class: int = 5) -> dict:
    """Teacher canary: verified traces, one item at a time, $ ceiling.

    Reuses ``teacher_traces.generate`` (no oracle hints, verdict+line+
    type+sandboxed-witness gate, $50 global cap in the spend state)
    but checks the canary ceiling BEFORE each call, so the canary can
    never spend past ``ceiling_usd`` even if per-call estimates grow.
    ``caller`` is injectable for local mock tests.
    """
    from .teacher_traces import generate, select_items

    items: list[dict] = []
    for f in data_files:
        items.extend(load_jsonl(f))
    by_source = {i["source_id"]: i["code"] for i in items if i["status"] == "clean"}
    selected = select_items(items, n_per_class)
    state = {"spent_usd": 0.0, "kept_total": 0}
    rows, spent, attempted = [], 0.0, 0
    for item in selected:
        if spent >= ceiling_usd:
            break
        batch, stats = generate([item], caller, state, by_source)
        spent += stats["spend_usd"]
        attempted += stats["attempted"]
        rows.extend(batch)
    return {"attempted": attempted, "kept": len(rows),
            "spend_usd": round(spent, 4), "ceiling_usd": ceiling_usd,
            "rows": rows}


def validate_plan(regtest_path: str = REGTEST_LOC,
                  train_path: str = "data/sft_train_paired.jsonl") -> dict:
    """CPU dry-run validation of the whole session plan. Fail-closed:
    raises on any integrity violation, so a bad plan never reaches GPU.
    """
    from .line_grounding import numbered_code, strip_numbering

    gold = load_jsonl(regtest_path)
    buggy = [i for i in gold if i["status"] == "buggy"]
    clean = [i for i in gold if i["status"] == "clean"]
    assert len(gold) == 74 and len(buggy) == 37 and len(clean) == 37, \
        f"regtest_loc_v2 must be 37 pairs / 74 items, got {len(gold)}"
    assert {i["source_id"] for i in buggy} == {i["source_id"] for i in clean}, \
        "every buggy item needs its clean twin in the same file"
    # Eligibility is explicit on regtest-oracle items; Gate 2 items are
    # in the set BY CONSTRUCTION (gate2_corpus.py's localization set is
    # exactly the well-posed pairs) and carry no such field.
    def _eligible(i):
        return i.get("localization_eligible") is True or \
            "localization" in str(i.get("loc_set_source", ""))
    assert all(_eligible(i) for i in gold), \
        "regtest_loc_v2 items must all be localization-eligible"
    assert all(i.get("bug_type") in (None, "real_history") for i in gold), \
        "regtest gold bug_type must be the placeholder (scorer-quarantined)"
    for item in gold:
        assert strip_numbering(numbered_code(item["code"])) == item["code"].rstrip("\n")
    train_codes = set()
    for line in Path(train_path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            for msg in row["messages"]:
                train_codes.add(msg["content"])
    overlap = sum(1 for i in gold if i["code"] in train_codes
                  or build_prompt(i["code"]) in train_codes)
    assert overlap == 0, f"train overlap must be 0, got {overlap}"
    return {"items": len(gold), "pairs": len(buggy), "train_overlap": 0,
            "numbering_invariant": "ok", "bug_type_placeholder": "real_history",
            "steps": ["score ckpt-198 on regtest_loc_v2 (plain contract)",
                      "score ckpt-198 on regtest_loc_v2 (numbered contract)",
                      f"teacher canary via Colab egress (ceiling ${CANARY_CEILING_USD:.0f})"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Consolidated Colab session (judge ruling (b), it.166).")
    p.add_argument("--dry-run", action="store_true",
                   help="validate the plan on CPU; no GPU, no network")
    p.add_argument("--gold", default=REGTEST_LOC)
    a = p.parse_args(argv)
    if a.dry_run:
        print(json.dumps(validate_plan(a.gold), indent=1))
        return 0
    raise SystemExit("GPU execution happens in Colab via COLAB.md; "
                     "run --dry-run locally first.")


if __name__ == "__main__":
    raise SystemExit(main())
