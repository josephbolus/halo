"""Score a model on The Reviewer's frozen eval sets.

Loads Muse Glimmer 30B (base, or base + a LoRA adapter), greedily generates a
review for every item in the three frozen eval files, parses each reply with
the strict schema (a reply that is not exactly one JSON object is a format
failure and scores INVALID, never as "clean"), stops generation at the first
complete JSON object, and scores the predictions with the frozen scorer —
including sandboxed execution of every claimed witness against the clean
reference implementation.

Usage:
    python3 run_eval.py --model meta-models/Muse-Glimmer-30B \
        [--adapter <hf-repo-or-path>] [--seed 17] \
        [--eval-dir eval_data] [--out-dir results]

Writes preds_<set>.jsonl and report_<set>.txt per eval set, plus summary.json
with the balanced accuracy of every set. Runs inside the Halo 1.3.1 image
(torch + transformers + peft are preinstalled there).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from halo_reviewer.schema import build_prompt, parse_review  # noqa: E402
from halo_reviewer.scorer import format_report, load_jsonl, score  # noqa: E402

BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
EVAL_SETS = ["eval", "ood_paired", "ood_regtest_loc_v2"]


def _json_complete(text: str) -> bool:
    """True once the text holds one balanced top-level JSON object (the
    Dec 3 harness fix — without a stop, a base model rambles into a second
    block and every reply scores unparseable)."""
    start = text.find("{")
    if start < 0:
        return False
    depth = 0
    in_str = False
    esc = False
    for ch in text[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


def _first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return text
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a model on The Reviewer's frozen evals.")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--adapter", default=None, help="LoRA adapter repo/path on top of --model")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--eval-dir", default=str(Path(__file__).parent / "eval_data"))
    p.add_argument("--out-dir", default="results")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--sets", default=None,
                   help="comma-separated subset of eval sets to run "
                        "(default: all); scoring is unchanged")
    args = p.parse_args(argv)

    import torch
    from transformers import (AutoModelForImageTextToText, AutoTokenizer,
                              StoppingCriteria, StoppingCriteriaList)

    torch.manual_seed(args.seed)

    class _JsonStop(StoppingCriteria):
        def __init__(self, tokenizer, prompt_len):
            self.tokenizer = tokenizer
            self.prompt_len = prompt_len

        def __call__(self, input_ids, scores, **kwargs):
            text = self.tokenizer.decode(
                input_ids[0][self.prompt_len:], skip_special_tokens=True)
            return _json_complete(text)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    # Render with the same chat template the SFT recipe trains with, when the
    # Halo checkout's copy is reachable; otherwise fall back to the hub one.
    for cand in (Path.cwd() / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
                 Path(__file__).resolve().parents[2] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"):
        if cand.exists():
            tokenizer.chat_template = cand.read_text()
            break

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=BASE_REVISION if args.model == BASE_MODEL else None,
        torch_dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    eval_sets = ([s.strip() for s in args.sets.split(",") if s.strip()]
                 if args.sets else EVAL_SETS)
    for name in eval_sets:
        gold_path = Path(args.eval_dir) / f"{name}.jsonl"
        gold = load_jsonl(gold_path)
        preds = []
        for item in gold:
            messages = [{"role": "user", "content": build_prompt(item["code"])}]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            stop = StoppingCriteriaList([_JsonStop(tokenizer, inputs["input_ids"].shape[1])])
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    do_sample=False, stopping_criteria=stop,
                    pad_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            try:
                parsed = parse_review(_first_json_object(text))
                preds.append({"id": item["id"], "verdict": parsed["verdict"],
                              "line": parsed["line"], "bug_type": parsed["bug_type"],
                              "witness": parsed["witness"]})
            except Exception:
                preds.append({"id": item["id"], "verdict": "clean", "line": None,
                              "bug_type": None, "witness": None, "format_error": True})
        preds_path = out_dir / f"preds_{name}.jsonl"
        with preds_path.open("w") as f:
            for pred in preds:
                f.write(json.dumps(pred) + "\n")
        result = score(gold, preds)
        (out_dir / f"report_{name}.txt").write_text(format_report(result))
        summary[name] = {
            "n": result.get("n"),
            "balanced_accuracy": result.get("balanced_accuracy"),
            "detection_accuracy": result.get("detection_accuracy"),
            "bug_recall": result.get("bug_recall"),
            "format_failure_rate": result.get("format_failure_rate"),
            "witness_verified_rate": result.get("witness_verified_rate"),
        }
        print(f"[{name}] balanced_accuracy={summary[name]['balanced_accuracy']}")
    (out_dir / "summary.json").write_text(json.dumps(
        {"model": args.model, "adapter": args.adapter, "seed": args.seed, "sets": summary}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
