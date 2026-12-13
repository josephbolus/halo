"""Proxy-model QLoRA SFT — pipeline fallback while Glimmer is gated.

Muse Glimmer's weights/endpoint are acceptance-gated (see
``configs/sft_qlora.json`` ``base_model_note``), and this VM has no GPU.
This script trains the *same* SFT data, config, and output contract on a
small permissively-licensed proxy coder model, so the full
train -> predict -> score pipeline gets an empirical signal now. It
measures the PIPELINE + a proxy signal, not Glimmer itself.

All heavy imports (torch/transformers/peft) are lazy — inside functions —
so the module imports and ``--dry-run`` works with none of them installed.

Usage:
    python -m halo_reviewer.train_proxy --dry-run
    python -m halo_reviewer.train_proxy --base-model Qwen/Qwen2.5-Coder-1.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .train_sft import dry_run as _foundation_dry_run
from .train_sft import load_config

DEFAULT_PROXY_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
GLIMMER_NOTE = (
    "Muse Glimmer itself is acceptance-gated (exact identifier unconfirmed "
    "until acceptance), so this run measures the PIPELINE + a proxy signal, "
    "not Glimmer."
)


def dry_run(config_path: str | Path = "configs/sft_qlora.json",
            base_model: str = DEFAULT_PROXY_MODEL,
            max_steps: int | None = None) -> dict:
    """Validate config + every SFT row + disjointness; return the plan.

    Reuses ``train_sft.dry_run``, which loads the config via
    ``load_config``, parses every assistant target with
    ``schema.parse_review``, and raises on any train/eval source leak.
    """
    cfg = load_config(config_path)
    plan = _foundation_dry_run(config_path)
    output_dir = f"{cfg['output_dir']}-proxy"
    steps = max_steps if max_steps is not None else plan["optimizer_steps"]
    result = {
        **plan,
        "mode": "dry-run",
        "proxy_base_model": base_model,
        "configured_base_model": cfg["base_model"],
        "glimmer_note": GLIMMER_NOTE,
        "note": GLIMMER_NOTE,
        "output_dir": output_dir,
        "max_steps": max_steps,
        "planned_optimizer_steps": steps,
        "rows_validated": plan["train"]["n"] + plan["eval"]["n"],
    }
    # The foundation plan's execute_blocked is about Glimmer; the proxy
    # path is executable wherever a GPU + the HF stack are installed.
    result.pop("execute_blocked", None)
    return result


def training_args_kwargs(t: dict, output_dir: str, n_rows: int,
                         max_steps: int | None = None) -> dict:
    """Pure TrainingArguments kwargs for a config's ``training`` section.

    Single source of truth for the argument set: ``train()`` splats this
    dict into ``TrainingArguments(**...)``, so a duplicated keyword
    argument (the 2026-12-02 duplicate-``save_strategy`` SyntaxError
    that made the module non-importable) is structurally impossible.
    No heavy imports — unit-testable on a CPU-only box.

    Checkpoint policy defaults are reclaim-safe: ``save_total_limit``
    falls back to 3 when the config leaves it unset, so a checkpointing
    config can never fill the disk/Drive with unbounded checkpoints.
    """
    import math
    eff_batch = t["per_device_batch_size"] * t["gradient_accumulation_steps"]
    steps_per_epoch = math.ceil(n_rows / eff_batch)
    total_steps = max_steps if max_steps else steps_per_epoch * t["epochs"]
    # warmup_ratio was removed from TrainingArguments in newer
    # transformers; compute warmup_steps from the planned run length
    # instead (same ratio).
    warmup_steps = max(1, int(total_steps * t["warmup_ratio"]))
    return {
        "output_dir": output_dir,
        "num_train_epochs": t["epochs"],
        "max_steps": max_steps or -1,
        "per_device_train_batch_size": t["per_device_batch_size"],
        "gradient_accumulation_steps": t["gradient_accumulation_steps"],
        "learning_rate": t["learning_rate"],
        "lr_scheduler_type": t["lr_scheduler"],
        "warmup_steps": warmup_steps,
        "logging_steps": t["logging_steps"],
        "seed": t["seed"],
        "report_to": [],
        "gradient_checkpointing": bool(t.get("gradient_checkpointing", False)),
        "gradient_checkpointing_kwargs": (
            {"use_reentrant": False} if t.get("gradient_checkpointing") else None),
        "save_strategy": t.get("save_strategy", "no"),
        "save_steps": int(t.get("save_steps", 500)),
        "save_total_limit": t.get("save_total_limit") or 3,
    }


def train(config_path: str | Path = "configs/sft_qlora.json",
          base_model: str = DEFAULT_PROXY_MODEL,
          max_steps: int | None = None,
          resume_from_checkpoint: str | None = None,
          output_dir_override: str | None = None) -> str:
    """Real QLoRA SFT run (Colab/GPU only). Returns the adapter output dir."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig, Trainer, TrainingArguments)

    cfg = load_config(config_path)
    base = Path(config_path).resolve().parent.parent
    t, lora = cfg["training"], cfg["lora"]
    # On Colab, pass --output-dir under the mounted Google Drive: the
    # /content VM disk is ephemeral and a runtime reclaim deletes any
    # checkpoint saved there (the Round-3 run died at step 264/273).
    output_dir = output_dir_override or str(base / f"{cfg['output_dir']}-proxy")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = None
    if torch.cuda.is_available() and cfg.get("quantization", {}).get("load_in_4bit"):
        q = cfg["quantization"]
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=q.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=quant,
        device_map="auto" if torch.cuda.is_available() else None)
    if quant is not None:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    if t.get("gradient_checkpointing"):
        # Required for PEFT + gradient checkpointing: lets grads flow to the
        # LoRA adapters through the checkpointed (frozen-input) embeddings.
        model.enable_input_require_grads()

    from .scorer import load_jsonl
    rows = load_jsonl(base / cfg["data"]["train"])
    max_len = t["max_seq_len"]

    def encode(row):
        msgs = row["messages"]
        prompt = tokenizer.apply_chat_template(
            msgs[:1], tokenize=False, add_generation_prompt=True)
        full = prompt + msgs[1]["content"] + tokenizer.eos_token
        ids = tokenizer(full, truncation=True, max_length=max_len)["input_ids"]
        prompt_len = len(tokenizer(prompt, truncation=True,
                                   max_length=max_len)["input_ids"])
        labels = [-100] * min(prompt_len, len(ids)) + ids[min(prompt_len, len(ids)):]
        return {"input_ids": ids, "labels": labels}

    ds = Dataset.from_list([encode(r) for r in rows])

    def collate(batch):
        pad = tokenizer.pad_token_id
        n = max(len(b["input_ids"]) for b in batch)
        return {
            "input_ids": torch.tensor(
                [b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor(
                [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
            "attention_mask": torch.tensor(
                [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"]))
                 for b in batch]),
        }

    args = TrainingArguments(
        **training_args_kwargs(t, output_dir, len(ds), max_steps))
    Trainer(model=model, args=args, train_dataset=ds,
            data_collator=collate).train(
                resume_from_checkpoint=resume_from_checkpoint)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Proxy-model QLoRA SFT (Glimmer is acceptance-gated).")
    p.add_argument("--config", default="configs/sft_qlora.json")
    p.add_argument("--base-model", default=DEFAULT_PROXY_MODEL)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--resume", default=None,
                   help="Trainer checkpoint dir to resume from (reclaim recovery).")
    p.add_argument("--output-dir", default=None,
                   help="Checkpoint/adapter dir override — on Colab point "
                        "this under the mounted Google Drive so a runtime "
                        "reclaim cannot delete checkpoints.")
    a = p.parse_args(argv)
    if a.dry_run:
        print(json.dumps(dry_run(a.config, a.base_model, a.max_steps), indent=2))
        return 0
    out = train(a.config, a.base_model, a.max_steps, a.resume, a.output_dir)
    print(f"adapter saved -> {out}")
    print(GLIMMER_NOTE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
