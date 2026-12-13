"""Run The Reviewer's Halo training and evals on Modal (B200).

Follows Halo's own Modal cookbook (human-docs/modal.md): the jobs run the
Halo 1.3.1 image from ECR Public, keep caches and checkpoints on a Modal
Volume, and drive training through whitehalo. The training configuration is
the InlineConfig twin of the-reviewer-glimmer-30b-lora.yaml in this folder
(a dataset cannot be set as a command-line override, so the config is
written out in full inside the job).

Prerequisites (one time):
    pip install -U modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=<write-token>   # optional

The huggingface-secret carries the Hub write token. Training only pushes
when a hub_model_id is passed; with no Hub id, training reads the SFT rows
from the copy baked into the training image (byte-identical to the staged
HF dataset file) and checkpoints persist on the halo-runs volume.
`publish` pushes a finished adapter from the volume to the Hub.

Usage:
    modal run modal_app.py::eval_base            # base Glimmer, frozen evals
    modal run modal_app.py::train                # local dataset, no push
    modal run modal_app.py::train --dataset-repo <ns>/the-reviewer-sft \
        --hub-model-id <ns>/the-reviewer-glimmer-30b-lora
    modal run modal_app.py::eval_tuned --seed 17 # then 18, 19 for repeats
    modal run modal_app.py::publish \
        --hub-model-id <ns>/the-reviewer-glimmer-30b-lora
"""
import os
from pathlib import Path

import modal

app = modal.App("halo-the-reviewer")

BASE_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_IN_CONTAINER": "1",
}

image = (
    modal.Image.from_registry(BASE_IMAGE)
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.1'"
    )
    .env(ENV)
)

eval_image = image.add_local_dir(
    str(Path(__file__).parent), remote_path="/opt/the_reviewer"
)

SFT_LOCAL_FILE = "/opt/the_reviewer_data/sft_train_paired.jsonl"


def _staged_sft_path() -> Path | None:
    """The staged dataset file, resolved on the launcher's machine only.
    Remotely this module is imported from a shallow path (e.g. /root), where
    the relative lookup does not exist — return None there; the file is
    already baked into the image by then."""
    try:
        candidate = (Path(__file__).resolve().parents[3] / "halo-reviewer"
                     / "hf_upload" / "train" / "sft_train_paired.jsonl")
    except IndexError:
        return None
    return candidate if candidate.exists() else None


_sft_source = _staged_sft_path()
train_image = (image.add_local_file(str(_sft_source), remote_path=SFT_LOCAL_FILE)
               if _sft_source else image)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# The huggingface-secret is attached unconditionally: Modal forbids object
# definitions that differ between the launcher and the container, so a
# conditional attach breaks hydration. The secret exists in the workspace
# (created once with `modal secret create`); whether anything is actually
# pushed to the Hub is decided inside train() by hub_model_id, not by the
# secret's presence.
FUNC_SECRETS = [modal.Secret.from_name("huggingface-secret")]
BASE_MODEL = "meta-models/Muse-Glimmer-30B"


def _prep_volume():
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


@app.function(image=train_image, gpu="B200", volumes={"/mnt/halo": volume},
              secrets=FUNC_SECRETS, timeout=6 * 3600)
def train(dataset_repo: str | None = None, hub_model_id: str | None = None) -> int:
    import os

    import whitehalo as wh

    _prep_volume()
    os.chdir("/workspace")
    # No Hub dataset yet (no token): train on the baked-in copy of the exact
    # staged dataset file. Halo's loader treats an absolute .jsonl path as a
    # local data file and applies the same test_size re-split.
    dataset = (f"{dataset_repo}@train",) if dataset_repo else (SFT_LOCAL_FILE,)
    # Push only when a Hub id was given AND the secret actually reached us.
    push = bool(hub_model_id and os.environ.get("HF_TOKEN"))
    entry = wh.ConfigEntry
    cfg = wh.InlineConfig(
        model_name_or_path=BASE_MODEL,
        model_revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
        output_dir=Path("/mnt/halo/checkpoints/the-reviewer-glimmer-30b-lora"),
        dataset=dataset,
        extra=(
            entry(key="use_liger_kernel", value=False),
            entry(key="conversation_field", value="messages"),
            entry(key="test_size", value=0.01),
            entry(key="use_peft", value=True),
            entry(key="lora_r", value=64),
            entry(key="lora_alpha", value=128),
            entry(key="lora_target_modules",
                  value=r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"),
            entry(key="seed", value=17),
            entry(key="per_device_train_batch_size", value=2),
            entry(key="per_device_eval_batch_size", value=2),
            entry(key="num_train_epochs", value=3.0),
            entry(key="gradient_accumulation_steps", value=8),
            entry(key="gradient_checkpointing_kwargs", value={"use_reentrant": False}),
            entry(key="learning_rate", value=1.0e-04),
            entry(key="lr_scheduler_type", value="cosine"),
            entry(key="warmup_steps", value=10),
            entry(key="max_length", value=2048),
            entry(key="packing", value=False),
            entry(key="eval_strategy", value="steps"),
            entry(key="eval_steps", value=500),
            entry(key="save_strategy", value="steps"),
            entry(key="save_steps", value=25),
            entry(key="save_total_limit", value=10),
            entry(key="save_only_model", value=True),
            entry(key="logging_steps", value=5),
            entry(key="logging_first_step", value=True),
            entry(key="report_to", value="none"),
            entry(key="dataloader_num_workers", value=4),
            entry(key="chat_template",
                  value="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
            entry(key="force_chat_template", value=True),
            entry(key="assistant_message_template", value="<|start|>assistant"),
            entry(key="push_to_hub", value=push),
            *([entry(key="hub_model_id", value=hub_model_id)] if push else []),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.function(image=eval_image, gpu="B200", volumes={"/mnt/halo": volume},
              secrets=FUNC_SECRETS, timeout=2 * 3600)
def evaluate(model: str, adapter: str | None, seed: int, tag: str) -> str:
    import subprocess
    import sys

    _prep_volume()
    out_dir = f"/mnt/halo/results/{tag}"
    cmd = [sys.executable, "/opt/the_reviewer/run_eval.py",
           "--model", model, "--seed", str(seed),
           "--eval-dir", "/opt/the_reviewer/eval_data", "--out-dir", out_dir]
    if adapter:
        cmd += ["--adapter", adapter]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout[-8000:])
    print(proc.stderr[-4000:], file=sys.stderr)
    volume.commit()
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return Path(out_dir, "summary.json").read_text()


@app.function(image=image, volumes={"/mnt/halo": volume},
              secrets=FUNC_SECRETS, timeout=3600)
def push_adapter(checkpoint_dir: str, hub_model_id: str) -> str:
    """Publish step, separate from training: uploads a checkpoint directory
    from the halo-runs volume to the Hub, using the huggingface-secret."""
    import os

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit(
            "HF_TOKEN not present; create the huggingface-secret first")
    api = HfApi(token=token)
    api.create_repo(hub_model_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=checkpoint_dir, repo_id=hub_model_id,
                      repo_type="model")
    return f"https://huggingface.co/{hub_model_id}"


@app.local_entrypoint()
def eval_base():
    print(evaluate.remote(BASE_MODEL, None, 17, "base_s17"))


@app.local_entrypoint()
def eval_tuned(hub_model_id: str, seed: int = 17):
    print(evaluate.remote(BASE_MODEL, hub_model_id, seed, f"tuned_s{seed}"))


@app.local_entrypoint()
def publish(hub_model_id: str,
            checkpoint_dir: str = "/mnt/halo/checkpoints/the-reviewer-glimmer-30b-lora"):
    print(push_adapter.remote(checkpoint_dir, hub_model_id))
