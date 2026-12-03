"""Stage 2: a DPO LoRA with tinker-cookbook's ``train_dpo`` loop.

Defaults, and why:

- rank 32:           Tinker's default, and the rank its learning-rate table is calibrated for.
- learning rate 1e-4: about a fifth of the cookbook's LoRA SFT starting point for this model
                     (5.4e-4). The cookbook's own DPO example at 1e-5 reaches a margin of 0.006
                     after 50 steps, too little movement for a run this short.
- beta 0.5:          the DPO guide calls higher beta more conservative; the loss stops pushing a
                     pair once its log-ratio gap reaches a few nats.
- 1 epoch, 8 pairs per step, linear decay, one checkpoint at the end. (The first plan was 3
  epochs with a checkpoint per epoch; see below for why it changed.)

The logged ``margin`` is beta times the mean change, against the reference model, in the gap in
nats between the chosen and rejected sides of the batch's pairs.

What the first run showed (2026-11-27): a step takes 30 to 45 seconds on the free tier, and at
these defaults the loss fell from 0.693 to 0.0009 and the margin rose to 10.9 within 5 steps.
The runs that were evaluated therefore train for 25 steps: one pass over 200 pairs
(``--pairs-limit 200 --epochs 1``). They saved a checkpoint every 5 steps, which filled the free
checkpoint storage and stopped the fourth run; ``dpo_config`` now refuses more than one mid-run
save. Delete training-state checkpoints (``weights/*``) once a run will not be resumed.
"""

from __future__ import annotations

import math
from pathlib import Path

from budget import Usage
from pairs import pair_tokens
from render import MODEL

MAX_LORA_RANK = 64
# One save stores about 6 GB (4.4 GB of training state and a 1.5 GB sampler adapter), and the
# free tier holds 100 GB. Four runs that saved every 5 steps filled it on 2026-11-27.
MAX_MID_RUN_SAVES = 1
RENDERER_NAME = "tml_v0"
MAX_LENGTH = 8192


def steps_per_epoch(pairs: list[dict], batch_size: int) -> int:
    return math.ceil(len(pairs) / batch_size)


def training_usage(pairs: list[dict], epochs: int) -> Usage:
    """Each epoch scores every sequence with the reference model, then trains on it twice over."""
    tokens = sum(pair_tokens(pair) for pair in pairs) * epochs
    return Usage(prefill=tokens, trained=2 * tokens)


def dpo_config(
    pairs_path: Path,
    pairs: list[dict],
    log_path: Path,
    base_model: str,
    *,
    lora_rank: int,
    learning_rate: float,
    dpo_beta: float,
    epochs: int,
    batch_size: int,
    save_every: int = 0,
    mid_run_saves: int = MAX_MID_RUN_SAVES,
):
    from tinker_cookbook.preference import train_dpo
    from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

    from dpo_data import PairDatasetBuilder

    if lora_rank > MAX_LORA_RANK:
        raise SystemExit(f"LoRA rank {lora_rank} is above the cap of {MAX_LORA_RANK}")
    steps = steps_per_epoch(pairs, batch_size) * epochs
    save_every = save_every or steps_per_epoch(pairs, batch_size)
    if (steps - 1) // save_every > mid_run_saves:
        raise SystemExit(
            f"saving every {save_every} of {steps} steps stores more than {mid_run_saves} "
            "mid-run checkpoint(s) of about 6 GB each; save less often or raise --mid-run-saves"
        )
    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=MODEL,
        renderer_name=RENDERER_NAME,
        max_length=MAX_LENGTH,
        batch_size=batch_size,
    )
    return train_dpo.Config(
        log_path=str(log_path),
        model_name=base_model,
        recipe_name="plan_then_stop_dpo",
        dataset_builder=PairDatasetBuilder(common_config=common, pairs_path=str(pairs_path)),
        renderer_name=RENDERER_NAME,
        learning_rate=learning_rate,
        lr_schedule="linear",
        num_epochs=epochs,
        dpo_beta=dpo_beta,
        lora_rank=lora_rank,
        save_every=save_every,
        eval_every=0,
        infrequent_eval_every=0,
    )


def run(config) -> None:
    from tinker_cookbook.preference import train_dpo

    train_dpo.main(config)


def delete_training_state(log_path: Path) -> int:
    """Delete a finished run's training-state checkpoints (4.4 GB each). They are only needed
    to resume a run; sampling uses the sampler checkpoints, which are left alone."""
    import tinker
    from tinker_cookbook import checkpoint_utils

    rest = tinker.ServiceClient().create_rest_client()
    deleted = 0
    for record in checkpoint_utils.load_checkpoints_file(str(log_path)):
        if not record.state_path:
            continue
        try:
            rest.delete_checkpoint_from_tinker_path(record.state_path).result()
            deleted += 1
        except Exception as error:  # already deleted, or expired
            print(f"  could not delete {record.state_path}: {error!r}")
    return deleted


def checkpoints(log_path: Path) -> list[dict]:
    """Sampler checkpoints the run saved, oldest first."""
    from tinker_cookbook import checkpoint_utils

    records = checkpoint_utils.load_checkpoints_file(str(log_path))
    return [
        {"name": record.name, "sampler_path": record.sampler_path}
        for record in records
        if record.sampler_path
    ]
