from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import math
import sys

import torch

from msa_lab.config import ExperimentConfig
from msa_lab.data.synthetic import make_increment_batch
from msa_lab.model.tiny_lm import TinyCausalLM
from msa_lab.training.checkpoint import load_checkpoint, save_checkpoint
from msa_lab.training.eval import evaluate_increment_task
from msa_lab.training.metrics import JsonlMetricWriter, StepMetric, StepTimer
from msa_lab.training.state import TrainerState
from msa_lab.utils.rng import seed_everything
from msa_lab.utils.run_manifest import write_run_manifest


@dataclass
class TrainResult:
    final_step: int
    final_loss: float
    tokens_seen: int
    checkpoint_path: Path


def _autocast_context(device: torch.device, dtype_name: str):
    if dtype_name == "float32":
        return nullcontext()
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_name]
    if device.type == "cpu" and dtype is torch.float16:
        raise RuntimeError("CPU float16 training is not supported by the seed")
    return torch.autocast(device_type=device.type, dtype=dtype)


def train(config: ExperimentConfig) -> TrainResult:
    config.validate()
    train_cfg = config.train
    seed_everything(train_cfg.seed)

    device = torch.device(train_cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")

    run_dir = Path(train_cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config.save(run_dir / "config.json")
    write_run_manifest(run_dir / "run_manifest.json", command=sys.argv, cwd=Path.cwd())
    metrics = JsonlMetricWriter(run_dir / "metrics.jsonl")

    model = TinyCausalLM(config.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and train_cfg.dtype == "float16")
    )

    state = TrainerState()
    resumed_from = None
    data_generator = torch.Generator(device="cpu")
    data_generator.manual_seed(train_cfg.seed + 1)
    eval_generator = torch.Generator(device="cpu")
    eval_generator.manual_seed(train_cfg.seed + 10_001)

    if train_cfg.resume_from:
        payload = load_checkpoint(
            train_cfg.resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            current_config=config,
            map_location=device,
        )
        state = TrainerState.from_dict(payload["trainer_state"])
        data_generator.set_state(
            payload["data_generator_state"].detach().to(
                device="cpu", dtype=torch.uint8
            )
        )
        resumed_from = str(train_cfg.resume_from)

    target_step = state.global_step + train_cfg.steps
    last_loss = math.nan
    model.train()

    while state.global_step < target_step:
        input_ids, labels = make_increment_batch(
            batch_size=train_cfg.batch_size,
            seq_len=train_cfg.seq_len,
            vocab_size=config.model.vocab_size,
            generator=data_generator,
            device=device,
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        with StepTimer() as timer:
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, train_cfg.dtype):
                output = model(input_ids, labels)
                if output.loss is None:
                    raise RuntimeError("training forward returned no loss")
                loss = output.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {state.global_step}")

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                optimizer.step()
            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        state.global_step += 1
        tokens_this_step = train_cfg.batch_size * train_cfg.seq_len
        state.tokens_seen += tokens_this_step
        last_loss = float(loss.detach().cpu())
        extras: dict[str, float] = {}
        if train_cfg.eval_every and state.global_step % train_cfg.eval_every == 0:
            extras.update(
                evaluate_increment_task(
                    model,
                    config,
                    batches=train_cfg.eval_batches,
                    generator=eval_generator,
                    device=device,
                )
            )

        if state.global_step % train_cfg.log_every == 0:
            metrics.write(
                StepMetric(
                    global_step=state.global_step,
                    loss=last_loss,
                    learning_rate=float(optimizer.param_groups[0]["lr"]),
                    step_time_ms=timer.elapsed_ms,
                    tokens_seen=state.tokens_seen,
                    tokens_per_sec=tokens_this_step / max(timer.elapsed_ms / 1000.0, 1e-12),
                    run_phase=state.phase,
                    resumed_from=resumed_from,
                    extras=extras,
                )
            )

        if state.global_step % train_cfg.checkpoint_every == 0:
            save_checkpoint(
                run_dir / f"checkpoint_step_{state.global_step}.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                config=config,
                trainer_state=state,
                data_generator_state=data_generator.get_state(),
            )

    final_ckpt = run_dir / "checkpoint_final.pt"
    save_checkpoint(
        final_ckpt,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        config=config,
        trainer_state=state,
        data_generator_state=data_generator.get_state(),
    )
    return TrainResult(
        final_step=state.global_step,
        final_loss=last_loss,
        tokens_seen=state.tokens_seen,
        checkpoint_path=final_ckpt,
    )
