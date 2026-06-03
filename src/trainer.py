"""
trainer.py
----------
Training loop for adapter-based fine-tuning of MusicGen on raga audio.

Key features:
  - Mixed-precision (bfloat16 on A100, float16 on T4)
  - Cosine LR schedule with linear warmup
  - Gradient clipping
  - Periodic audio sample generation for qualitative monitoring
  - Checkpoint: full state + adapter-only (compact) saves
  - Optional Weights & Biases logging
"""

import argparse
import os
import time
import math
import json
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

try:
    from audiocraft.models import MusicGen
except ImportError:
    raise ImportError(
        "audiocraft not found. Install with:\n"
        "  pip install 'git+https://github.com/facebookresearch/audiocraft'"
    )

import yaml
from data.dataset import RagaDataset, collate_fn
from src.adapter import inject_adapters, freeze_base_model, count_trainable_params, save_adapter_state
from src.utils import set_seed, get_logger, AverageMeter, save_audio_sample

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def build_lr_schedule(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup → cosine decay."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(warmup_steps, 1)
        progress = float(step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Cross-entropy over the next-token prediction task.

    Args:
        logits  : (batch, codebooks, seq_len, vocab_size)
        targets : (batch, codebooks, seq_len)
    """
    B, K, T, V = logits.shape
    logits_flat = logits.reshape(B * K * T, V)
    targets_flat = targets.reshape(B * K * T)
    loss = nn.functional.cross_entropy(logits_flat, targets_flat, ignore_index=-1)
    return loss


# ---------------------------------------------------------------------------
# Main Trainer class
# ---------------------------------------------------------------------------

class RagaTrainer:
    """
    Encapsulates all training logic.

    Args:
        cfg (dict): Parsed YAML config dictionary.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(cfg.get("seed", 42))

        # ── Output dirs ─────────────────────────────────────────────────────
        self.output_dir = Path(cfg["output_dir"])
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.sample_dir = self.output_dir / "training_samples"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)

        # ── Weights & Biases ─────────────────────────────────────────────────
        self.use_wandb = cfg.get("use_wandb", False) and _WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=cfg.get("wandb_project", "musicgen-raga"),
                name=cfg.get("run_name", "adapter-small"),
                config=cfg,
            )

        # ── Model ────────────────────────────────────────────────────────────
        logger.info("Loading MusicGen-small …")
        self.musicgen = MusicGen.get_pretrained(cfg.get("model_name", "facebook/musicgen-small"))
        self.musicgen = self.musicgen.to(self.device)

        # Inject adapters into the language model backbone
        lm = self.musicgen.lm
        inject_adapters(
            lm,
            target_module_name=cfg.get("adapter_target", "ff"),
            bottleneck=cfg.get("adapter_bottleneck", 32),
            dropout=cfg.get("adapter_dropout", 0.1),
            verbose=True,
        )
        freeze_base_model(lm)

        stats = count_trainable_params(lm)
        logger.info(
            f"Trainable: {stats['trainable']:,} / {stats['total']:,} params "
            f"({stats['trainable_pct']:.2f}%)"
        )

        # ── Optimiser & schedule ─────────────────────────────────────────────
        trainable_params = [p for p in lm.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.get("lr", 1e-4),
            weight_decay=cfg.get("weight_decay", 1e-2),
            betas=(0.9, 0.95),
        )

        # ── Data ─────────────────────────────────────────────────────────────
        data_cfg = cfg.get("data", {})
        train_ds = RagaDataset(
            manifest_csv=data_cfg.get("train_manifest", "data/manifests/train.csv"),
            sample_rate=data_cfg.get("sample_rate", 32000),
            segment_seconds=data_cfg.get("segment_seconds", 10),
            cfg_dropout=data_cfg.get("cfg_dropout", 0.1),
        )
        val_ds = RagaDataset(
            manifest_csv=data_cfg.get("val_manifest", "data/manifests/val.csv"),
            sample_rate=data_cfg.get("sample_rate", 32000),
            segment_seconds=data_cfg.get("segment_seconds", 10),
            cfg_dropout=0.0,
        )
        self.train_loader = DataLoader(
            train_ds,
            batch_size=cfg.get("batch_size", 4),
            shuffle=True,
            num_workers=cfg.get("num_workers", 4),
            collate_fn=collate_fn,
            pin_memory=True,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=cfg.get("val_batch_size", 2),
            shuffle=False,
            num_workers=2,
            collate_fn=collate_fn,
            pin_memory=True,
        )

        # ── Schedule ─────────────────────────────────────────────────────────
        total_steps = cfg.get("num_epochs", 20) * len(self.train_loader)
        warmup_steps = cfg.get("warmup_steps", 200)
        self.scheduler = build_lr_schedule(self.optimizer, warmup_steps, total_steps)
        self.scaler = GradScaler(enabled=cfg.get("use_amp", True))

        # ── Misc ─────────────────────────────────────────────────────────────
        self.num_epochs = cfg.get("num_epochs", 20)
        self.grad_clip = cfg.get("grad_clip", 1.0)
        self.sample_every = cfg.get("sample_every_epochs", 5)
        self.sample_prompts = cfg.get("sample_prompts", [
            "Raga Yaman, sitar, vilambit laya, evening",
            "Raga Bhairav, dawn, sitar, peaceful alap",
        ])
        self.best_val_loss = float("inf")
        self.global_step = 0

    # -----------------------------------------------------------------------

    def train_one_epoch(self, epoch: int) -> float:
        self.musicgen.lm.train()
        meter = AverageMeter("train_loss")
        t0 = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            audio_tokens = batch["tokens"].to(self.device)      # (B, K, T)
            text_conditions = batch["text"]                      # list[str]
            padding_mask = batch.get("padding_mask")
            if padding_mask is not None:
                padding_mask = padding_mask.to(self.device)

            self.optimizer.zero_grad()

            with autocast(dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32):
                # Encode text conditions
                with torch.no_grad():
                    cond_embeddings, cond_mask = self.musicgen.lm.condition_provider(text_conditions)

                # Forward: teacher-forcing next-token prediction
                logits = self.musicgen.lm.forward(
                    sequence=audio_tokens[:, :, :-1],
                    conditions=cond_embeddings,
                    condition_mask=cond_mask,
                )                                                # (B, K, T-1, V)

                targets = audio_tokens[:, :, 1:]                # (B, K, T-1)
                loss = compute_cross_entropy_loss(logits, targets)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.musicgen.lm.parameters() if p.requires_grad],
                self.grad_clip,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.global_step += 1

            meter.update(loss.item())

            if batch_idx % 50 == 0:
                lr = self.scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                logger.info(
                    f"Epoch {epoch:02d} | step {batch_idx}/{len(self.train_loader)} | "
                    f"loss={meter.avg:.4f} | lr={lr:.2e} | {elapsed:.0f}s"
                )
                if self.use_wandb:
                    wandb.log({
                        "train/loss": meter.val,
                        "train/lr": lr,
                        "train/step": self.global_step,
                    })

        return meter.avg

    # -----------------------------------------------------------------------

    @torch.no_grad()
    def validate(self, epoch: int) -> float:
        self.musicgen.lm.eval()
        meter = AverageMeter("val_loss")

        for batch in self.val_loader:
            audio_tokens = batch["tokens"].to(self.device)
            text_conditions = batch["text"]

            with autocast(dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32):
                cond_embeddings, cond_mask = self.musicgen.lm.condition_provider(text_conditions)
                logits = self.musicgen.lm.forward(
                    sequence=audio_tokens[:, :, :-1],
                    conditions=cond_embeddings,
                    condition_mask=cond_mask,
                )
                targets = audio_tokens[:, :, 1:]
                loss = compute_cross_entropy_loss(logits, targets)

            meter.update(loss.item())

        val_loss = meter.avg
        logger.info(f"  [val] Epoch {epoch:02d} val_loss={val_loss:.4f}")
        if self.use_wandb:
            wandb.log({"val/loss": val_loss, "epoch": epoch})
        return val_loss

    # -----------------------------------------------------------------------

    def generate_samples(self, epoch: int) -> None:
        """Generate and save short audio samples for qualitative inspection."""
        self.musicgen.lm.eval()
        self.musicgen.set_generation_params(duration=8, cfg_coef=3.5, temperature=1.0)
        out_dir = self.sample_dir / f"epoch_{epoch:03d}"
        out_dir.mkdir(exist_ok=True)

        for i, prompt in enumerate(self.sample_prompts):
            wav = self.musicgen.generate([prompt])             # (1, 1, samples)
            save_audio_sample(
                wav[0, 0].cpu().numpy(),
                out_dir / f"sample_{i:02d}.wav",
                sr=self.musicgen.sample_rate,
            )
            logger.info(f"  Saved sample {i}: '{prompt}'")

    # -----------------------------------------------------------------------

    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool) -> None:
        ckpt = {
            "epoch": epoch,
            "global_step": self.global_step,
            "val_loss": val_loss,
            "adapter_state": {
                k: v for k, v in self.musicgen.lm.state_dict().items() if "adapter" in k
            },
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": self.cfg,
        }
        path = self.ckpt_dir / f"epoch_{epoch:03d}.pt"
        torch.save(ckpt, path)
        logger.info(f"  Checkpoint saved → {path}")

        if is_best:
            best_path = self.ckpt_dir / "best.pt"
            torch.save(ckpt, best_path)
            # Also save compact adapter-only file
            save_adapter_state(self.musicgen.lm, str(self.ckpt_dir / "best_adapter_only.pt"))
            logger.info(f"  *** New best val_loss={val_loss:.4f} → saved best.pt")

    # -----------------------------------------------------------------------

    def fit(self, resume_path: Optional[str] = None) -> None:
        start_epoch = 1

        if resume_path and Path(resume_path).exists():
            ckpt = torch.load(resume_path, map_location=self.device)
            self.musicgen.lm.load_state_dict(ckpt["adapter_state"], strict=False)
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.scheduler.load_state_dict(ckpt["scheduler"])
            self.scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"] + 1
            self.best_val_loss = ckpt.get("val_loss", float("inf"))
            self.global_step = ckpt.get("global_step", 0)
            logger.info(f"Resumed from {resume_path} (epoch {ckpt['epoch']})")

        logger.info(f"Starting training for {self.num_epochs} epochs on {self.device}")

        for epoch in range(start_epoch, self.num_epochs + 1):
            logger.info(f"\n{'─'*60}\nEpoch {epoch}/{self.num_epochs}\n{'─'*60}")

            train_loss = self.train_one_epoch(epoch)
            val_loss = self.validate(epoch)

            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            self.save_checkpoint(epoch, val_loss, is_best)

            if epoch % self.sample_every == 0:
                self.generate_samples(epoch)

        logger.info("Training complete. Best val loss: {:.4f}".format(self.best_val_loss))
        if self.use_wandb:
            wandb.finish()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fine-tune MusicGen with adapters for raga generation")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    trainer = RagaTrainer(cfg)
    trainer.fit(resume_path=args.resume)


if __name__ == "__main__":
    main()
