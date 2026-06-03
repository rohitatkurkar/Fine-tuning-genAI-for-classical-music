"""
generate.py
-----------
Inference script for MusicGen with fine-tuned adapter weights.

Modes:
  --mode single        : Generate one clip from a text prompt.
  --mode compare       : Generate side-by-side clips (pretrained vs fine-tuned).
  --mode sweep_cfg     : Sweep guidance scale across a range and save all outputs.
  --mode raga_sweep    : Generate one clip per raga in the eval prompts file.
  --mode batch         : Generate all clips in a prompts text file.
"""

import argparse
import os
import time
from pathlib import Path
from typing import List, Optional

import torch
import numpy as np

try:
    from audiocraft.models import MusicGen
except ImportError:
    raise ImportError("Install audiocraft: pip install 'git+https://github.com/facebookresearch/audiocraft'")

from src.adapter import inject_adapters, freeze_base_model, load_adapter_state
from src.utils import get_logger, save_audio_sample, set_seed

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_pretrained(model_name: str = "facebook/musicgen-small") -> MusicGen:
    logger.info(f"Loading pretrained model: {model_name}")
    model = MusicGen.get_pretrained(model_name)
    model.eval()
    return model


def load_finetuned(
    checkpoint_path: str,
    model_name: str = "facebook/musicgen-small",
    bottleneck: int = 32,
    dropout: float = 0.0,
) -> MusicGen:
    """Load pretrained backbone, inject adapters, then load fine-tuned adapter weights."""
    model = MusicGen.get_pretrained(model_name)
    inject_adapters(
        model.lm,
        bottleneck=bottleneck,
        dropout=dropout,
        verbose=False,
    )
    freeze_base_model(model.lm)
    load_adapter_state(model.lm, checkpoint_path)
    model.eval()
    logger.info(f"Fine-tuned model ready (adapters from {checkpoint_path})")
    return model


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

def generate_clip(
    model: MusicGen,
    prompt: str,
    duration: float = 8.0,
    cfg_coef: float = 3.5,
    temperature: float = 1.0,
    top_k: int = 250,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a single audio clip and return as numpy array (float32, mono).

    Returns: numpy array of shape (n_samples,)
    """
    if seed is not None:
        set_seed(seed)
    model.set_generation_params(
        duration=duration,
        cfg_coef=cfg_coef,
        temperature=temperature,
        top_k=top_k,
    )
    with torch.no_grad():
        wav = model.generate([prompt])   # (1, 1, n_samples)
    return wav[0, 0].cpu().numpy()


# ---------------------------------------------------------------------------
# Mode implementations
# ---------------------------------------------------------------------------

def mode_single(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_finetuned(args.checkpoint, args.model_name, args.bottleneck)
    model.to(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wav = generate_clip(
        model, args.prompt,
        duration=args.duration,
        cfg_coef=args.cfg_coef,
        temperature=args.temperature,
        seed=args.seed,
    )
    out_path = out_dir / "output.wav"
    save_audio_sample(wav, out_path, sr=model.sample_rate)
    logger.info(f"Saved → {out_path}")


def mode_compare(args):
    """Side-by-side: pretrained vs fine-tuned on the same prompts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pretrained = load_pretrained(args.model_name).to(device)
    finetuned = load_finetuned(args.checkpoint, args.model_name, args.bottleneck).to(device)

    prompts = _load_prompts(args)
    out_dir = Path(args.output_dir)
    (out_dir / "pretrained").mkdir(parents=True, exist_ok=True)
    (out_dir / "finetuned").mkdir(parents=True, exist_ok=True)

    for i, prompt in enumerate(prompts):
        stem = f"{i:02d}_{_slug(prompt)}"
        logger.info(f"\n[{i+1}/{len(prompts)}] '{prompt}'")

        pre_wav = generate_clip(pretrained, prompt, duration=args.duration,
                                cfg_coef=args.cfg_coef, temperature=args.temperature, seed=args.seed)
        ft_wav = generate_clip(finetuned, prompt, duration=args.duration,
                               cfg_coef=args.cfg_coef, temperature=args.temperature, seed=args.seed)

        save_audio_sample(pre_wav, out_dir / "pretrained" / f"{stem}.wav", sr=pretrained.sample_rate)
        save_audio_sample(ft_wav, out_dir / "finetuned" / f"{stem}.wav", sr=finetuned.sample_rate)

    logger.info(f"\nComparison audio saved in {out_dir}/")


def mode_sweep_cfg(args):
    """Generate audio at multiple CFG scales for the same prompt."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_finetuned(args.checkpoint, args.model_name, args.bottleneck).to(device)

    cfg_values = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0]
    out_dir = Path(args.output_dir) / "cfg_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt = args.prompt or "Raga Yaman, sitar, vilambit laya, evening"
    logger.info(f"CFG sweep for prompt: '{prompt}'")

    for gamma in cfg_values:
        wav = generate_clip(model, prompt, duration=args.duration,
                            cfg_coef=gamma, temperature=args.temperature, seed=args.seed)
        fname = f"cfg_{gamma:.1f}.wav"
        save_audio_sample(wav, out_dir / fname, sr=model.sample_rate)
        logger.info(f"  cfg={gamma:.1f} → {fname}")

    logger.info(f"CFG sweep saved to {out_dir}")


def mode_raga_sweep(args):
    """Generate one clip per raga from the eval_prompts file, one prompt per raga."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_finetuned(args.checkpoint, args.model_name, args.bottleneck).to(device)

    prompts = _load_prompts(args)
    out_dir = Path(args.output_dir) / "raga_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, prompt in enumerate(prompts):
        stem = f"{i:02d}_{_slug(prompt)}"
        wav = generate_clip(model, prompt, duration=args.duration,
                            cfg_coef=args.cfg_coef, temperature=args.temperature, seed=args.seed)
        save_audio_sample(wav, out_dir / f"{stem}.wav", sr=model.sample_rate)
        logger.info(f"  Saved: {stem}.wav")

    logger.info(f"Raga sweep saved to {out_dir}")


def mode_batch(args):
    """Generate all clips from a prompts file."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_finetuned(args.checkpoint, args.model_name, args.bottleneck).to(device)

    prompts = _load_prompts(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, prompt in enumerate(prompts):
        wav = generate_clip(model, prompt, duration=args.duration,
                            cfg_coef=args.cfg_coef, temperature=args.temperature, seed=args.seed)
        fname = f"{i:03d}_{_slug(prompt)}.wav"
        save_audio_sample(wav, out_dir / fname, sr=model.sample_rate)
        logger.info(f"[{i+1}/{len(prompts)}] Saved {fname}")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _load_prompts(args) -> List[str]:
    if args.prompts_file:
        with open(args.prompts_file) as f:
            prompts = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        return prompts
    if args.prompt:
        return [args.prompt]
    raise ValueError("Provide either --prompt or --prompts_file")


def _slug(text: str, max_len: int = 40) -> str:
    slug = text.lower().replace(",", "").replace(" ", "_")[:max_len]
    return "".join(c for c in slug if c.isalnum() or c == "_")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate audio with MusicGen (pretrained or fine-tuned adapters)"
    )
    parser.add_argument("--mode", type=str, default="single",
                        choices=["single", "compare", "sweep_cfg", "raga_sweep", "batch"],
                        help="Generation mode")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to adapter checkpoint (.pt)")
    parser.add_argument("--model_name", type=str, default="facebook/musicgen-small",
                        help="Base MusicGen model name")
    parser.add_argument("--bottleneck", type=int, default=32,
                        help="Adapter bottleneck rank (must match training config)")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt for generation")
    parser.add_argument("--prompts_file", type=str, default=None, help="Path to .txt file with prompts")
    parser.add_argument("--output_dir", type=str, default="outputs/generated",
                        help="Directory to save generated audio files")
    parser.add_argument("--duration", type=float, default=8.0, help="Clip duration in seconds")
    parser.add_argument("--cfg_coef", type=float, default=3.5, help="CFG guidance scale")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    modes = {
        "single": mode_single,
        "compare": mode_compare,
        "sweep_cfg": mode_sweep_cfg,
        "raga_sweep": mode_raga_sweep,
        "batch": mode_batch,
    }
    modes[args.mode](args)


if __name__ == "__main__":
    main()
