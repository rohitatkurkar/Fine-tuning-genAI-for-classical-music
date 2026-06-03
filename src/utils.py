"""
utils.py
--------
Shared utility functions: seeding, logging, audio I/O, AverageMeter.
"""

import logging
import math
import os
import random
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Deterministic mode (slower but reproducible)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Running statistics
# ---------------------------------------------------------------------------

class AverageMeter:
    """
    Keeps a running mean (and most-recent value) of a scalar metric.
    Useful for tracking training loss across batches.
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __repr__(self) -> str:
        return f"AverageMeter({self.name}: val={self.val:.4f}, avg={self.avg:.4f})"


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------

def save_audio_sample(
    audio: np.ndarray,
    path: Union[str, Path],
    sr: int = 32000,
    normalise: bool = True,
) -> None:
    """
    Save a float32 numpy audio array as a 16-bit WAV file.

    Args:
        audio     : (n_samples,) float32 array
        path      : Output file path
        sr        : Sample rate in Hz
        normalise : If True, peak-normalise before saving
    """
    try:
        import soundfile as sf
    except ImportError:
        raise ImportError("Install soundfile: pip install soundfile")

    if normalise and np.abs(audio).max() > 0:
        audio = audio / np.abs(audio).max()

    audio_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio_int16, sr, subtype="PCM_16")


def load_audio(path: Union[str, Path], sr: int = 32000) -> np.ndarray:
    """Load audio as float32 mono array, resampled to `sr`."""
    try:
        import librosa
    except ImportError:
        raise ImportError("Install librosa: pip install librosa")
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def chunk_audio(y: np.ndarray, sr: int, segment_sec: float, hop_sec: Optional[float] = None) -> list:
    """
    Split a long audio array into fixed-length chunks.

    Args:
        y            : Mono audio array
        sr           : Sample rate
        segment_sec  : Desired chunk length in seconds
        hop_sec      : Hop size; if None, non-overlapping chunks

    Returns:
        List of numpy arrays, each of length `sr * segment_sec`
    """
    seg_len = int(sr * segment_sec)
    hop_len = int(sr * hop_sec) if hop_sec else seg_len
    chunks = []
    start = 0
    while start + seg_len <= len(y):
        chunks.append(y[start : start + seg_len])
        start += hop_len
    return chunks


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def count_params(model: torch.nn.Module) -> str:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"total={total:,} | trainable={train:,} ({100.*train/max(total,1):.2f}%)"


def human_size(num_bytes: int, suffix: str = "B") -> str:
    for unit in ["", "Ki", "Mi", "Gi", "Ti"]:
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:3.1f} {unit}{suffix}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} Pi{suffix}"


def grad_norm(model: torch.nn.Module) -> float:
    """Compute total gradient L2 norm across all trainable parameters."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return math.sqrt(total_norm)
