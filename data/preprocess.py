"""
preprocess.py
-------------
Pre-processing pipeline for Indian classical audio:
  1. Resample all .wav / .mp3 / .flac files to 32 kHz mono
  2. Peak-normalise each file
  3. Segment into fixed-length chunks (default 10 s)
  4. Encode chunks through MusicGen's EnCodec tokeniser → save as .pt tensors
  5. Build a manifest CSV: token_path | text_prompt | raga | tradition

Prompt construction
-------------------
Prompts are assembled from metadata columns in the Saraga manifest (JSON):
  raga_name + instrument list + tempo category + tradition + mood hints

Example: "Raga Yaman, sitar, sarod, tabla, vilambit laya, Hindustani, evening, meditative"
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

try:
    import librosa
    import soundfile as sf
except ImportError:
    raise ImportError("Install: pip install librosa soundfile")

try:
    from audiocraft.models import MusicGen
    from audiocraft.data.audio import audio_write
except ImportError:
    raise ImportError("Install audiocraft: pip install 'git+https://github.com/facebookresearch/audiocraft'")


# ---------------------------------------------------------------------------
# Raga metadata helpers
# ---------------------------------------------------------------------------

# Contextual hints for prompt enrichment
RAGA_CONTEXT: Dict[str, Dict] = {
    "Yaman":           {"time": "evening", "mood": "romantic, peaceful", "tradition": "Hindustani"},
    "Bhairav":         {"time": "dawn", "mood": "devotional, serene", "tradition": "Hindustani"},
    "Bhairavi":        {"time": "morning", "mood": "melancholic, devotional", "tradition": "Hindustani"},
    "Darbari Kanada":  {"time": "late night", "mood": "serious, majestic", "tradition": "Hindustani"},
    "Todi":            {"time": "morning", "mood": "serious, introspective", "tradition": "Hindustani"},
    "Shankarabharanam":{"time": "afternoon", "mood": "joyful, grand", "tradition": "Carnatic"},
    "Kalyani":         {"time": "evening", "mood": "devotional, bright", "tradition": "Carnatic"},
    "Hamsadhwani":     {"time": "evening", "mood": "cheerful, auspicious", "tradition": "Carnatic"},
    "Charukesi":       {"time": "any", "mood": "melancholic, romantic", "tradition": "Carnatic"},
}

TEMPO_TAGS = {
    "slow":   "vilambit laya",
    "medium": "madhya laya",
    "fast":   "drut laya",
}


def build_prompt(
    raga: str,
    instruments: List[str],
    tempo_cat: str = "slow",
    extra: Optional[str] = None,
) -> str:
    """Assemble a descriptive text prompt for a raga performance."""
    ctx = RAGA_CONTEXT.get(raga, {})
    tradition = ctx.get("tradition", "Indian classical")
    time_hint = ctx.get("time", "")
    mood_hint = ctx.get("mood", "")
    tempo = TEMPO_TAGS.get(tempo_cat, "vilambit laya")

    parts = [f"Raga {raga}"]
    if instruments:
        parts.append(", ".join(instruments[:3]))  # limit to 3 instruments
    parts.append(tempo)
    parts.append(tradition)
    if time_hint:
        parts.append(time_hint)
    if mood_hint:
        parts.append(mood_hint.split(",")[0].strip())
    if extra:
        parts.append(extra)
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Audio processing
# ---------------------------------------------------------------------------

def resample_and_normalise(
    src_path: str,
    dst_path: str,
    target_sr: int = 32000,
) -> bool:
    """
    Load audio, resample to target_sr, peak-normalise, save as 16-bit WAV.
    Returns True on success.
    """
    try:
        y, sr = librosa.load(src_path, sr=target_sr, mono=True)
        peak = np.abs(y).max()
        if peak < 1e-6:
            return False  # silent file, skip
        y = y / peak
        Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst_path, y, target_sr, subtype="PCM_16")
        return True
    except Exception as e:
        print(f"  [WARN] Could not process {src_path}: {e}")
        return False


def chunk_audio_file(
    wav_path: str,
    out_dir: str,
    segment_sec: float = 10.0,
    hop_sec: Optional[float] = None,
    sr: int = 32000,
) -> List[str]:
    """
    Chunk a wav file into segments. Returns list of saved chunk paths.
    """
    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    seg_len = int(sr * segment_sec)
    hop_len = int(sr * hop_sec) if hop_sec else seg_len

    chunks = []
    start = 0
    chunk_idx = 0
    stem = Path(wav_path).stem

    while start + seg_len <= len(y):
        chunk = y[start : start + seg_len]
        out_path = str(Path(out_dir) / f"{stem}_{chunk_idx:04d}.wav")
        sf.write(out_path, chunk, sr, subtype="PCM_16")
        chunks.append(out_path)
        start += hop_len
        chunk_idx += 1

    return chunks


# ---------------------------------------------------------------------------
# EnCodec tokenisation
# ---------------------------------------------------------------------------

def encode_audio_to_tokens(
    wav_paths: List[str],
    model: MusicGen,
    device: torch.device,
    out_dir: str,
) -> List[str]:
    """
    Tokenise a list of wav files using MusicGen's EnCodec and save as .pt tensors.

    Returns list of saved token file paths.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    token_paths = []

    model.compression_model.eval()

    for wav_path in wav_paths:
        try:
            y, sr = librosa.load(wav_path, sr=model.sample_rate, mono=True)
            wav_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, T)
            wav_tensor = wav_tensor.to(device)

            with torch.no_grad():
                tokens, _ = model.compression_model.encode(wav_tensor)  # (1, K, T_tokens)

            token_path = str(Path(out_dir) / (Path(wav_path).stem + ".pt"))
            torch.save(tokens[0].cpu(), token_path)   # save (K, T_tokens)
            token_paths.append(token_path)
        except Exception as e:
            print(f"  [WARN] Tokenisation failed for {wav_path}: {e}")

    return token_paths


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_preprocessing(cfg: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr = cfg.get("sample_rate", 32000)
    seg_sec = cfg.get("segment_seconds", 10.0)
    raw_dir = Path(cfg["raw_audio_dir"])
    processed_dir = Path(cfg.get("processed_dir", "data/processed"))
    token_dir = Path(cfg.get("token_dir", "data/tokens"))
    manifest_dir = Path(cfg.get("manifest_dir", "data/manifests"))

    for d in [processed_dir, token_dir, manifest_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load MusicGen just for the EnCodec tokeniser
    print("Loading MusicGen for tokenisation …")
    model = MusicGen.get_pretrained(cfg.get("model_name", "facebook/musicgen-small"))
    model = model.to(device)

    # Read Saraga metadata JSON if provided
    meta_json = cfg.get("saraga_meta_json", None)
    metadata: Dict[str, dict] = {}
    if meta_json and Path(meta_json).exists():
        with open(meta_json) as f:
            metadata = json.load(f)

    records = []
    audio_extensions = {".wav", ".mp3", ".flac", ".ogg"}

    for src_path in sorted(raw_dir.rglob("*")):
        if src_path.suffix.lower() not in audio_extensions:
            continue

        # 1. Resample + normalise
        dst_path = str(processed_dir / src_path.relative_to(raw_dir).with_suffix(".wav"))
        ok = resample_and_normalise(str(src_path), dst_path, target_sr=sr)
        if not ok:
            continue

        # 2. Chunk
        chunk_dir = str(processed_dir / "chunks" / src_path.stem)
        chunks = chunk_audio_file(dst_path, chunk_dir, segment_sec=seg_sec, sr=sr)
        if not chunks:
            continue

        # 3. Look up metadata for this file
        file_meta = metadata.get(src_path.stem, {})
        raga = file_meta.get("raga", "Unknown")
        instruments = file_meta.get("instruments", ["sitar", "tabla"])
        tempo = file_meta.get("tempo", "slow")
        tradition = file_meta.get("tradition", "hindustani")

        prompt = build_prompt(raga, instruments, tempo)

        # 4. Tokenise chunks
        chunk_token_dir = str(token_dir / src_path.stem)
        token_files = encode_audio_to_tokens(chunks, model, device, chunk_token_dir)

        for tok_path in token_files:
            records.append({
                "token_path": tok_path,
                "text_prompt": prompt,
                "raga": raga,
                "tradition": tradition,
                "instruments": ",".join(instruments),
                "tempo": tempo,
            })

    # 5. Build manifest and train/val split (80/20)
    df = pd.DataFrame(records)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    split = int(len(df) * 0.8)
    train_df = df[:split]
    val_df = df[split:]

    train_df.to_csv(str(manifest_dir / "train.csv"), index=False)
    val_df.to_csv(str(manifest_dir / "val.csv"), index=False)

    print(f"\nDone. Train: {len(train_df)} | Val: {len(val_df)} segments")
    print(f"Manifests saved to {manifest_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Preprocess Saraga audio for MusicGen fine-tuning")
    parser.add_argument("--config", type=str, default="configs/data.yaml",
                        help="Path to data config YAML")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_preprocessing(cfg)


if __name__ == "__main__":
    main()
