"""
evaluate.py
-----------
Evaluation suite for comparing pretrained vs fine-tuned MusicGen on Indian classical audio.

Metrics:
  1. FAD  (Fréchet Audio Distance)    — lower is better
  2. KL Divergence                    — lower is better
  3. Svara Purity Score               — higher is better  [custom metric]
  4. Melodic Density                  — higher is better  [custom metric]
  5. Spectral Centroid Drift          — lower is better

Usage:
    python src/evaluate.py \\
        --real_dir      data/saraga/test \\
        --baseline_dir  outputs/samples/pretrained \\
        --finetuned_dir outputs/samples/finetuned \\
        --save_csv      outputs/metrics.csv
"""

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch

try:
    import librosa
    import librosa.feature
except ImportError:
    raise ImportError("Install librosa: pip install librosa")

try:
    import scipy.linalg
    import scipy.stats
except ImportError:
    raise ImportError("Install scipy: pip install scipy")

from src.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Raga scale definitions  (12-tone chroma, C = index 0)
# ---------------------------------------------------------------------------

RAGA_SCALES: Dict[str, List[int]] = {
    "yaman":           [0, 2, 4, 6, 7, 9, 11],
    "bhairav":         [0, 1, 4, 5, 7, 8, 11],
    "bhairavi":        [0, 1, 3, 5, 7, 8, 10],
    "darbari_kanada":  [0, 2, 3, 5, 7, 8, 10],
    "todi":            [0, 1, 3, 6, 7, 8, 11],
    "shankarabharanam":[0, 2, 4, 5, 7, 9, 11],
    "kalyani":         [0, 2, 4, 6, 7, 9, 11],
    "hamsadhwani":     [0, 2, 4, 7, 11],
    "charukesi":       [0, 2, 4, 5, 7, 8, 10],
}

# Map keywords in filenames/prompts to raga keys
KEYWORD_TO_RAGA = {
    "yaman": "yaman", "bhairav": "bhairav", "bhairavi": "bhairavi",
    "darbari": "darbari_kanada", "todi": "todi",
    "shankarabharanam": "shankarabharanam", "kalyani": "kalyani",
    "hamsadhwani": "hamsadhwani", "charukesi": "charukesi",
}


def detect_raga_from_name(name: str) -> Optional[str]:
    name_lower = name.lower()
    for kw, raga in KEYWORD_TO_RAGA.items():
        if kw in name_lower:
            return raga
    return None


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def load_audio(path: str, sr: int = 32000) -> np.ndarray:
    """Load mono audio at target sample rate, normalised to [-1, 1]."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    if y.max() > 0:
        y = y / np.abs(y).max()
    return y


def list_wav_files(directory: str) -> List[Path]:
    return sorted(Path(directory).glob("*.wav"))


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_vggish_embeddings(audio_files: List[Path], sr: int = 32000) -> np.ndarray:
    """
    Lightweight proxy for VGGish: uses Mel-spectrogram statistics as embedding.
    Replace with proper VGGish if GPU is available.

    Returns: (n_files, embedding_dim) numpy array
    """
    embeddings = []
    for p in audio_files:
        y = load_audio(str(p), sr=sr)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=sr // 2)
        mel_db = librosa.power_to_db(mel)
        # Feature vector: mean + std + percentiles per mel band
        feat = np.concatenate([
            mel_db.mean(axis=1),
            mel_db.std(axis=1),
            np.percentile(mel_db, 25, axis=1),
            np.percentile(mel_db, 75, axis=1),
        ])
        embeddings.append(feat)
    return np.array(embeddings, dtype=np.float32)


def extract_chroma(y: np.ndarray, sr: int = 32000) -> np.ndarray:
    """Compute time-averaged 12-bin chroma feature vector."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=36)
    return chroma.mean(axis=1)   # (12,)


def extract_spectral_centroid(y: np.ndarray, sr: int = 32000) -> float:
    """Mean spectral centroid (Hz)."""
    sc = librosa.feature.spectral_centroid(y=y, sr=sr)
    return float(sc.mean())


def extract_note_density(y: np.ndarray, sr: int = 32000) -> float:
    """
    Melodic density: estimated from onset rate and RMS energy variance.
    Higher → more melodic activity.
    """
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    # Normalise onset strength by total energy
    rms = librosa.feature.rms(y=y)[0]
    if rms.mean() > 0:
        onset_env = onset_env / rms.mean()
    # Rate = mean onset strength above threshold
    threshold = onset_env.mean() + onset_env.std()
    rate = float((onset_env > threshold).mean())
    return rate


# ---------------------------------------------------------------------------
# Metric implementations
# ---------------------------------------------------------------------------

def compute_fad(real_embeddings: np.ndarray, gen_embeddings: np.ndarray) -> float:
    """
    Fréchet Audio Distance between two embedding distributions.
    FAD = ||μ_r - μ_g||² + Tr(Σ_r + Σ_g - 2·√(Σ_r·Σ_g))
    """
    mu_r, sigma_r = real_embeddings.mean(0), np.cov(real_embeddings, rowvar=False)
    mu_g, sigma_g = gen_embeddings.mean(0), np.cov(gen_embeddings, rowvar=False)

    diff = mu_r - mu_g
    # Regularise to ensure positive-definiteness
    sigma_r += np.eye(sigma_r.shape[0]) * 1e-6
    sigma_g += np.eye(sigma_g.shape[0]) * 1e-6

    covmean, _ = scipy.linalg.sqrtm(sigma_r @ sigma_g, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fad = float(diff @ diff + np.trace(sigma_r + sigma_g - 2 * covmean))
    return max(fad, 0.0)


def compute_kl_divergence(real_embeddings: np.ndarray, gen_embeddings: np.ndarray) -> float:
    """
    Approximate KL divergence via Gaussian fits: KL(P_real || P_gen).
    """
    mu_r = real_embeddings.mean(0)
    mu_g = gen_embeddings.mean(0)

    # Use per-dimension KL(N(μ_r,σ_r²) || N(μ_g,σ_g²))
    var_r = real_embeddings.var(0) + 1e-8
    var_g = gen_embeddings.var(0) + 1e-8

    kl = 0.5 * np.sum(
        np.log(var_g / var_r) + (var_r + (mu_r - mu_g) ** 2) / var_g - 1
    )
    return float(kl)


def compute_svara_purity(
    audio_files: List[Path],
    raga_key: str,
    sr: int = 32000,
) -> float:
    """
    Svara Purity Score: fraction of chroma energy that falls on raga scale tones.

    For each file, compute mean chroma vector and measure how much energy
    lies on the raga's svara set vs all 12 semitones.

    Random noise → ~n_svaras/12 (baseline).
    Perfect raga adherence → 1.0.
    """
    scale_indices = RAGA_SCALES.get(raga_key, list(range(12)))
    scores = []
    for p in audio_files:
        y = load_audio(str(p), sr=sr)
        chroma = extract_chroma(y, sr)
        chroma = np.abs(chroma)
        total_energy = chroma.sum()
        if total_energy < 1e-6:
            continue
        scale_energy = chroma[scale_indices].sum()
        scores.append(scale_energy / total_energy)
    return float(np.mean(scores)) if scores else 0.0


def compute_melodic_density(audio_files: List[Path], sr: int = 32000) -> float:
    densities = []
    for p in audio_files:
        y = load_audio(str(p), sr=sr)
        densities.append(extract_note_density(y, sr))
    return float(np.mean(densities)) if densities else 0.0


def compute_spectral_centroid_drift(
    real_files: List[Path],
    gen_files: List[Path],
    sr: int = 32000,
) -> float:
    """
    Average absolute difference in spectral centroid between real and generated
    audio (normalised to [0, 1] by Nyquist frequency).
    """
    nyquist = sr / 2
    real_centroids = [extract_spectral_centroid(load_audio(str(p), sr), sr) for p in real_files]
    gen_centroids = [extract_spectral_centroid(load_audio(str(p), sr), sr) for p in gen_files]

    mu_real = np.mean(real_centroids)
    mu_gen = np.mean(gen_centroids)
    drift = abs(mu_real - mu_gen) / nyquist
    return float(drift)


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def evaluate(
    real_dir: str,
    baseline_dir: str,
    finetuned_dir: str,
    raga_name: str = "yaman",
    sr: int = 32000,
    save_csv: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Run all metrics for baseline (pretrained) and finetuned models.

    Returns:
        {
          "baseline":  {metric: value, ...},
          "finetuned": {metric: value, ...},
        }
    """
    real_files = list_wav_files(real_dir)
    base_files = list_wav_files(baseline_dir)
    ft_files   = list_wav_files(finetuned_dir)

    logger.info(f"Real: {len(real_files)} | Baseline: {len(base_files)} | Fine-tuned: {len(ft_files)}")

    # Embeddings for FAD / KL
    logger.info("Extracting embeddings …")
    real_emb = extract_vggish_embeddings(real_files, sr)
    base_emb = extract_vggish_embeddings(base_files, sr)
    ft_emb   = extract_vggish_embeddings(ft_files, sr)

    raga_key = raga_name.lower().replace(" ", "_")

    results: Dict[str, Dict[str, float]] = {}

    for label, emb, gen_files in [
        ("baseline", base_emb, base_files),
        ("finetuned", ft_emb, ft_files),
    ]:
        logger.info(f"\nComputing metrics for [{label}] …")
        fad  = compute_fad(real_emb, emb)
        kl   = compute_kl_divergence(real_emb, emb)
        svp  = compute_svara_purity(gen_files, raga_key, sr)
        meld = compute_melodic_density(gen_files, sr)
        scd  = compute_spectral_centroid_drift(real_files, gen_files, sr)

        results[label] = {
            "FAD":                     round(fad, 3),
            "KL_Divergence":           round(kl, 3),
            "Svara_Purity_Score":      round(svp, 3),
            "Melodic_Density":         round(meld, 3),
            "Spectral_Centroid_Drift": round(scd, 4),
        }
        logger.info(results[label])

    # Delta row
    delta: Dict[str, float] = {}
    for k in results["baseline"]:
        delta[k] = round(results["finetuned"][k] - results["baseline"][k], 3)
    results["delta"] = delta

    # Print table
    _print_table(results)

    # Save CSV
    if save_csv:
        _save_csv(results, save_csv)

    return results


def _print_table(results: Dict[str, Dict[str, float]]) -> None:
    header = f"{'Metric':<30} {'Baseline':>12} {'Fine-tuned':>12} {'Delta':>10}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for metric in results["baseline"]:
        b = results["baseline"][metric]
        f = results["finetuned"][metric]
        d = results["delta"][metric]
        print(f"{metric:<30} {b:>12.4f} {f:>12.4f} {d:>+10.4f}")
    print("=" * len(header))


def _save_csv(results: Dict[str, Dict[str, float]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    metrics = list(results["baseline"].keys())
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "baseline", "finetuned", "delta"])
        for m in metrics:
            writer.writerow([
                m,
                results["baseline"][m],
                results["finetuned"][m],
                results["delta"][m],
            ])
    logger.info(f"Metrics saved → {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate MusicGen outputs on Indian classical music metrics")
    parser.add_argument("--real_dir",      type=str, required=True,  help="Directory with ground-truth Saraga audio")
    parser.add_argument("--baseline_dir",  type=str, required=True,  help="Directory with pretrained MusicGen outputs")
    parser.add_argument("--finetuned_dir", type=str, required=True,  help="Directory with fine-tuned MusicGen outputs")
    parser.add_argument("--raga",          type=str, default="yaman", help="Raga name for Svara Purity Score")
    parser.add_argument("--sr",            type=int, default=32000,   help="Sample rate (Hz)")
    parser.add_argument("--save_csv",      type=str, default=None,    help="Path to save metrics CSV")
    args = parser.parse_args()

    evaluate(
        real_dir=args.real_dir,
        baseline_dir=args.baseline_dir,
        finetuned_dir=args.finetuned_dir,
        raga_name=args.raga,
        sr=args.sr,
        save_csv=args.save_csv,
    )


if __name__ == "__main__":
    main()
