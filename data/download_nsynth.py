"""
download_nsynth.py
------------------
Download a filtered subset of the NSynth dataset containing Indian classical
instrument sounds (sitar, tabla, sarod, bansuri, tanpura, veena).

NSynth is hosted on Google Magenta:
  https://magenta.tensorflow.org/datasets/nsynth

We use the NSynth test split (smallest, ~300 MB) and filter by instrument family.
NSynth is released under CC BY 4.0.

Usage:
    python data/download_nsynth.py --output data/raw/nsynth
    python data/download_nsynth.py --output data/raw/nsynth --split train
"""

import argparse
import json
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import List, Optional


NSYNTH_URLS = {
    "test":  "http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz",
    "valid": "http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-valid.jsonwav.tar.gz",
    "train": "http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-train.jsonwav.tar.gz",
}

# Instrument keywords to keep (NSynth uses English instrument family names)
INDIAN_KEYWORDS = [
    "string",   # sitar, sarod, veena
    "flute",    # bansuri
    "mallet",   # includes some Indian percussion
    "organ",    # harmonium proxy
    "reed",     # shehnai proxy
]

# Approximate size guide for user
SPLIT_SIZES = {"test": "~300 MB", "valid": "~800 MB", "train": "~22 GB"}


def download_with_progress(url: str, dest: Path) -> bool:
    """Stream download with a simple byte-count progress indicator."""
    if dest.exists():
        print(f"  [SKIP] Already downloaded: {dest.name}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {dest.name} (this may take a while) …")
    try:
        def reporthook(count, block_size, total_size):
            downloaded = count * block_size / 1e6
            if total_size > 0:
                pct = min(100, 100 * count * block_size / total_size)
                print(f"\r    {downloaded:.1f} MB / {total_size/1e6:.1f} MB ({pct:.0f}%)", end="", flush=True)
            else:
                print(f"\r    {downloaded:.1f} MB", end="", flush=True)

        urllib.request.urlretrieve(url, str(dest), reporthook=reporthook)
        print()  # newline after progress
        return True
    except Exception as e:
        print(f"\n  [ERROR] Download failed: {e}")
        if dest.exists():
            dest.unlink()
        return False


def extract_tarball(tar_path: Path, out_dir: Path) -> bool:
    """Extract a .tar.gz archive."""
    print(f"  Extracting {tar_path.name} …")
    try:
        with tarfile.open(str(tar_path), "r:gz") as tar:
            tar.extractall(str(out_dir))
        print(f"  Extracted to {out_dir}")
        return True
    except Exception as e:
        print(f"  [ERROR] Extraction failed: {e}")
        return False


def filter_indian_instruments(
    nsynth_dir: Path,
    out_dir: Path,
    keywords: List[str] = INDIAN_KEYWORDS,
) -> int:
    """
    Read NSynth metadata JSON and copy only Indian-instrument audio files.

    Returns number of files copied.
    """
    meta_path = nsynth_dir / "examples.json"
    audio_dir = nsynth_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not meta_path.exists():
        print(f"  [WARN] Metadata not found: {meta_path}")
        return 0

    with open(meta_path) as f:
        metadata = json.load(f)

    n_copied = 0
    for note_id, info in metadata.items():
        family = info.get("instrument_family_str", "").lower()
        if any(kw in family for kw in keywords):
            src = audio_dir / f"{note_id}.wav"
            dst = out_dir / f"{note_id}.wav"
            if src.exists() and not dst.exists():
                import shutil
                shutil.copy2(str(src), str(dst))
                n_copied += 1

    print(f"  Filtered {n_copied} Indian-instrument audio files → {out_dir}")
    return n_copied


def main():
    parser = argparse.ArgumentParser(
        description="Download and filter NSynth for Indian instrument sounds"
    )
    parser.add_argument(
        "--output", type=str, default="data/raw/nsynth",
        help="Root directory to save NSynth files (default: data/raw/nsynth)"
    )
    parser.add_argument(
        "--split", type=str, default="test",
        choices=["test", "valid", "train"],
        help=(
            "NSynth split to download. "
            "'test' (~300 MB) recommended for quick experiments. "
            "'train' is ~22 GB."
        ),
    )
    parser.add_argument(
        "--keep_tarball", action="store_true",
        help="Keep the .tar.gz archive after extraction (default: delete it)"
    )
    parser.add_argument(
        "--skip_filter", action="store_true",
        help="Skip Indian-instrument filtering and keep all NSynth audio"
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    url = NSYNTH_URLS[args.split]
    size_hint = SPLIT_SIZES[args.split]
    tar_path = output_dir / f"nsynth-{args.split}.jsonwav.tar.gz"
    extract_dir = output_dir / f"nsynth-{args.split}"

    print(f"\nNSynth '{args.split}' split ({size_hint})")
    print(f"  Source: {url}")
    print(f"  Destination: {output_dir}\n")

    # Step 1: Download
    ok = download_with_progress(url, tar_path)
    if not ok:
        return

    # Step 2: Extract
    if not extract_dir.exists():
        ok = extract_tarball(tar_path, output_dir)
        if not ok:
            return
    else:
        print(f"  [SKIP] Already extracted: {extract_dir}")

    # Step 3: Filter
    if not args.skip_filter:
        filtered_dir = output_dir / f"nsynth-{args.split}-indian"
        n = filter_indian_instruments(extract_dir, filtered_dir)
        if n == 0:
            print("  [WARN] No Indian-instrument files found — try a different split or broaden INDIAN_KEYWORDS.")

    # Step 4: Optionally delete tarball
    if not args.keep_tarball and tar_path.exists():
        tar_path.unlink()
        print(f"  Deleted tarball: {tar_path.name}")

    print(f"\n✅ NSynth download complete. Files in {output_dir}")


if __name__ == "__main__":
    main()
