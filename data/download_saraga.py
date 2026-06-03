"""
download_saraga.py
------------------
Download the Saraga Indian classical music corpus from Zenodo.

Saraga Hindustani: https://zenodo.org/record/5688928
Saraga Carnatic:   https://zenodo.org/record/5553925

Both datasets are released under CC BY-NC-SA 4.0.
You must accept the licence on Zenodo before downloading.

Usage:
    python data/download_saraga.py --output data/raw/saraga --subset both
    python data/download_saraga.py --output data/raw/saraga --subset hindustani --max_concerts 10
"""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Optional


# Zenodo record IDs (public)
ZENODO_RECORDS = {
    "hindustani": "5688928",
    "carnatic":   "5553925",
}

# Zenodo API base
ZENODO_API = "https://zenodo.org/api/records"


def get_record_files(record_id: str) -> list:
    """Fetch file list from Zenodo API for a given record ID."""
    url = f"{ZENODO_API}/{record_id}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        return data.get("files", [])
    except Exception as e:
        print(f"  [WARN] Could not fetch record {record_id}: {e}")
        return []


def download_file(url: str, dest: Path, show_progress: bool = True) -> bool:
    """Download a single file with a simple progress display."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  [SKIP] Already exists: {dest.name}")
        return True

    print(f"  Downloading: {dest.name} …", end="", flush=True)
    t0 = time.time()
    try:
        urllib.request.urlretrieve(url, str(dest))
        elapsed = time.time() - t0
        size_mb = dest.stat().st_size / 1e6
        print(f" {size_mb:.1f} MB in {elapsed:.1f}s")
        return True
    except Exception as e:
        print(f" FAILED: {e}")
        if dest.exists():
            dest.unlink()
        return False


def download_subset(
    subset: str,
    output_dir: Path,
    max_concerts: Optional[int] = None,
) -> None:
    """Download all audio files for one Saraga subset (hindustani or carnatic)."""
    record_id = ZENODO_RECORDS[subset]
    print(f"\n{'='*60}")
    print(f"Fetching file list for Saraga {subset.capitalize()} (record {record_id}) …")

    files = get_record_files(record_id)
    if not files:
        print("  No files found. Check that you have accepted the Zenodo licence.")
        return

    audio_files = [f for f in files if f["key"].endswith(".mp3") or f["key"].endswith(".wav")]
    print(f"  Found {len(audio_files)} audio files.")

    if max_concerts is not None:
        # Each concert typically has one audio file; limit to max_concerts
        audio_files = audio_files[:max_concerts]
        print(f"  Limiting to first {max_concerts} files (--max_concerts flag).")

    out_subdir = output_dir / subset
    n_ok, n_fail = 0, 0

    for i, file_info in enumerate(audio_files, 1):
        url  = file_info["links"]["self"]
        name = file_info["key"]
        dest = out_subdir / name
        print(f"\n[{i}/{len(audio_files)}] ", end="")
        ok = download_file(url, dest)
        if ok:
            n_ok += 1
        else:
            n_fail += 1

    print(f"\nSaraga {subset}: {n_ok} downloaded, {n_fail} failed → {out_subdir}")


def main():
    parser = argparse.ArgumentParser(
        description="Download Saraga Indian classical music dataset from Zenodo"
    )
    parser.add_argument(
        "--output", type=str, default="data/raw/saraga",
        help="Root directory to save downloaded files (default: data/raw/saraga)"
    )
    parser.add_argument(
        "--subset", type=str, default="both",
        choices=["hindustani", "carnatic", "both"],
        help="Which corpus to download (default: both)"
    )
    parser.add_argument(
        "--max_concerts", type=int, default=None,
        help="If set, download only the first N audio files (for testing)"
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        "\n⚠️  LICENCE NOTICE\n"
        "  Saraga is released under CC BY-NC-SA 4.0 (non-commercial use only).\n"
        "  Please accept the licence on Zenodo before proceeding:\n"
        "    Hindustani: https://zenodo.org/record/5688928\n"
        "    Carnatic:   https://zenodo.org/record/5553925\n"
    )
    response = input("Have you accepted the licence? (yes/no): ").strip().lower()
    if response not in ("yes", "y"):
        print("Download cancelled. Accept the licence on Zenodo first.")
        return

    subsets = ["hindustani", "carnatic"] if args.subset == "both" else [args.subset]
    for subset in subsets:
        download_subset(subset, output_dir, max_concerts=args.max_concerts)

    print(f"\n✅ Done. Data saved to {output_dir}")


if __name__ == "__main__":
    main()
