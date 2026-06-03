"""
dataset.py
----------
PyTorch Dataset for pre-tokenised Indian classical audio segments.

Workflow:
  1. preprocess.py encodes raw .wav files through MusicGen's EnCodec tokeniser
     and saves a manifest CSV: path_to_token_file | text_prompt | raga | tradition
  2. RagaDataset reads the manifest and loads pre-saved token tensors on the fly.
  3. Classifier-Free Guidance (CFG) dropout randomly blanks the text condition
     for a fraction of training steps, enabling conditional + unconditional generation.
"""

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RagaDataset(Dataset):
    """
    Loads pre-tokenised raga audio segments and their text conditions.

    Each item in the manifest CSV must have columns:
      - token_path   : Path to a .pt file containing a LongTensor of shape (K, T)
                       where K = number of codebooks (4 for MusicGen-small),
                       T = number of time steps.
      - text_prompt  : Conditioning text string.
      - raga         : Raga name (metadata, not used during training).
      - tradition    : "hindustani" or "carnatic".

    Args:
        manifest_csv    (str)  : Path to the CSV manifest file.
        sample_rate     (int)  : Audio sample rate (used for assertions only).
        segment_seconds (float): Expected clip length in seconds.
        cfg_dropout     (float): Probability of blanking the text condition (CFG).
        max_token_len   (int)  : Truncate token sequences longer than this value.
        raga_filter     (list) : If provided, only include rows matching these ragas.
    """

    # Blank prompt used for classifier-free guidance unconditional pass
    CFG_BLANK_PROMPT = ""

    def __init__(
        self,
        manifest_csv: str,
        sample_rate: int = 32000,
        segment_seconds: float = 10.0,
        cfg_dropout: float = 0.1,
        max_token_len: int = 500,
        raga_filter: Optional[List[str]] = None,
    ):
        self.sample_rate = sample_rate
        self.segment_seconds = segment_seconds
        self.cfg_dropout = cfg_dropout
        self.max_token_len = max_token_len

        df = pd.read_csv(manifest_csv)
        required_cols = {"token_path", "text_prompt", "raga", "tradition"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Manifest CSV is missing columns: {missing}")

        if raga_filter:
            raga_filter_lower = [r.lower() for r in raga_filter]
            df = df[df["raga"].str.lower().isin(raga_filter_lower)].reset_index(drop=True)

        # Drop rows with missing token files
        df = df[df["token_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)

        self.manifest = df
        print(
            f"[RagaDataset] Loaded {len(self.manifest)} segments | "
            f"Ragas: {sorted(self.manifest['raga'].unique())} | "
            f"CFG dropout: {cfg_dropout:.0%}"
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict:
        row = self.manifest.iloc[idx]

        # Load token tensor: (K, T)
        tokens: torch.Tensor = torch.load(row["token_path"], map_location="cpu")

        # Truncate if needed
        if tokens.shape[-1] > self.max_token_len:
            start = random.randint(0, tokens.shape[-1] - self.max_token_len)
            tokens = tokens[:, start : start + self.max_token_len]

        # CFG dropout: blank the text condition with probability cfg_dropout
        text = row["text_prompt"]
        if self.cfg_dropout > 0 and random.random() < self.cfg_dropout:
            text = self.CFG_BLANK_PROMPT

        return {
            "tokens": tokens,          # LongTensor (K, T)
            "text": text,              # str
            "raga": row["raga"],       # str (for logging)
            "tradition": row["tradition"],  # str
        }

    def raga_distribution(self) -> pd.Series:
        """Return count of segments per raga."""
        return self.manifest["raga"].value_counts()

    def tradition_split(self) -> pd.Series:
        """Return count of segments per tradition."""
        return self.manifest["tradition"].value_counts()


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------

def collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate a list of dataset items into a batch.

    Pads token sequences along the time axis (dim=1) to the maximum
    length in the batch, using -1 as the padding index (ignored in loss).
    """
    max_len = max(item["tokens"].shape[-1] for item in batch)
    K = batch[0]["tokens"].shape[0]

    token_batch = torch.full((len(batch), K, max_len), fill_value=-1, dtype=torch.long)
    padding_mask = torch.zeros(len(batch), max_len, dtype=torch.bool)  # True = padded

    for i, item in enumerate(batch):
        t = item["tokens"].shape[-1]
        token_batch[i, :, :t] = item["tokens"]
        padding_mask[i, t:] = True

    texts = [item["text"] for item in batch]
    ragas = [item["raga"] for item in batch]

    return {
        "tokens":       token_batch,    # (B, K, T_max)
        "text":         texts,          # list[str], length B
        "padding_mask": padding_mask,   # (B, T_max) bool
        "raga":         ragas,          # list[str]
    }
