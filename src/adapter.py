"""
adapter.py
----------
Bottleneck Adapter modules for parameter-efficient fine-tuning of MusicGen.

Architecture:
    h_new = h + W_up · ReLU(W_down · LayerNorm(h))

Each adapter has:
  - LayerNorm (no trainable params — uses existing layer stats)
  - Down-projection: hidden_dim → bottleneck_dim
  - ReLU non-linearity
  - Up-projection:  bottleneck_dim → hidden_dim
  - Residual add

Only adapter parameters are trained; all base-model weights stay frozen.
"""

import math
import torch
import torch.nn as nn
from typing import Optional


class AdapterLayer(nn.Module):
    """
    Single bottleneck adapter inserted after a transformer FFN sublayer.

    Args:
        hidden_dim   (int)  : Dimension of transformer hidden states (e.g. 1024).
        bottleneck   (int)  : Bottleneck rank, typically 16–64.
        dropout      (float): Dropout rate applied after the up-projection.
        init_scale   (float): Scale for weight initialisation (near-zero → identity
                              at start of training, preserving the base model output).
    """

    def __init__(
        self,
        hidden_dim: int,
        bottleneck: int = 32,
        dropout: float = 0.1,
        init_scale: float = 1e-3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck = bottleneck

        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, bottleneck, bias=True)
        self.act = nn.ReLU()
        self.up = nn.Linear(bottleneck, hidden_dim, bias=True)
        self.drop = nn.Dropout(dropout)

        self._init_weights(init_scale)

    def _init_weights(self, scale: float) -> None:
        """Near-zero initialisation so the adapter starts as an identity mapping."""
        nn.init.normal_(self.down.weight, std=scale)
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, std=scale)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (batch, seq_len, hidden_dim)
        Returns:
            Residual-adapted hidden state, same shape as input.
        """
        residual = x
        x = self.layer_norm(x)
        x = self.down(x)
        x = self.act(x)
        x = self.up(x)
        x = self.drop(x)
        return residual + x

    def extra_repr(self) -> str:
        return f"hidden={self.hidden_dim}, bottleneck={self.bottleneck}"


# ---------------------------------------------------------------------------
# Patching utilities
# ---------------------------------------------------------------------------

class _FFNWithAdapter(nn.Module):
    """Wraps an existing FFN module with a trailing AdapterLayer."""

    def __init__(self, original_ffn: nn.Module, adapter: AdapterLayer):
        super().__init__()
        self.ffn = original_ffn
        self.adapter = adapter

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        out = self.ffn(x, *args, **kwargs)
        # Handle tuple outputs (some HF transformer layers return (hidden, cache))
        if isinstance(out, tuple):
            hidden, *rest = out
            hidden = self.adapter(hidden)
            return (hidden, *rest)
        return self.adapter(out)


def inject_adapters(
    model: nn.Module,
    target_module_name: str = "ffn",
    bottleneck: int = 32,
    dropout: float = 0.1,
    verbose: bool = True,
) -> nn.Module:
    """
    Walk the model and insert AdapterLayers after every sub-module whose
    name matches `target_module_name`.

    Args:
        model               : The MusicGen transformer (or its decoder).
        target_module_name  : Attribute name of the FFN in each layer.
        bottleneck          : Adapter bottleneck rank.
        dropout             : Dropout probability inside adapters.
        verbose             : Print injected adapter locations.

    Returns:
        The model with adapters injected (in-place modification).
    """
    n_injected = 0
    for name, module in model.named_modules():
        # Find transformer layers that contain the target FFN
        if hasattr(module, target_module_name):
            original_ffn = getattr(module, target_module_name)
            # Infer hidden dim from first Linear weight encountered
            hidden_dim = _infer_hidden_dim(original_ffn)
            if hidden_dim is None:
                continue
            adapter = AdapterLayer(hidden_dim, bottleneck=bottleneck, dropout=dropout)
            wrapped = _FFNWithAdapter(original_ffn, adapter)
            setattr(module, target_module_name, wrapped)
            n_injected += 1
            if verbose:
                print(f"  ↳ Adapter injected at: {name}.{target_module_name}  (hidden={hidden_dim})")
    print(f"\n[adapter] Injected {n_injected} adapter(s) with bottleneck={bottleneck}.")
    return model


def _infer_hidden_dim(module: nn.Module) -> Optional[int]:
    """Return output dim of the first Linear layer found (depth-first)."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            return m.out_features
    return None


def freeze_base_model(model: nn.Module) -> None:
    """
    Freeze all parameters except those inside AdapterLayer or LayerNorm
    (some implementations fine-tune LN too for better calibration).
    """
    for name, param in model.named_parameters():
        # Keep adapter params and any conditioning-side layer norms trainable
        if "adapter" in name or "adpt" in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)


def count_trainable_params(model: nn.Module) -> dict:
    """Return a dict with total / trainable param counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_pct": 100.0 * trainable / max(total, 1),
    }


def save_adapter_state(model: nn.Module, path: str) -> None:
    """Save only the adapter (trainable) parameters — compact checkpoint."""
    state = {k: v for k, v in model.state_dict().items() if "adapter" in k}
    torch.save(state, path)
    size_mb = sum(v.numel() * v.element_size() for v in state.values()) / 1e6
    print(f"[adapter] Saved {len(state)} adapter tensors ({size_mb:.1f} MB) → {path}")


def load_adapter_state(model: nn.Module, path: str, strict: bool = False) -> None:
    """Load adapter parameters into a model (base weights stay as-is)."""
    adapter_state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(adapter_state, strict=strict)
    if missing:
        print(f"[adapter] Missing keys: {missing}")
    if unexpected:
        print(f"[adapter] Unexpected keys: {unexpected}")
    print(f"[adapter] Loaded adapter state from {path}")
