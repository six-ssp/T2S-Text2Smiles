"""Configuration loading, reproducibility seeding, and T4-safe precision helpers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a plain dictionary."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {cfg_path}, got {type(data).__name__}")
    return data


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enable_tf32(device: torch.device | str) -> bool:
    """Explicit opt-in for new runs only; never change historical precision on import."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    enabled = torch.cuda.get_device_capability(dev)[0] >= 8
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled
    return enabled


def resolve_amp_dtype(requested: str = "fp16", device: torch.device | str | None = None) -> Tuple[torch.dtype, bool]:
    """Resolve safe AMP dtype and whether GradScaler should be enabled.

    NVIDIA Tesla T4 (Compute Capability 7.5) does NOT support native BF16 or TF32.
    If `bf16` is requested on a GPU with CC < 8.0, this helper downgrades to `fp16`
    to prevent crashes or silent slow emulation.
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    req = requested.lower().strip()

    if dev.type != "cuda" or req in {"fp32", "float32", "none"}:
        return torch.float32, False

    if req in {"bf16", "bfloat16"}:
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        # Safe fallback for T4 (CC 7.5) and older GPUs.
        return torch.float16, True

    if req in {"fp16", "float16"}:
        return torch.float16, True

    raise ValueError(f"Unsupported precision setting: {requested!r}")
