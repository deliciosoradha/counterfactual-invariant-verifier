"""Segmentation-mask to PDE Dirichlet/Neumann boundary tensor converter.

Pure-NumPy projection of 2D soft segmentation masks (e.g., vortex cores,
thermal shields, shock fronts) into binary domain masks, boundary value
tensors, signed domain indicators, and 2D tile-launch geometry metadata.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np


@dataclass(frozen=True)
class InjectionConfig:
    """Target grid and boundary condition configuration."""

    grid_h: int = 512
    grid_w: int = 512
    dirichlet_value: float = 1.0
    neumann_value: float = 0.0
    mask_threshold: float = 0.5


def binarize_mask(soft_mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Binarize a soft segmentation mask into {0, 1} uint8."""
    return (soft_mask >= threshold).astype(np.uint8)


def resize_nearest(mask: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Nearest-neighbor 2D resampling without external imaging dependencies."""
    if target_h <= 0 or target_w <= 0:
        raise ValueError("target dimensions must be positive")
    h, w = mask.shape[-2], mask.shape[-1]
    if (h, w) == (target_h, target_w):
        return mask
    row_idx = np.linspace(0, h - 1, target_h).astype(int)
    col_idx = np.linspace(0, w - 1, target_w).astype(int)
    return mask[..., row_idx[:, None], col_idx]


def mask_to_boundary_tensors(
    soft_mask: np.ndarray, config: InjectionConfig | None = None
) -> Dict[str, np.ndarray]:
    """Convert a 2D (or singleton-batched) soft mask into PDE boundary tensors.

    Returns:
      - omega_mask: uint8 binary domain mask {0, 1}^{H x W}
      - dirichlet: float32 Dirichlet values (omega_mask * dirichlet_value)
      - neumann: float32 Neumann values ((1 - omega_mask) * neumann_value)
      - signed_distance_sign: float32 +1 inside / -1 outside sign field
    """
    cfg = config or InjectionConfig()
    m = np.asarray(soft_mask)
    if m.ndim > 2:
        m = m.reshape(m.shape[-2], m.shape[-1])
    if m.ndim != 2:
        raise ValueError("soft_mask must be 2D (or squeezable to 2D)")
    binary = binarize_mask(m.astype(np.float32), cfg.mask_threshold)
    binary = resize_nearest(binary, cfg.grid_h, cfg.grid_w)
    dirichlet = binary.astype(np.float32) * cfg.dirichlet_value
    neumann = (1 - binary).astype(np.float32) * cfg.neumann_value
    sign_field = np.where(binary == 1, 1.0, -1.0).astype(np.float32)
    return {
        "omega_mask": binary,
        "dirichlet": dirichlet,
        "neumann": neumann,
        "signed_distance_sign": sign_field,
    }


def build_launch_params(
    tensors: Dict[str, np.ndarray], block: int = 16
) -> Dict[str, Any]:
    """Derive 2D tile grid/block launch geometry for a GPU boundary kernel."""
    if block <= 0:
        raise ValueError("block size must be positive")
    h, w = tensors["omega_mask"].shape
    grid = ((h + block - 1) // block, (w + block - 1) // block)
    coverage = float(tensors["omega_mask"].mean())
    return {
        "grid_h": h,
        "grid_w": w,
        "block": block,
        "tile_grid": grid,
        "mask_coverage": coverage,
        "num_masked_cells": int(tensors["omega_mask"].sum()),
    }


def save_injection_bundle(
    tensors: Dict[str, np.ndarray],
    launch: Dict[str, Any],
    out_dir: str,
    tag: str = "bundle",
) -> str:
    """Persist compressed boundary tensor bundle (.npz) and geometry metadata (.json)."""
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f"{tag}.npz")
    np.savez_compressed(npz_path, **tensors)
    with open(os.path.join(out_dir, f"{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(launch, fh, indent=2, sort_keys=True)
    return npz_path


def synthetic_ring_mask(h: int = 128, w: int = 128) -> np.ndarray:
    """Generate a synthetic annular vortex-like soft mask for offline testing."""
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2.0, h / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    radius = min(h, w) * 0.25
    sigma = min(h, w) * 0.08
    soft = np.exp(-((r - radius) ** 2) / (2.0 * (sigma**2)))
    return soft.astype(np.float32)
