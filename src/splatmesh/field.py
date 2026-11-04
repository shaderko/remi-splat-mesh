"""Accumulated opacity field on a dense voxel grid."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from .types import ExtractConfig, GaussianSplats


def bounds_for(splats: GaussianSplats, padding: float) -> tuple[np.ndarray, np.ndarray]:
    low = splats.positions.min(axis=0)
    high = splats.positions.max(axis=0)
    pad = (high - low) * float(padding)
    return low - pad, high + pad


def build_opacity_field(splats: GaussianSplats,
                        config: ExtractConfig,
                        progress: Callable[[float], None] | None = None
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum each splat's Gaussian density into a dense grid.

    Returns (field, bounds_min, voxel_size). The field is the quantity the
    renderer accumulates, evaluated pointwise; its iso-surface is the mesh.
    """
    if config.bounds is not None:
        low = np.asarray(config.bounds[0], dtype=np.float64)
        high = np.asarray(config.bounds[1], dtype=np.float64)
        if low.shape != (3,) or high.shape != (3,) or np.any(high <= low):
            raise ValueError("bounds must be two 3-vectors with high > low")
    else:
        low, high = bounds_for(splats, config.padding)

    resolution = int(config.resolution)
    voxel = (high - low) / resolution
    field = np.zeros((resolution,) * 3, dtype=config.dtype)

    positions = splats.positions
    rotations = Rotation.from_quat(splats.rotations[:, [1, 2, 3, 0]]).as_matrix()
    scales = np.maximum(splats.scales, config.min_splat_sigma_voxels * float(voxel.min()))
    opacities = splats.opacities.astype(np.float64)
    if config.size_normalize:
        tangential = np.sqrt(np.maximum(scales[:, 0] * scales[:, 1], 1e-12))
        reference = float(np.median(tangential))
        opacities = opacities * (reference / np.maximum(tangential, 1e-12))

    minimum_voxel = float(voxel.min())
    report_every = max(len(positions) // 20, 1)
    for index in range(len(positions)):
        radius = min(config.max_radius,
                     max(1, int(np.ceil(config.support_sigma
                                        * float(scales[index].max()) / minimum_voxel))))
        axis = np.arange(-radius, radius + 1, dtype=np.int64)
        offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"),
                           axis=-1).reshape(-1, 3)
        base = np.floor((positions[index] - low) / voxel).astype(np.int64)
        cells = np.clip(base[None, :] + offsets, 0, resolution - 1)
        centres = low + (cells + 0.5) * voxel
        local = (centres - positions[index]) @ rotations[index] / scales[index]
        mahalanobis = np.sum(local * local, axis=1)
        contribution = opacities[index] * np.exp(-0.5 * mahalanobis)
        keep = contribution > config.density_cutoff
        if keep.any():
            field[cells[keep, 0], cells[keep, 1], cells[keep, 2]] += contribution[keep]
        if progress is not None and (index + 1) % report_every == 0:
            progress((index + 1) / len(positions))
    if progress is not None:
        progress(1.0)
    return field, low, voxel
