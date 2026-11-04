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

    flat_field = field.reshape(-1)
    size = resolution

    # Per-axis extent of each splat's support ellipsoid: the cube-of-largest-axis
    # rule touched far more voxels than the Gaussian can influence.
    variance = np.einsum("nij,nj,nij->ni", rotations, scales ** 2, rotations)
    radius = np.ceil(config.support_sigma * np.sqrt(np.maximum(variance, 0.0)) / voxel)
    radius = np.clip(radius, 1, config.max_radius).astype(np.int64)

    total = len(positions)
    done = 0
    keys, group = np.unique(radius, axis=0, return_inverse=True)
    for index, key in enumerate(keys):
        members = np.flatnonzero(group == index)
        rx, ry, rz = (int(v) for v in key)
        offset = np.stack(np.meshgrid(np.arange(-rx, rx + 1, dtype=np.int64),
                                      np.arange(-ry, ry + 1, dtype=np.int64),
                                      np.arange(-rz, rz + 1, dtype=np.int64),
                                      indexing="ij"), axis=-1).reshape(-1, 3)
        width = len(offset)
        batch_size = max(1, min(len(members), 500_000 // width))
        for first in range(0, len(members), batch_size):
            batch = members[first:first + batch_size]
            cells = np.floor((positions[batch] - low) / voxel).astype(np.int64)[:, None, :]
            cells = cells + offset[None]
            np.clip(cells, 0, size - 1, out=cells)
            centres = low + (cells + 0.5) * voxel
            delta = centres - positions[batch][:, None, :]
            local = np.einsum("bmi,bij->bmj", delta, rotations[batch])
            local /= scales[batch][:, None, :]
            mahalanobis = np.einsum("bmj,bmj->bm", local, local)
            contribution = opacities[batch][:, None] * np.exp(-0.5 * mahalanobis)
            flat = (cells[..., 0] * size + cells[..., 1]) * size + cells[..., 2]
            keep = contribution > config.density_cutoff
            index_values = flat[keep]
            values = contribution[keep]
            if len(values):
                order = np.argsort(index_values, kind="stable")
                index_values = index_values[order]
                values = values[order]
                starts = np.flatnonzero(np.r_[True, index_values[1:] != index_values[:-1]])
                flat_field[index_values[starts]] += np.add.reduceat(values, starts)
            done += len(batch)
            if progress is not None:
                progress(done / total)
    if progress is not None:
        progress(1.0)
    return field, low, voxel