"""GPU accumulation of the opacity field.

Same arithmetic as field.build_opacity_field, executed on a CUDA device with
index_add_ scatter. Falls back to the numpy path when torch or CUDA is absent.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def available() -> bool:
    try:
        import torch
    except ModuleNotFoundError:
        return False
    return torch.cuda.is_available()


def build_opacity_field_gpu(splats, config, progress: Callable[[float], None] | None = None
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    from .field import bounds_for

    if config.bounds is not None:
        low = np.asarray(config.bounds[0], dtype=np.float64)
        high = np.asarray(config.bounds[1], dtype=np.float64)
        if low.shape != (3,) or high.shape != (3,) or np.any(high <= low):
            raise ValueError("bounds must be two 3-vectors with high > low")
    else:
        low, high = bounds_for(splats, config.padding)

    device = torch.device("cuda")
    size = int(config.resolution)
    voxel_np = (high - low) / size

    def tensor(value, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=device)

    low_t = tensor(low)
    voxel_t = tensor(voxel_np)
    positions = tensor(splats.positions)
    rotations = tensor(_rotation_matrices(splats.rotations))
    scales = torch.clamp(tensor(splats.scales), min=config.min_splat_sigma_voxels * float(voxel_np.min()))
    opacities = tensor(splats.opacities)
    if config.size_normalize:
        tangential = torch.sqrt(torch.clamp(scales[:, 0] * scales[:, 1], min=1e-12))
        reference = torch.median(tangential)
        opacities = opacities * (reference / torch.clamp(tangential, min=1e-12))

    variance = torch.einsum("nij,nj,nij->ni", rotations, scales ** 2, rotations)
    radius = torch.ceil(config.support_sigma * torch.sqrt(torch.clamp(variance, min=0.0))
                        / voxel_t)
    radius = torch.clamp(radius, 1, config.max_radius).to(torch.int64)

    field = torch.zeros(size ** 3, dtype=torch.float32, device=device)
    keys, group = torch.unique(radius, dim=0, return_inverse=True)
    total = len(positions)
    done = 0
    for index in range(len(keys)):
        members = torch.nonzero(group == index, as_tuple=False).flatten()
        rx, ry, rz = (int(v) for v in keys[index].tolist())
        axis_x = torch.arange(-rx, rx + 1, dtype=torch.int64, device=device)
        axis_y = torch.arange(-ry, ry + 1, dtype=torch.int64, device=device)
        axis_z = torch.arange(-rz, rz + 1, dtype=torch.int64, device=device)
        grid = torch.meshgrid(axis_x, axis_y, axis_z, indexing="ij")
        offset = torch.stack(grid, dim=-1).reshape(-1, 3)
        width = offset.shape[0]
        batch_size = max(1, min(len(members), 1_000_000 // width))
        for first in range(0, len(members), batch_size):
            batch = members[first:first + batch_size]
            cells = torch.floor((positions[batch] - low_t) / voxel_t).to(torch.int64)[:, None, :]
            cells = torch.clamp(cells + offset[None], 0, size - 1)
            centres = low_t + (cells.to(torch.float32) + 0.5) * voxel_t
            delta = centres - positions[batch][:, None, :]
            local = torch.einsum("bmi,bij->bmj", delta, rotations[batch])
            local = local / scales[batch][:, None, :]
            mahalanobis = torch.einsum("bmj,bmj->bm", local, local)
            contribution = opacities[batch][:, None] * torch.exp(-0.5 * mahalanobis)
            flat = (cells[..., 0] * size + cells[..., 1]) * size + cells[..., 2]
            keep = contribution > config.density_cutoff
            if bool(keep.any()):
                field.index_add_(0, flat[keep], contribution[keep])
            done += len(batch)
            if progress is not None:
                progress(done / total)

    return (field.reshape(size, size, size).cpu().numpy().astype(config.dtype),
            low, voxel_np)


def _rotation_matrices(quaternions: np.ndarray) -> np.ndarray:
    """WXYZ quaternions to rotation matrices without scipy."""
    q = np.asarray(quaternions, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    matrices = np.empty((len(q), 3, 3))
    matrices[:, 0, 0] = 1 - 2 * (y * y + z * z)
    matrices[:, 0, 1] = 2 * (x * y - w * z)
    matrices[:, 0, 2] = 2 * (x * z + w * y)
    matrices[:, 1, 0] = 2 * (x * y + w * z)
    matrices[:, 1, 1] = 1 - 2 * (x * x + z * z)
    matrices[:, 1, 2] = 2 * (y * z - w * x)
    matrices[:, 2, 0] = 2 * (x * z - w * y)
    matrices[:, 2, 1] = 2 * (y * z + w * x)
    matrices[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return matrices
