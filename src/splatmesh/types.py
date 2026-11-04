"""Public data types for the splat-to-mesh conversion."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class GaussianSplats:
    """Activated Gaussian splat parameters.

    positions : (N, 3) float
    scales    : (N, 3) float, activated standard deviations (not log)
    rotations : (N, 4) float, unit quaternions in WXYZ order
    opacities : (N,)   float, activated in [0, 1]
    colors    : (N, 3) float or None, optional SH DC for preview/export
    """

    positions: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    opacities: np.ndarray
    colors: np.ndarray | None = None

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions, dtype=np.float64)
        scales = np.asarray(self.scales, dtype=np.float64)
        rotations = np.asarray(self.rotations, dtype=np.float64)
        opacities = np.asarray(self.opacities, dtype=np.float64).reshape(-1)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")
        count = len(positions)
        if scales.shape != (count, 3):
            raise ValueError("scales must have shape (N, 3)")
        if rotations.shape != (count, 4):
            raise ValueError("rotations must have shape (N, 4) in WXYZ order")
        if opacities.shape != (count,):
            raise ValueError("opacities must have shape (N,)")
        if not np.isfinite(positions).all() or not np.isfinite(scales).all():
            raise ValueError("positions and scales must be finite")
        if np.any(scales <= 0.0):
            raise ValueError("scales must be strictly positive")
        if not np.isfinite(rotations).all():
            raise ValueError("rotations must be finite")
        norms = np.linalg.norm(rotations, axis=1)
        if np.any(norms < 1e-8):
            raise ValueError("rotations must be non-zero quaternions")
        rotations = rotations / norms[:, None]      # tolerate slightly unnormalised input
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "scales", scales)
        object.__setattr__(self, "rotations", rotations)
        object.__setattr__(self, "opacities", opacities)
        if self.colors is not None:
            colors = np.asarray(self.colors, dtype=np.float64)
            if colors.shape != (count, 3):
                raise ValueError("colors must have shape (N, 3)")
            object.__setattr__(self, "colors", colors)

    def __len__(self) -> int:
        return len(self.positions)

    def subset(self, mask: np.ndarray) -> "GaussianSplats":
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(self),):
            raise ValueError("mask must have shape (N,)")
        colors = None if self.colors is None else self.colors[mask]
        return GaussianSplats(self.positions[mask], self.scales[mask],
                              self.rotations[mask], self.opacities[mask], colors)


@dataclass(frozen=True)
class ExtractConfig:
    """Conversion settings. Defaults reproduce the validated ship/extraction recipe."""

    resolution: int = 512
    level: float = 0.05
    size_normalize: bool = True
    density_cutoff: float = 1e-4
    min_splat_sigma_voxels: float = 0.4
    support_sigma: float = 3.0
    max_radius: int = 16
    min_component_faces: int = 500
    taubin_iterations: int = 6
    padding: float = 0.05
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    dtype: np.dtype = np.float32
    device: str = "auto"          # "auto" | "cpu" | "cuda"

    def __post_init__(self) -> None:
        if self.resolution < 16:
            raise ValueError("resolution must be >= 16")
        if not 0.0 < self.level < 1.0:
            raise ValueError("level must be in (0, 1)")
        if self.min_component_faces < 0:
            raise ValueError("min_component_faces must be >= 0")
        if self.taubin_iterations < 0:
            raise ValueError("taubin_iterations must be >= 0")


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices, dtype=np.float64)
        faces = np.asarray(self.faces, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (V, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape (F, 3)")
        if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("faces reference missing vertices")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)

    @property
    def triangles(self) -> int:
        return len(self.faces)


@dataclass(frozen=True)
class ExtractReport:
    splats: int
    resolution: int
    level: float
    grid_shape: tuple[int, int, int]
    voxel_size: tuple[float, float, float]
    raw_triangles: int
    triangles: int
    components_before: int
    components: int
    boundary_edges: int
    nonmanifold_edges: int
    removed_faces: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]

    def as_dict(self) -> dict:
        return {
            "splats": self.splats,
            "resolution": self.resolution,
            "level": self.level,
            "grid_shape": list(self.grid_shape),
            "voxel_size": list(self.voxel_size),
            "raw_triangles": self.raw_triangles,
            "triangles": self.triangles,
            "components_before": self.components_before,
            "components": self.components,
            "boundary_edges": self.boundary_edges,
            "nonmanifold_edges": self.nonmanifold_edges,
            "removed_faces": self.removed_faces,
            "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
        }


@dataclass(frozen=True)
class ExtractResult:
    mesh: Mesh
    report: ExtractReport