"""Public conversion API."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from .field import build_opacity_field
from .field_gpu import available as gpu_available, build_opacity_field_gpu
from .io import load_splats, save_mesh_ply
from .meshing import clean_mesh, extract_isosurface
from .topology import topology
from .types import ExtractConfig, ExtractReport, ExtractResult, GaussianSplats


def extract_mesh(splats: GaussianSplats, config: ExtractConfig | None = None,
                 progress: Callable[[float], None] | None = None) -> ExtractResult:
    """Extract a triangle mesh from Gaussian splats.

    Accumulates each splat's Gaussian density into a voxel field, takes the
    iso-surface at config.level, drops components below the face threshold,
    then Taubin-smooths. Pure function: no global state, no files touched.
    """
    config = config or ExtractConfig()
    if len(splats) == 0:
        raise ValueError("cannot extract from an empty splat set")

    device = config.device.lower()
    if device == "auto":
        device = "cuda" if gpu_available() else "cpu"
    if device == "cuda":
        field, low, voxel = build_opacity_field_gpu(splats, config, progress=progress)
    else:
        field, low, voxel = build_opacity_field(splats, config, progress=progress)
    raw = extract_isosurface(field, config.level, voxel, low)
    del field
    cleaned, components_seen = clean_mesh(raw, config.min_component_faces,
                                          config.taubin_iterations)
    stats = topology(cleaned)
    report = ExtractReport(
        splats=len(splats),
        resolution=int(config.resolution),
        level=float(config.level),
        grid_shape=(int(config.resolution),) * 3,
        voxel_size=tuple(float(v) for v in voxel),
        raw_triangles=int(len(raw.faces)),
        triangles=stats["triangles"],
        components_before=components_seen,
        components=stats["components"],
        boundary_edges=stats["boundary_edges"],
        nonmanifold_edges=stats["nonmanifold_edges"],
        removed_faces=int(len(raw.faces) - len(cleaned.faces)),
        bounds_min=tuple(float(v) for v in low),
        bounds_max=tuple(float(v) for v in (low + voxel * config.resolution)),
    )
    return ExtractResult(mesh=cleaned, report=report)


def extract_mesh_file(input_path: str | Path, output_path: str | Path,
                      config: ExtractConfig | None = None,
                      progress: Callable[[float], None] | None = None) -> ExtractResult:
    """Convenience wrapper: .npz splats in, .ply mesh out."""
    splats = load_splats(input_path)
    result = extract_mesh(splats, config, progress=progress)
    save_mesh_ply(result.mesh, output_path)
    return result