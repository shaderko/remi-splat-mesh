"""Mesh extraction and cleanup."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes

from .types import Mesh


def _adjacency(faces: np.ndarray, count: int) -> sparse.csr_matrix:
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2],
                           faces[:, 1], faces[:, 2], faces[:, 0]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0],
                           faces[:, 0], faces[:, 1], faces[:, 2]])
    graph = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)),
                              shape=(count, count)).tocsr()
    graph.data[:] = 1.0
    return graph


def extract_isosurface(field: np.ndarray, level: float, voxel: np.ndarray,
                       offset: np.ndarray) -> Mesh:
    """Marching cubes on the field; vertices are returned in world space."""
    vertices, faces, _, _ = marching_cubes(np.asarray(field, dtype=np.float32),
                                           level=float(level),
                                           spacing=tuple(float(v) for v in voxel),
                                           allow_degenerate=False)
    return Mesh(np.asarray(vertices, dtype=np.float64) + offset,
                np.asarray(faces, dtype=np.int64))


def component_labels(mesh: Mesh) -> np.ndarray:
    graph = _adjacency(mesh.faces, len(mesh.vertices))
    _, labels = connected_components(graph, directed=False)
    return labels


def drop_small_components(mesh: Mesh, min_faces: int) -> tuple[Mesh, int]:
    """Remove whole connected components smaller than min_faces. Returns (mesh, components_seen)."""
    if len(mesh.faces) == 0:
        return mesh, 0
    labels = component_labels(mesh)
    face_labels = labels[mesh.faces[:, 0]]
    counts = np.bincount(face_labels)
    keep = np.isin(face_labels, np.flatnonzero(counts >= int(min_faces)))
    if keep.all():
        return mesh, int(len(counts))
    faces = mesh.faces[keep]
    used = np.unique(faces)
    remap = np.full(len(mesh.vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return Mesh(mesh.vertices[used], remap[faces]), int(len(counts))


def taubin_smooth(mesh: Mesh, iterations: int, lam: float = 0.5,
                  mu: float = -0.53) -> Mesh:
    """Volume-preserving Laplacian smoothing (Taubin lambda/mu)."""
    if iterations <= 0 or len(mesh.faces) == 0:
        return mesh
    graph = _adjacency(mesh.faces, len(mesh.vertices))
    degree = np.maximum(np.asarray(graph.sum(axis=1)).ravel(), 1.0)[:, None]
    vertices = mesh.vertices.copy()
    for _ in range(iterations):
        for factor in (lam, mu):
            neighbours = (graph @ vertices) / degree
            vertices = vertices + factor * (neighbours - vertices)
    return Mesh(vertices, mesh.faces)


def clean_mesh(mesh: Mesh, min_faces: int, smoothing_iterations: int) -> tuple[Mesh, int]:
    mesh, components_seen = drop_small_components(mesh, min_faces)
    mesh = taubin_smooth(mesh, smoothing_iterations)
    return mesh, components_seen
