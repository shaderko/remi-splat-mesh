"""Combinatorial topology diagnostics."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .types import Mesh


def topology(mesh: Mesh) -> dict[str, int]:
    """Triangle count, connected components, boundary and non-manifold edges."""
    if len(mesh.faces) == 0:
        return {"triangles": 0, "components": 0,
                "boundary_edges": 0, "nonmanifold_edges": 0}

    # One int64 per undirected edge: sorting 15M scalars instead of 15M rows.
    edges = np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]],
                            mesh.faces[:, [2, 0]]], axis=0).astype(np.int64)
    low = np.minimum(edges[:, 0], edges[:, 1])
    high = np.maximum(edges[:, 0], edges[:, 1])
    keys = low * np.int64(len(mesh.vertices)) + high
    _, counts = np.unique(keys, return_counts=True)

    rows = np.concatenate([mesh.faces[:, 0], mesh.faces[:, 1], mesh.faces[:, 2]])
    cols = np.concatenate([mesh.faces[:, 1], mesh.faces[:, 2], mesh.faces[:, 0]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)),
                       shape=(len(mesh.vertices), len(mesh.vertices))).tocsr()
    _, labels = connected_components(graph, directed=False)
    components = len(np.unique(labels[np.unique(mesh.faces)]))

    return {"triangles": int(len(mesh.faces)),
            "components": int(components),
            "boundary_edges": int((counts == 1).sum()),
            "nonmanifold_edges": int((counts > 2).sum())}