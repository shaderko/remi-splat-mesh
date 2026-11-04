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

    edges = np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]],
                            mesh.faces[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)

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
