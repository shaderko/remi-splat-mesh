# remi-splat-mesh

Convert 3D Gaussian splats into a triangle mesh.

The mesh is the iso-surface of the **accumulated opacity field**: each splat
contributes its Gaussian density to a voxel grid, the surface is taken where
that field crosses a level, and the result is cleaned and smoothed. No source
mesh, no rendered images, no learned model — the splats are the only input.

## Install

```bash
pip install -e .
```

Python 3.10+. Depends on numpy, scipy and scikit-image.

## Library

```python
from splatmesh import ExtractConfig, extract_mesh_file

result = extract_mesh_file("splats.npz", "mesh.ply",
                           ExtractConfig(resolution=512, level=0.05))
print(result.report.triangles, result.report.components)
```

Working with arrays instead of files:

```python
from splatmesh import GaussianSplats, ExtractConfig, extract_mesh

splats = GaussianSplats(positions=..., scales=..., rotations=..., opacities=...)
result = extract_mesh(splats, ExtractConfig(resolution=256))
mesh = result.mesh          # mesh.vertices, mesh.faces
```

`extract_mesh` is a pure function: it takes arrays, returns arrays, touches no
files and holds no state.

## Command line

```bash
splat-mesh splats.npz -o mesh.ply --resolution 512 --level 0.05 --json
```

## Input format

`.npz` with activated parameters:

| array | shape | meaning |
|---|---|---|
| `positions` | (N, 3) | world-space centres |
| `scales` | (N, 3) | activated standard deviations, not log |
| `rotations` | (N, 4) | unit quaternions, WXYZ |
| `opacities` | (N,) | activated, in [0, 1] |
| `sh_dc` | (N, 3) | optional, unused for geometry |

## How it works

1. **Field.** Each splat's anisotropic Gaussian is written into a dense voxel
   grid. Peaks that are close together sum, so the field is dense where the
   splats are dense.
2. **Normalisation.** With `size_normalize`, each splat is scaled by
   `median(tangential sigma) / tangential sigma` so large and small splats
   contribute comparably.
3. **Iso-surface.** Marching cubes at `level`. Every extracted surface is
   closed and manifold by construction.
4. **Cleanup.** Components below `min_component_faces` are dropped (reported,
   never silent) and Taubin smoothing removes voxel-scale noise without
   shrinking the surface.

## Settings that matter

| setting | effect |
|---|---|
| `level` | lower fills gaps and merges parts; higher separates thin structure |
| `resolution` | detail and cost; memory is `resolution^3 * 4` bytes |
| `size_normalize` | keeps the level meaningful when splat sizes vary |
| `min_component_faces` | removes dust; 500 is a good default |

At 512 the field needs ~512 MB. 768 doubles the triangles for a modest
accuracy gain and is usually not worth the time.

## Limits

- Thin structures below one voxel disappear; raise resolution or splat count.
- Overlapping splats merge, so closely spaced sheets become one surface.
- Isolated splats become isolated closed shells, which shows up as a high
  component count. That is the input, not a defect.
- The output preserves what the splats show. It is not a reconstruction of an
  underlying object that the splats do not fully sample.
