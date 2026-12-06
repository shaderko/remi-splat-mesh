# remi-splat-mesh

Convert 3D Gaussian splats into a triangle mesh.

The mesh is the iso-surface of the **accumulated opacity field**: each splat
contributes its Gaussian density to a voxel grid, the surface is taken where
that field crosses a level, and the result is cleaned and smoothed. No source
mesh, no rendered images, no learned model — the splats are the only input.

## Install

Download the wheel for your platform from the
[v0.2.0 release](https://github.com/shaderko/remi-splat-mesh/releases/tag/v0.2.0):

```text
macOS arm64     remi_splat_mesh-0.2.0-py3-none-macosx_11_0_arm64.whl
Linux x86_64    remi_splat_mesh-0.2.0-py3-none-manylinux_2_34_x86_64.whl
Windows x64     remi_splat_mesh-0.2.0-py3-none-win_amd64.whl
```

```bash
pip install /path/to/remi_splat_mesh-0.2.0-<platform>.whl
```

Platform wheels include the adaptive native library. For a source checkout:

```bash
pip install -e ".[test]"
python src/splatmesh/adaptive/build_native.py
```

Python 3.10+. Depends on numpy, scipy and scikit-image. Source builds need
CMake and a C++17 compiler.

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

### Adaptive native engine

The adaptive engine uses the native sparse two-level mesher. It is the engine
used by Remi Cloud and the Blender add-on:

```python
from splatmesh.adaptive import AdaptiveConfig, ThresholdConfig, reconstruct

mesh, metrics, _ = reconstruct(
    splats,
    AdaptiveConfig(resolution=512, min_component_faces=500, taubin_iterations=6),
    ThresholdConfig(level=0.05),
)
```

The platform wheel contains the compiled library. The Python package verifies
the native ABI and the SHA-256 of `adaptive.cpp` before loading it.

## Command line

```bash
splat-mesh splats.npz -o mesh.ply --resolution 512 --level 0.05 --json
splat-mesh-adaptive splats.npz --output mesh.ply --resolution 512
```

## Rust CPU core (static binary / wasm)

A dependency-light Rust implementation of the dense engine lives in `rust/`. It
builds to a single static Linux binary (no Python or libc required) and a wasm
module:

```bash
cd rust && ./build.sh
ls dist   # static binaries, wasm, and an offline browser demo with a 3D preview
```

See `rust/README.md` for sizes, the wasm JS API and benchmarks.

## Building the native library

Wheels built by the release workflow include the native library. For a source
checkout:

```bash
python src/splatmesh/adaptive/build_native.py
python -m pytest
```

The build uses CMake and a C++17 compiler. It is never run during a Cloud job or
inside Blender; install a platform wheel instead.

## Input format

`load_splats` accepts two layouts, detected from the file contents:

- **Remi native `.splat`** (`REMIGAUS` v1): a 16-byte header followed by 14
  `float32` per splat — position (3), activated scales (3), WXYZ rotation (4),
  linear opacity (1), SH DC (3). This is what Remi exports directly.
- **`.npz`** with activated arrays:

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
