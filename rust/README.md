# splatmesh (Rust, CPU)

A complete CPU implementation of the **dense** Gaussian-splat → mesh pipeline,
with no CUDA, PyTorch, NumPy, SciPy or scikit-image dependency. It reads Remi
`.npz` archives and native Remi `.splat` (`REMIGAUS`) files, takes the same
settings and writes the same `.ply` as the Python dense pipeline.

> Scope: this crate ports `extract_mesh` (`field.py` + marching cubes +
> cleanup). The separate adaptive engine in `src/splatmesh/adaptive` (the
> Cloud/Blender path, already native C++) is **not** ported here.

## Build

Native binary:

```bash
cargo build --release
# target/release/splat-mesh
```

Single static Linux binaries (for Daytona) and a wasm module:

```bash
./build.sh                 # release profile: recommended (fast)
PROFILE=small ./build.sh   # smallest binaries (slower)
ls -lh dist
```

```text
dist/splat-mesh-linux-x86_64   ~722 KB  static-pie, stripped, no libc needed
dist/splat-mesh-linux-aarch64  ~631 KB  static, stripped
dist/splatmesh.wasm            ~188 KB  wasm-bindgen module (use PROFILE=small for ~155 KB)
```

The script also handles the macOS cross-linker: static musl builds are linked
with Rust's bundled `rust-lld`. On macOS, make sure the rustup toolchain is
active (Homebrew's `rustc` can shadow it); `build.sh` prepends `~/.cargo/bin`.

## Use

```bash
splat-mesh splats.npz -o mesh.ply --json
splat-mesh splats.splat -o mesh.ply --resolution 256 --level 0.05 --target-vertices 150000 --taubin 2 --json
```

The input type is detected from the file contents, so the extension does not
matter.

```text
USAGE:
    splat-mesh <input.npz> -o <output.ply> [OPTIONS]

OPTIONS:
    -o, --output <PATH>            Output .ply (required)
        --resolution <N>           Voxel grid resolution per axis [256]
        --level <F>                Iso-level in (0, 1) [0.05]
        --size-normalize           Normalise splat sizes (default on)
        --no-size-normalize        Disable size normalisation
        --min-component-faces <N>  Drop components below N faces [500]
        --target-vertices <N>      Best-effort output vertex budget; 0 disables [150000]
        --taubin <N>               Taubin smoothing iterations after reduction [2]
        --padding <F>              Bounds padding fraction [0.05]
        --density-cutoff <F>       Per-voxel contribution cutoff [0.0001]
        --support-sigma <F>        Support radius in sigma [3.0]
        --max-radius <N>           Max support radius in voxels [16]
        --json                     Print the report as JSON
        --progress                 Print progress to stderr
        --timing                   Print elapsed time to stderr
```

After marching cubes and small-component cleanup, the compact preset uses a
sparse voxel grid to find short, connected edges to collapse. It does not merge
unconnected vertices that happen to be nearby. Collapses must pass local
topology and face-normal checks; open-boundary vertices are left in place.
Two light Taubin iterations run after reduction, with open and non-manifold
edges pinned. A mesh already below the budget is not decimated. If the limit
cannot be reached within the reduction bounds, the extractor keeps the larger
mesh, emits a CLI warning, and reports `vertex_budget_met: false` in JSON.
The report includes raw, post-prune, and final vertex counts.

For the former CLI recipe, use
`--resolution 512 --level 0.05 --target-vertices 0 --taubin 6`.

As a library:

```rust
use splatmesh::{extract_mesh, ExtractConfig, Splats};

let result = extract_mesh(&splats, &ExtractConfig::compact(), None)?;
let mesh = result.mesh;      // vertices: Vec<[f64; 3]>, faces: Vec<[u32; 3]>
let report = result.report;  // triangles, components, boundary/non-manifold edges, ...
```

`ExtractConfig::default()` keeps the original unbudgeted library recipe.

In-memory (no filesystem, works everywhere):

```rust
use splatmesh::{extract_mesh_npz_bytes, save_mesh_ply_bytes};

let result = extract_mesh_npz_bytes(&npz_bytes, &ExtractConfig::default())?;
let ply_bytes = save_mesh_ply_bytes(&result.mesh);

// Or one call:
let (ply_bytes, report) = splatmesh::extract_ply_npz_bytes(&npz_bytes, &config)?;
```

## wasm

The `wasm/` crate wraps the core with `wasm-bindgen`. It is built without
`rayon` (single-threaded) and without the filesystem, taking splat bytes
(Remi `REMIGAUS` `.splat` or `.npz`) and returning `.ply` bytes.

```bash
rustup target add wasm32-unknown-unknown
cargo build -p splatmesh-wasm --profile small --target wasm32-unknown-unknown

# generate JS glue (once)
cargo install wasm-bindgen-cli --version 0.2.130
wasm-bindgen --target web --out-dir dist/wasm \
  target/wasm32-unknown-unknown/small/splatmesh_wasm.wasm
```

```js
import init, { reconstruct_ply_with_vertex_budget } from './dist/wasm/splatmesh_wasm.js';

await init();
const npz = new Uint8Array(await file.arrayBuffer());
const ply = reconstruct_ply_with_vertex_budget(npz, 256, 0.05, true, 500, 2, 150000); // Uint8Array
```

The original `reconstruct_ply` and `reconstruct_report_json` bindings still
run without a vertex budget.

The wasm build is single-threaded by design (no `SharedArrayBuffer` / thread
setup). For larger jobs, run the static Linux binary instead. Threaded wasm is
possible later via `wasm-bindgen-rayon`.

### Offline browser demo (no server)

Generate a single self-contained HTML file with the wasm inlined as base64:

```bash
cargo install wasm-bindgen-cli --version 0.2.130   # must match the crate version
python3 tools/make_browser_demo.py \
  --wasm target/wasm32-unknown-unknown/small/splatmesh_wasm.wasm
```

Open `dist/browser/index.html` directly (double-click). It runs from `file://`
with no server, no network and no uploads: choose a Remi `.splat` or `.npz`,
convert, inspect the mesh in the 3D preview (drag to orbit, scroll to zoom,
double-click to reset), and download the `.ply`.

Three.js **r149** (MIT) is vendored at `tools/vendor/three.min.js` and inlined
into the page, so the ~800 KB HTML stays fully offline. `./build.sh` also
generates the demo automatically when `wasm-bindgen-cli` is on `PATH`.

## Input format

The input type is detected from the file contents.

### Remi `.splat` (REMIGAUS)

Native Remi export. A 16-byte header (`REMIGAUS`, u32 schema `1`, u32 count)
followed by `count × 14 × f32`:

| columns | meaning |
|---|---|
| 0..3 | world-space position (Z-up frame) |
| 3..6 | activated standard deviations (strictly positive) |
| 6..10 | unit WXYZ quaternion rotation |
| 10 | linear opacity in [0, 1] |
| 11..14 | SH DC (not clipped RGB) |

Count must be 1..=262144 and the file length must be exactly `16 + count * 56`.
This maps directly to `Splats`; no `.npz` conversion is needed.

### `.npz`

Activated parameters as arrays. Entries may be `float32` or `float64`, stored
or DEFLATE-compressed.

| array | shape | meaning |
|---|---|---|
| `positions` | (N, 3) | world-space centres |
| `scales` | (N, 3) | activated standard deviations, not log |
| `rotations` | (N, 4) | unit quaternions, WXYZ |
| `opacities` | (N,) | activated, in [0, 1] |
| `sh_dc` | (N, 3) | optional, unused for geometry |

The reader is a small in-tree ZIP + NPY parser (`src/npz.rs`) using only
`miniz_oxide`, so there is no `ndarray`, `zip`, `flate2` or `pest` dependency.

## How it is implemented

1. **Field** (`field.rs`). Splats are preprocessed into kernels (world→local
   transform, support box, cutoff), then accumulated into a dense `f32` grid.
   The grid is partitioned into **disjoint Z-slabs**; with `rayon` each slab is
   owned by one worker, so there are **no atomics** and no races. Boxes crossing
   a slab boundary are included in each overlapping slab, keeping the result
   seam-free. Voxels beyond the cutoff Mahalanobis distance skip `exp`.
2. **Iso-surface** (`marching_cubes.rs`). Two-pass parallel marching cubes.
   Pass 1 emits triangles as **global edge ids**; pass 2 sorts them into unique
   vertices and remaps faces. Globally welded, seam-free, no serial hash map.
   Winding is oriented outward by signed volume.
3. **Cleanup** (`meshing.rs`). Union-find component pruning, then Taubin
   smoothing on a CSR neighbour graph, parallelised over vertices.
4. **Topology** (`topology.rs`). Parallel sort of undirected edge keys counts
   boundary and non-manifold edges; components reuse union-find.
5. **Parallelism** (`parallel.rs`). Thin abstraction: rayon with the `parallel`
   feature, sequential otherwise (wasm / `--no-default-features`).

## Performance

120k-splat sphere shell (r = 0.35, σ = 0.01), level 0.3, size normalisation
off. Native measurements on Apple Silicon; static measurements inside Alpine.

| build | resolution | triangles | time |
|---|---|---|---|
| native release (macOS) | 192 | 575,232 | 0.46 s |
| static release (aarch64) | 192 | 575,232 | 0.62 s |
| static `small` (aarch64) | 192 | 575,232 | 0.80 s |
| native release (macOS) | 512 | 4,083,852 | 3.97 s |

The Rust run reproduces the Python dense report exactly (same triangle count,
2 components, 0 boundary, 0 non-manifold); geometry agrees to ~1e-5.

Size/speed trade-off: `release` is ~80–100 KB larger than `small` but ~25%
faster. Pick `small` only if the last few dozen KB matter.

## Features

| feature | default | effect |
|---|---|---|
| `parallel` | on | rayon multi-core execution |
| `fs` | on | file I/O + the `splat-mesh` CLI |
| — | — | disable both for wasm / in-memory builds |

## Not included

- **Adaptive engine.** `src/splatmesh/adaptive/adaptive.cpp` is the separate,
  faster Cloud/Blender production path and stays in C++.
- **GPU backend.** CPU only by design; a future optional `wgpu` backend could
  slot in behind the same stage APIs.
- **PyO3 bindings.** The crate is a standalone library + CLI; a thin PyO3 layer
  can expose it to the Python package if desired.
