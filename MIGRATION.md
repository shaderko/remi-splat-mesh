# 0.2.0 — adaptive mesher ownership

Before 0.2.0 the native adaptive mesher lived in
`remi-cloud/services/gaussian-to-mesh/remi_adaptive` and was copied into the
Blender add-on by a script. Both consumers were thin wrappers around a private
snapshot. Starting with 0.2.0 the implementation lives only in this repository:

```text
src/splatmesh/adaptive/
```

## Consumers

### Blender add-on

- Pin `remi-splat-mesh==0.2.0` in `integrations/splat_mesh/requirements-splatmesh.txt`.
- Import `from splatmesh.adaptive import AdaptiveConfig, ThresholdConfig, reconstruct`.
- Do not add `remi_adaptive` to the add-on archive, `scripts/release.py`, or the
  native build target.
- The add-on worker remains responsible only for request/status/report mapping
  and Remi input-format decoding.

### Cloud `services/gaussian-to-mesh`

- Install `remi-splat-mesh==0.2.0` from a platform wheel.
- Remove `services/gaussian-to-mesh/remi_adaptive`.
- Run `python -m splatmesh.adaptive ...`.
- Keep `run.py` as the Cloud adapter: REMIGAUS/NPZ conversion, wire compression,
  progress/status and the 100 MiB resolution fallback.
- Remove `remi_adaptive` from `build-reconstruction-snapshot.ts`.

### Legacy

The legacy Modly density/Surface Nets mesher in
`services/optimize-worker/splat/vendor/splat_mesh.py` is removed. The legacy
optimize worker keeps only existing mesh jobs. Splat reconstruction is now
Create Mesh → `splatmesh.adaptive`, or Cloud `gaussian-to-mesh`.

## Release order

1. Build and attach the platform wheels to the `v0.2.0` GitHub release:
   - `macosx_11_0_arm64`
   - `manylinux_2_34_x86_64`
   - `win_amd64`
2. Update consumers to the release-wheel URLs (or publish the same wheels to
   PyPI later; no PyPI publisher is configured yet).
3. Deploy the Cloud `gaussian-to-mesh` image and rebuild its Daytona snapshot.
4. Release the add-on that pins 0.2.0.

A source install still works but requires CMake and a C++17 compiler. Cloud and
the add-on should use the platform wheel, never a runtime build.

## Verification

- Core adaptive tests live in `tests/test_adaptive.py` and
  `tests/test_adaptive_support.py` in this repository.
- A platform wheel must contain `splatmesh/adaptive/_native/<library>` and the
  package must import `splatmesh.adaptive`.
- The add-on and Cloud parity check should compare topology counts and quantized
  vertex positions for the same input/config. Native compiler differences can
  produce tiny float variations; the stored reference triangle/vertex counts and
  bounds must match.
