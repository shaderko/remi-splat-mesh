"""Command line entry point."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import extract_mesh_file
from .types import ExtractConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="splat-mesh",
        description="Convert Gaussian splats (.npz or Remi .splat) to a triangle mesh (.ply).")
    parser.add_argument("input", type=Path, help="splats .npz or Remi .splat (REMIGAUS)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output .ply")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--level", type=float, default=0.05)
    parser.add_argument("--no-size-normalize", action="store_true")
    parser.add_argument("--min-component-faces", type=int, default=500)
    parser.add_argument("--taubin", type=int, default=6)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    config = ExtractConfig(resolution=args.resolution, level=args.level,
                           size_normalize=not args.no_size_normalize,
                           min_component_faces=args.min_component_faces,
                           taubin_iterations=args.taubin)
    result = extract_mesh_file(args.input, args.output, config)
    if args.json:
        print(json.dumps(result.report.as_dict(), indent=2))
    else:
        report = result.report
        print(f"{report.triangles:,} triangles, {report.components} components, "
              f"{report.boundary_edges} boundary, {report.nonmanifold_edges} non-manifold "
              f"-> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
