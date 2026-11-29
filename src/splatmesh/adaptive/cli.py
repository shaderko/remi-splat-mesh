"""Command line entry point for the adaptive mesher."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..io import load_splats, save_mesh_ply
from .backend import AdaptiveConfig, reconstruct


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="splat-mesh-adaptive", description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    args = parser.parse_args(argv)
    if args.resolution > 512:
        parser.error("adaptive reconstruction supports resolutions up to 512")
    mesh, _, _ = reconstruct(load_splats(args.input), AdaptiveConfig(resolution=args.resolution))
    if not len(mesh.faces):
        raise ValueError("Adaptive mesher produced no surface")
    save_mesh_ply(mesh, args.output)
    return 0
