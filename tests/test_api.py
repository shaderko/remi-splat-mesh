import numpy as np
import pytest

from splatmesh import ExtractConfig, GaussianSplats, Mesh, extract_mesh
from splatmesh.io import REMIGAUS_MAGIC, load_splats, save_mesh_ply
from splatmesh.topology import topology


def sphere_splats(count: int = 4000, radius: float = 0.35, sigma: float = 0.012,
                  seed: int = 0) -> GaussianSplats:
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    positions = direction * radius
    quaternions = rng.normal(size=(count, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    scales = np.full((count, 3), sigma)
    opacities = np.ones(count)
    return GaussianSplats(positions, scales, quaternions, opacities)


def test_sphere_is_closed_and_manifold():
    splats = sphere_splats()
    result = extract_mesh(splats, ExtractConfig(resolution=96, level=0.3,
                                                size_normalize=False,
                                                min_component_faces=50,
                                                taubin_iterations=4))
    stats = topology(result.mesh)
    assert stats["components"] == 1, stats
    assert stats["boundary_edges"] == 0, stats
    assert stats["nonmanifold_edges"] == 0, stats
    radius = np.linalg.norm(result.mesh.vertices, axis=1)
    assert abs(float(radius.mean()) - 0.35) < 0.02


def test_report_matches_mesh():
    result = extract_mesh(sphere_splats(1500), ExtractConfig(resolution=64, level=0.3,
                                                            size_normalize=False,
                                                            min_component_faces=20))
    assert result.report.triangles == len(result.mesh.faces)
    assert result.report.components == topology(result.mesh)["components"]
    payload = result.report.as_dict()
    assert payload["resolution"] == 64


def test_validation_errors():
    good_positions = np.zeros((2, 3))
    good_scales = np.ones((2, 3))
    good_rotations = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
    good_opacities = np.ones(2)
    with pytest.raises(ValueError):                      # zero quaternions
        GaussianSplats(good_positions, good_scales, np.zeros((2, 4)), good_opacities)
    with pytest.raises(ValueError):                      # non-positive scales
        GaussianSplats(good_positions, -good_scales, good_rotations, good_opacities)
    with pytest.raises(ValueError):                      # wrong shape
        GaussianSplats(good_positions, np.ones((3, 3)), good_rotations, good_opacities)
    with pytest.raises(ValueError):
        ExtractConfig(level=0.0)
    with pytest.raises(ValueError):
        Mesh(np.zeros((3, 3)), np.array([[0, 1, 5]]))


def test_unnormalised_quaternions_are_normalised():
    splats = GaussianSplats(np.zeros((1, 3)), np.ones((1, 3)),
                            np.array([[2.0, 0.0, 0.0, 0.0]]), np.ones(1))
    assert np.allclose(np.linalg.norm(splats.rotations, axis=1), 1.0)


def test_remigaus_splat_loads(tmp_path):
    import struct

    splats = sphere_splats(20, seed=5)
    values = np.column_stack([
        splats.positions,
        splats.scales,
        splats.rotations,
        splats.opacities,
        np.zeros((len(splats), 3)),
    ]).astype("<f4")
    path = tmp_path / "splats.splat"
    path.write_bytes(REMIGAUS_MAGIC + struct.pack("<II", 1, len(splats))
                     + values.tobytes())

    loaded = load_splats(path)
    assert len(loaded) == len(splats)
    assert np.allclose(loaded.positions, splats.positions, atol=1e-6)
    assert np.allclose(loaded.scales, splats.scales, atol=1e-8)
    assert np.allclose(loaded.opacities, splats.opacities, atol=1e-6)
    assert np.allclose(loaded.rotations, splats.rotations, atol=1e-6)

    result = extract_mesh(loaded, ExtractConfig(resolution=64, level=0.3,
                                                size_normalize=False,
                                                min_component_faces=0,
                                                taubin_iterations=0))
    assert result.report.triangles > 0

    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        load_splats(path)


def test_npz_roundtrip(tmp_path):
    splats = sphere_splats(200)
    path = tmp_path / "splats.npz"
    np.savez(path, positions=splats.positions, scales=splats.scales,
             rotations=splats.rotations, opacities=splats.opacities)
    loaded = load_splats(path)
    assert len(loaded) == len(splats)
    assert np.allclose(loaded.positions, splats.positions)


def test_ply_header(tmp_path):
    result = extract_mesh(sphere_splats(1500), ExtractConfig(resolution=64, level=0.3,
                                                            size_normalize=False,
                                                            min_component_faces=20))
    path = tmp_path / "mesh.ply"
    save_mesh_ply(result.mesh, path)
    head = path.read_bytes()[:400].decode("ascii", errors="replace")
    assert head.startswith("ply")
    assert "end_header" in head
    assert path.stat().st_size > 1000

def read_ply(path):
    """Minimal binary PLY reader used to validate what we write."""
    import re
    data = path.read_bytes()
    marker = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:marker].decode("ascii")
    nv = int(re.search(r"element vertex (\d+)", header).group(1))
    nf = int(re.search(r"element face (\d+)", header).group(1))
    vertices = np.frombuffer(data[marker:marker + nv * 12], dtype="<f4").reshape(nv, 3)
    records = np.frombuffer(data[marker + nv * 12:],
                            dtype=np.dtype([("count", "u1"), ("indices", "<i4", (3,))]))
    assert len(records) == nf, (len(records), nf)
    assert (records["count"] == 3).all(), "face count byte must be 3"
    return vertices, records["indices"].astype(np.int64)


def test_ply_roundtrip_parses():
    result = extract_mesh(sphere_splats(1500), ExtractConfig(resolution=64, level=0.3,
                                                            size_normalize=False,
                                                            min_component_faces=20))
    path = tmp_path = __import__("tempfile").mkdtemp()
    from pathlib import Path
    target = Path(tmp_path) / "mesh.ply"
    save_mesh_ply(result.mesh, target)
    vertices, faces = read_ply(target)
    assert len(vertices) == len(result.mesh.vertices)
    assert len(faces) == len(result.mesh.faces)
    assert faces.max() < len(vertices)
    assert np.allclose(vertices, result.mesh.vertices.astype(np.float32), atol=1e-6)
