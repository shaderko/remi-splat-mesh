use std::f64::consts::PI;

use splatmesh::{extract_mesh, load_splats_bytes, topology, ExtractConfig, Splats};

/// Small deterministic PRNG so tests need no extra dependencies.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn sphere_splats(count: usize, radius: f64, sigma: f64, seed: u64) -> Splats {
    let mut rng = Rng::new(seed);
    let mut positions = Vec::with_capacity(count);
    let mut scales = Vec::with_capacity(count);
    let mut rotations = Vec::with_capacity(count);
    let mut opacities = Vec::with_capacity(count);

    for _ in 0..count {
        let mut dir = [rng.normal(), rng.normal(), rng.normal()];
        let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
            .sqrt()
            .max(1e-12);
        for value in &mut dir {
            *value /= norm;
        }
        positions.push([dir[0] * radius, dir[1] * radius, dir[2] * radius]);
        scales.push([sigma, sigma, sigma]);

        let mut q = [rng.normal(), rng.normal(), rng.normal(), rng.normal()];
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
            .sqrt()
            .max(1e-12);
        for value in &mut q {
            *value /= qn;
        }
        rotations.push(q);
        opacities.push(1.0);
    }

    Splats::new(positions, scales, rotations, opacities, None).unwrap()
}

fn sphere_config() -> ExtractConfig {
    ExtractConfig {
        resolution: 96,
        level: 0.3,
        size_normalize: false,
        min_component_faces: 50,
        taubin_iterations: 4,
        ..ExtractConfig::default()
    }
}

#[test]
fn sphere_is_closed_and_manifold() {
    let splats = sphere_splats(4000, 0.35, 0.012, 0);
    let result = extract_mesh(&splats, &sphere_config(), None).unwrap();
    let stats = topology(&result.mesh);

    assert_eq!(stats.components, 1, "stats: {stats:?}");
    assert_eq!(stats.boundary_edges, 0, "stats: {stats:?}");
    assert_eq!(stats.nonmanifold_edges, 0, "stats: {stats:?}");

    let mean_radius: f64 = result
        .mesh
        .vertices
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .sum::<f64>()
        / result.mesh.vertices.len() as f64;
    assert!(
        (mean_radius - 0.35).abs() < 0.03,
        "mean radius {mean_radius}"
    );
}

#[test]
fn report_matches_mesh() {
    let splats = sphere_splats(1500, 0.35, 0.012, 1);
    let config = ExtractConfig {
        resolution: 64,
        level: 0.3,
        size_normalize: false,
        min_component_faces: 20,
        ..ExtractConfig::default()
    };
    let result = extract_mesh(&splats, &config, None).unwrap();
    assert_eq!(result.report.triangles, result.mesh.faces.len());
    assert_eq!(result.report.vertices, result.mesh.vertices.len());
    assert_eq!(
        result.report.vertices_before_reduction,
        result.report.vertices
    );
    assert_eq!(result.report.components, topology(&result.mesh).components);
    assert_eq!(
        result.report.removed_faces,
        result.report.raw_triangles - result.report.triangles
    );
    assert!(result.report.to_json().contains("\"resolution\": 64"));
}

#[test]
fn vertex_budget_reduces_closed_shell_without_adding_defects() {
    let splats = sphere_splats(4000, 0.35, 0.012, 0);
    let original = extract_mesh(&splats, &sphere_config(), None).unwrap();
    let config = ExtractConfig {
        target_vertices: 2400,
        taubin_iterations: 2,
        ..sphere_config()
    };
    let result = extract_mesh(&splats, &config, None).unwrap();
    let report = &result.report;
    assert!(report.vertices_before_reduction > report.vertices);
    assert_eq!(report.vertices, 2400);
    assert!(report.vertex_budget_met);
    assert_eq!(
        (
            report.components,
            report.boundary_edges,
            report.nonmanifold_edges
        ),
        (1, 0, 0)
    );
    // The splatted shell has small handles; compare its Euler characteristic
    // with the untouched extraction rather than assuming a sphere topology.
    assert_eq!(
        2 * original.report.vertices - 2 * report.vertices,
        original.report.triangles - report.triangles,
    );
}

#[test]
fn validation_errors() {
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let scales = vec![[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
    let rotations = vec![[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
    let opacities = vec![1.0, 1.0];

    assert!(
        Splats::new(
            positions.clone(),
            scales.clone(),
            vec![[0.0; 4], [0.0; 4]],
            opacities.clone(),
            None
        )
        .is_err(),
        "zero quaternions must be rejected"
    );

    let mut bad_scales = scales.clone();
    bad_scales[0][0] = -1.0;
    assert!(
        Splats::new(
            positions.clone(),
            bad_scales,
            rotations.clone(),
            opacities.clone(),
            None
        )
        .is_err(),
        "non-positive scales must be rejected"
    );

    assert!(Splats::new(
        positions,
        vec![[1.0, 1.0, 1.0]], // wrong length
        rotations,
        opacities,
        None
    )
    .is_err());

    // Comment: ExtractConfig only validates at pipeline entry, but the level
    // check is easy to trigger directly.
    let bad = ExtractConfig {
        level: 0.0,
        ..ExtractConfig::default()
    };
    let splats = sphere_splats(2, 0.1, 0.01, 2);
    assert!(extract_mesh(&splats, &bad, None).is_err());
}

#[test]
fn unnormalised_quaternions_are_normalised() {
    let splats = Splats::new(
        vec![[0.0, 0.0, 0.0]],
        vec![[1.0, 1.0, 1.0]],
        vec![[2.0, 0.0, 0.0, 0.0]],
        vec![1.0],
        None,
    )
    .unwrap();
    let norm = (splats.rotations[0][0].powi(2)
        + splats.rotations[0][1].powi(2)
        + splats.rotations[0][2].powi(2)
        + splats.rotations[0][3].powi(2))
    .sqrt();
    assert!((norm - 1.0).abs() < 1e-12);
}

#[test]
fn remigaus_roundtrip_and_validation() {
    let splats = sphere_splats(200, 0.35, 0.012, 4);
    let bytes = splatmesh::remigaus::write_remigaus(&splats);
    assert!(splatmesh::remigaus::is_remigaus(&bytes));

    let loaded = load_splats_bytes(&bytes).unwrap();
    assert_eq!(loaded.len(), splats.len());
    for i in 0..splats.len() {
        for axis in 0..3 {
            assert!((loaded.positions[i][axis] - splats.positions[i][axis]).abs() < 1e-6);
            assert!((loaded.scales[i][axis] - splats.scales[i][axis]).abs() < 1e-8);
        }
        assert!((loaded.opacities[i] - splats.opacities[i]).abs() < 1e-6);
        let dot: f64 = (0..4)
            .map(|k| loaded.rotations[i][k] * splats.rotations[i][k])
            .sum();
        assert!((dot.abs() - 1.0).abs() < 1e-5);
    }

    let config = ExtractConfig {
        resolution: 64,
        level: 0.3,
        size_normalize: false,
        min_component_faces: 20,
        ..ExtractConfig::default()
    };
    let result = extract_mesh(&loaded, &config, None).unwrap();
    assert!(result.report.triangles > 0);

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(load_splats_bytes(&bad_magic).is_err());
    assert!(load_splats_bytes(&bytes[..bytes.len() - 1]).is_err());
}

#[test]
fn single_splat_field_has_a_surface() {
    let splats = Splats::new(
        vec![[0.0, 0.0, 0.0]],
        vec![[0.15, 0.15, 0.15]],
        vec![[1.0, 0.0, 0.0, 0.0]],
        vec![1.0],
        None,
    )
    .unwrap();
    let config = ExtractConfig {
        resolution: 32,
        level: 0.1,
        size_normalize: false,
        min_component_faces: 0,
        taubin_iterations: 0,
        bounds: Some(([-0.4, -0.4, -0.4], [0.4, 0.4, 0.4])),
        ..ExtractConfig::default()
    };
    let result = extract_mesh(&splats, &config, None).unwrap();
    assert!(result.report.triangles > 0, "expected a shell");
    assert_eq!(result.report.boundary_edges, 0);
}
