//! Public conversion API.

#[cfg(feature = "fs")]
use std::path::Path;

use crate::error::{Error, Result};
use crate::field::build_opacity_field;
#[cfg(feature = "fs")]
use crate::io::{load_splats, save_mesh_ply};
use crate::io::{load_splats_bytes, save_mesh_ply_bytes};
use crate::marching_cubes::marching_cubes;
use crate::meshing::{drop_small_components, taubin_smooth_pinned};
use crate::simplify::reduce;
use crate::topology::topology_and_pins;
use crate::types::{ExtractConfig, ExtractReport, ExtractResult, Splats};

/// Extract a triangle mesh from Gaussian splats.
///
/// Accumulates each splat's Gaussian density into a voxel field, takes the
/// iso-surface at `config.level`, drops components below the face threshold,
/// optionally reduces to a vertex budget, then Taubin-smooths.
pub fn extract_mesh(
    splats: &Splats,
    config: &ExtractConfig,
    progress: Option<&(dyn Fn(f64) + Sync)>,
) -> Result<ExtractResult> {
    config.validate()?;
    if splats.is_empty() {
        return Err(Error::invalid("cannot extract from an empty splat set"));
    }

    let field_result = build_opacity_field(splats, config, progress)?;
    let low = field_result.low;
    let voxel = field_result.voxel;
    let raw = marching_cubes(
        &field_result.field,
        field_result.dims,
        config.level as f32,
        low,
        voxel,
    );
    let raw_triangles = raw.faces.len();
    let raw_vertices = raw.vertices.len();
    drop(field_result);

    let (mut mesh, components_before) = drop_small_components(raw, config.min_component_faces);
    let vertices_before_reduction = mesh.vertices.len();
    let pitch = voxel.into_iter().fold(0.0_f64, f64::max);
    reduce(&mut mesh, config.target_vertices, low, pitch);
    let compact = config.target_vertices > 0;
    let (stats, pins) = topology_and_pins(&mesh, compact && config.taubin_iterations > 0);
    let (lambda, mu) = if compact { (0.35, -0.37) } else { (0.5, -0.53) };
    let mesh = taubin_smooth_pinned(mesh, config.taubin_iterations, lambda, mu, &pins);

    let bounds_max = [
        low[0] + voxel[0] * config.resolution as f64,
        low[1] + voxel[1] * config.resolution as f64,
        low[2] + voxel[2] * config.resolution as f64,
    ];

    let report = ExtractReport {
        splats: splats.len(),
        resolution: config.resolution,
        level: config.level,
        grid_shape: [config.resolution; 3],
        voxel_size: voxel,
        raw_vertices,
        vertices_before_reduction,
        vertices: mesh.vertices.len(),
        target_vertices: config.target_vertices,
        vertex_budget_met: !compact || mesh.vertices.len() <= config.target_vertices,
        raw_triangles,
        triangles: stats.triangles,
        components_before,
        components: stats.components,
        boundary_edges: stats.boundary_edges,
        nonmanifold_edges: stats.nonmanifold_edges,
        removed_faces: raw_triangles - mesh.faces.len(),
        bounds_min: low,
        bounds_max,
    };

    Ok(ExtractResult { mesh, report })
}

/// Convenience: `.npz` bytes in, mesh result out. No file system required.
pub fn extract_mesh_npz_bytes(data: &[u8], config: &ExtractConfig) -> Result<ExtractResult> {
    let splats = load_splats_bytes(data)?;
    extract_mesh(&splats, config, None)
}

/// Convenience: `.npz` bytes in, `.ply` bytes out. No file system required.
pub fn extract_ply_npz_bytes(
    data: &[u8],
    config: &ExtractConfig,
) -> Result<(Vec<u8>, ExtractReport)> {
    let result = extract_mesh_npz_bytes(data, config)?;
    Ok((save_mesh_ply_bytes(&result.mesh), result.report))
}

/// Convenience wrapper: `.npz` splats in, `.ply` mesh out.
#[cfg(feature = "fs")]
pub fn extract_mesh_file(
    input: &Path,
    output: &Path,
    config: &ExtractConfig,
    progress: Option<&(dyn Fn(f64) + Sync)>,
) -> Result<ExtractResult> {
    let splats = load_splats(input)?;
    let result = extract_mesh(&splats, config, progress)?;
    save_mesh_ply(&result.mesh, output)?;
    Ok(result)
}
