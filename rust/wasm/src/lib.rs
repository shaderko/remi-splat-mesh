//! wasm-bindgen wrapper around the splatmesh CPU core.
//!
//! Build with:
//! ```text
//! cargo build -p splatmesh-wasm --target wasm32-unknown-unknown --profile small
//! ```
//! Then generate JS glue with `wasm-bindgen --target web <wasm file>`.
//!
//! The wrapper takes a `.npz` byte array in memory and returns `.ply` bytes, so
//! it needs no filesystem and runs single-threaded (rayon is disabled).

use wasm_bindgen::prelude::*;

use splatmesh::{extract_mesh_npz_bytes, save_mesh_ply_bytes, ExtractConfig};

#[wasm_bindgen]
pub fn version() -> String {
    splatmesh::VERSION.to_string()
}

fn config(
    resolution: usize,
    level: f64,
    size_normalize: bool,
    min_component_faces: usize,
    taubin_iterations: usize,
) -> ExtractConfig {
    ExtractConfig {
        resolution,
        level,
        size_normalize,
        min_component_faces,
        taubin_iterations,
        ..ExtractConfig::default()
    }
}

/// Convert `.npz` splat bytes to binary `.ply` mesh bytes.
#[wasm_bindgen]
pub fn reconstruct_ply(
    npz: &[u8],
    resolution: usize,
    level: f64,
    size_normalize: bool,
    min_component_faces: usize,
    taubin_iterations: usize,
) -> Result<Vec<u8>, JsError> {
    let config = config(
        resolution,
        level,
        size_normalize,
        min_component_faces,
        taubin_iterations,
    );
    let result = extract_mesh_npz_bytes(npz, &config).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(save_mesh_ply_bytes(&result.mesh))
}

/// Convert splats to PLY with optional mesh reduction before smoothing.
#[wasm_bindgen]
pub fn reconstruct_ply_with_vertex_budget(
    splats: &[u8],
    resolution: usize,
    level: f64,
    size_normalize: bool,
    min_component_faces: usize,
    taubin_iterations: usize,
    target_vertices: usize,
) -> Result<Vec<u8>, JsError> {
    let mut config = config(
        resolution,
        level,
        size_normalize,
        min_component_faces,
        taubin_iterations,
    );
    config.target_vertices = target_vertices;
    let result =
        extract_mesh_npz_bytes(splats, &config).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(save_mesh_ply_bytes(&result.mesh))
}

/// Convert `.npz` splat bytes and return the report as JSON.
#[wasm_bindgen]
pub fn reconstruct_report_json(
    npz: &[u8],
    resolution: usize,
    level: f64,
    size_normalize: bool,
    min_component_faces: usize,
    taubin_iterations: usize,
) -> Result<String, JsError> {
    let config = config(
        resolution,
        level,
        size_normalize,
        min_component_faces,
        taubin_iterations,
    );
    let result = extract_mesh_npz_bytes(npz, &config).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(result.report.to_json())
}
