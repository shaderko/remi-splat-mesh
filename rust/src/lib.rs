//! CPU core for converting 3D Gaussian splats into a triangle mesh.
//!
//! Pipeline: accumulate each splat's anisotropic Gaussian into a dense voxel
//! field, extract the iso-surface with marching cubes, drop small connected
//! components, optionally reduce the mesh, and Taubin-smooth the result.
//! Everything runs on the CPU and is
//! parallelised with `rayon`; there is no CUDA or PyTorch dependency.

pub mod api;
pub mod error;
pub mod field;
pub mod io;
pub mod marching_cubes;
pub mod meshing;
mod npz;
mod parallel;
pub mod remigaus;
mod simplify;
mod tables;
pub mod topology;
pub mod types;

#[cfg(feature = "fs")]
pub use api::extract_mesh_file;
pub use api::{extract_mesh, extract_mesh_npz_bytes, extract_ply_npz_bytes};
pub use error::{Error, Result};
#[cfg(feature = "fs")]
pub use io::{load_splats, save_mesh_ply};
pub use io::{load_splats_bytes, save_mesh_ply_bytes};
pub use topology::{topology, Topology};
pub use types::{ExtractConfig, ExtractReport, ExtractResult, Mesh, Splats};

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
