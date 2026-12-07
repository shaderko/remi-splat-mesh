//! Public data types shared by the CPU pipeline.

use crate::error::{Error, Result};

/// Activated Gaussian splat parameters.
///
/// `rotations` are unit quaternions in **WXYZ** order. They are normalised on
/// construction, so slightly unnormalised input is tolerated.
#[derive(Clone, Debug)]
pub struct Splats {
    pub positions: Vec<[f64; 3]>,
    pub scales: Vec<[f64; 3]>,
    pub rotations: Vec<[f64; 4]>,
    pub opacities: Vec<f64>,
    pub colors: Option<Vec<[f64; 3]>>,
}

impl Splats {
    /// Validate and normalise splat parameters.
    pub fn new(
        positions: Vec<[f64; 3]>,
        scales: Vec<[f64; 3]>,
        mut rotations: Vec<[f64; 4]>,
        opacities: Vec<f64>,
        colors: Option<Vec<[f64; 3]>>,
    ) -> Result<Self> {
        let count = positions.len();
        if scales.len() != count {
            return Err(Error::invalid("scales must have shape (N, 3)"));
        }
        if rotations.len() != count {
            return Err(Error::invalid(
                "rotations must have shape (N, 4) in WXYZ order",
            ));
        }
        if opacities.len() != count {
            return Err(Error::invalid("opacities must have shape (N,)"));
        }
        if let Some(colors) = &colors {
            if colors.len() != count {
                return Err(Error::invalid("colors must have shape (N, 3)"));
            }
        }

        for (i, p) in positions.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(Error::invalid(format!("positions[{i}] is not finite")));
            }
        }
        for (i, s) in scales.iter().enumerate() {
            if !s.iter().all(|v| v.is_finite()) {
                return Err(Error::invalid(format!("scales[{i}] is not finite")));
            }
            if s.iter().any(|&v| v <= 0.0) {
                return Err(Error::invalid("scales must be strictly positive"));
            }
        }
        for (i, q) in rotations.iter().enumerate() {
            if !q.iter().all(|v| v.is_finite()) {
                return Err(Error::invalid(format!("rotations[{i}] is not finite")));
            }
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            if norm < 1e-8 {
                return Err(Error::invalid("rotations must be non-zero quaternions"));
            }
        }
        if opacities.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("opacities must be finite"));
        }

        // Normalise in place now that we know every quaternion is usable.
        for q in &mut rotations {
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            let inv = 1.0 / norm;
            q[0] *= inv;
            q[1] *= inv;
            q[2] *= inv;
            q[3] *= inv;
        }

        Ok(Self {
            positions,
            scales,
            rotations,
            opacities,
            colors,
        })
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// Conversion settings. Defaults reproduce the validated ship/extraction recipe.
#[derive(Clone, Debug)]
pub struct ExtractConfig {
    pub resolution: usize,
    pub level: f64,
    pub size_normalize: bool,
    pub density_cutoff: f64,
    pub min_splat_sigma_voxels: f64,
    pub support_sigma: f64,
    pub max_radius: i64,
    pub min_component_faces: usize,
    pub taubin_iterations: usize,
    /// Best-effort vertex budget. Zero disables mesh reduction.
    pub target_vertices: usize,
    pub padding: f64,
    pub bounds: Option<([f64; 3], [f64; 3])>,
}

impl Default for ExtractConfig {
    fn default() -> Self {
        Self {
            resolution: 512,
            level: 0.05,
            size_normalize: true,
            density_cutoff: 1e-4,
            min_splat_sigma_voxels: 0.4,
            support_sigma: 3.0,
            max_radius: 16,
            min_component_faces: 500,
            taubin_iterations: 6,
            target_vertices: 0,
            padding: 0.05,
            bounds: None,
        }
    }
}

impl ExtractConfig {
    /// Compact extraction preset used by the CLI and offline demo.
    pub fn compact() -> Self {
        Self {
            resolution: 256,
            taubin_iterations: 2,
            target_vertices: 150_000,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.resolution < 16 {
            return Err(Error::invalid("resolution must be >= 16"));
        }
        if !(0.0 < self.level && self.level < 1.0) {
            return Err(Error::invalid("level must be in (0, 1)"));
        }
        if self.target_vertices != 0 && self.target_vertices < 3 {
            return Err(Error::invalid("target_vertices must be 0 (off) or >= 3"));
        }
        if self.max_radius < 1 {
            return Err(Error::invalid("max_radius must be >= 1"));
        }
        if self.min_splat_sigma_voxels < 0.0 || !self.min_splat_sigma_voxels.is_finite() {
            return Err(Error::invalid(
                "min_splat_sigma_voxels must be finite and >= 0",
            ));
        }
        if self.support_sigma < 0.0 || !self.support_sigma.is_finite() {
            return Err(Error::invalid("support_sigma must be finite and >= 0"));
        }
        if self.padding < 0.0 || !self.padding.is_finite() {
            return Err(Error::invalid("padding must be finite and >= 0"));
        }
        // Edge ids are packed into u32 as 3 * voxel_count.
        let voxels = (self.resolution as u64)
            .checked_mul(self.resolution as u64)
            .and_then(|v| v.checked_mul(self.resolution as u64))
            .ok_or_else(|| Error::invalid("resolution^3 overflows"))?;
        if voxels.saturating_mul(3) > u32::MAX as u64 {
            return Err(Error::invalid(
                "resolution is too large; edge ids would overflow u32",
            ));
        }
        if let Some((low, high)) = &self.bounds {
            if !low.iter().all(|v| v.is_finite()) || !high.iter().all(|v| v.is_finite()) {
                return Err(Error::invalid("bounds must be finite"));
            }
            for axis in 0..3 {
                if high[axis] <= low[axis] {
                    return Err(Error::invalid(
                        "bounds must be two 3-vectors with high > low",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Triangle mesh. Vertices are world-space f64; faces index `vertices`.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
}

impl Mesh {
    pub fn triangles(&self) -> usize {
        self.faces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct ExtractReport {
    pub splats: usize,
    pub resolution: usize,
    pub level: f64,
    pub grid_shape: [usize; 3],
    pub voxel_size: [f64; 3],
    pub raw_vertices: usize,
    pub vertices_before_reduction: usize,
    pub vertices: usize,
    pub target_vertices: usize,
    pub vertex_budget_met: bool,
    pub raw_triangles: usize,
    pub triangles: usize,
    pub components_before: usize,
    pub components: usize,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
    pub removed_faces: usize,
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
}

impl ExtractReport {
    /// Minimal JSON encoding (no serde dependency).
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"splats\": {},\n",
                "  \"resolution\": {},\n",
                "  \"level\": {},\n",
                "  \"grid_shape\": [{}, {}, {}],\n",
                "  \"voxel_size\": [{:.17e}, {:.17e}, {:.17e}],\n",
                "  \"raw_vertices\": {},\n",
                "  \"vertices_before_reduction\": {},\n",
                "  \"vertices\": {},\n",
                "  \"target_vertices\": {},\n",
                "  \"vertex_budget_met\": {},\n",
                "  \"raw_triangles\": {},\n",
                "  \"triangles\": {},\n",
                "  \"components_before\": {},\n",
                "  \"components\": {},\n",
                "  \"boundary_edges\": {},\n",
                "  \"nonmanifold_edges\": {},\n",
                "  \"removed_faces\": {},\n",
                "  \"bounds_min\": [{:.17e}, {:.17e}, {:.17e}],\n",
                "  \"bounds_max\": [{:.17e}, {:.17e}, {:.17e}]\n",
                "}}"
            ),
            self.splats,
            self.resolution,
            self.level,
            self.grid_shape[0],
            self.grid_shape[1],
            self.grid_shape[2],
            self.voxel_size[0],
            self.voxel_size[1],
            self.voxel_size[2],
            self.raw_vertices,
            self.vertices_before_reduction,
            self.vertices,
            self.target_vertices,
            self.vertex_budget_met,
            self.raw_triangles,
            self.triangles,
            self.components_before,
            self.components,
            self.boundary_edges,
            self.nonmanifold_edges,
            self.removed_faces,
            self.bounds_min[0],
            self.bounds_min[1],
            self.bounds_min[2],
            self.bounds_max[0],
            self.bounds_max[1],
            self.bounds_max[2],
        )
    }
}

#[derive(Clone, Debug)]
pub struct ExtractResult {
    pub mesh: Mesh,
    pub report: ExtractReport,
}
