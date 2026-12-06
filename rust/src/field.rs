//! Accumulated opacity field on a dense voxel grid.
//!
//! Each splat's anisotropic Gaussian is written into a dense grid. The grid is
//! processed in disjoint Z-slabs so accumulation scales across cores without
//! atomics: every slab is owned by exactly one worker and no two slabs write to
//! the same voxel.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{Error, Result};
use crate::parallel;
use crate::types::{ExtractConfig, Splats};

/// The dense field plus the geometry needed to map voxels back to world space.
pub struct FieldResult {
    /// Field values, laid out as `index = (z * ny + y) * nx + x`.
    pub field: Vec<f32>,
    pub dims: [usize; 3],
    pub low: [f64; 3],
    pub voxel: [f64; 3],
}

/// Per-splat preprocessed kernel used by the hot accumulation loop.
struct Kernel {
    center: [f32; 3],
    /// `m[i * 3 + j] = R[i][j] / scale[j]` so `local = delta * m`.
    m: [f32; 9],
    opacity: f32,
    /// Inclusive voxel bounds of the support box.
    lo: [u32; 3],
    hi: [u32; 3],
    /// Squared Mahalanobis distance at which the contribution drops to the
    /// density cutoff. Voxels beyond it are skipped before evaluating `exp`.
    max_maha: f32,
}

fn bounds_for(splats: &Splats, padding: f64) -> ([f64; 3], [f64; 3]) {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for p in &splats.positions {
        for axis in 0..3 {
            low[axis] = low[axis].min(p[axis]);
            high[axis] = high[axis].max(p[axis]);
        }
    }
    for axis in 0..3 {
        let pad = (high[axis] - low[axis]) * padding;
        low[axis] -= pad;
        high[axis] += pad;
    }
    (low, high)
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    // Work on a copy: partitioning would otherwise reorder the caller's vector,
    // which is used per-splat immediately afterwards.
    let mut sorted = values.to_vec();
    let n = sorted.len();
    let mid = n / 2;
    sorted.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        sorted[mid]
    } else {
        let lower = sorted[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lower + sorted[mid])
    }
}

/// WXYZ unit quaternion to row-major 3x3 rotation matrix.
fn rotation_matrix(q: [f64; 4]) -> [f64; 9] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

/// Accumulate every splat's Gaussian density into a dense grid.
pub fn build_opacity_field(
    splats: &Splats,
    config: &ExtractConfig,
    progress: Option<&(dyn Fn(f64) + Sync)>,
) -> Result<FieldResult> {
    let (low, high) = match &config.bounds {
        Some((low, high)) => {
            for axis in 0..3 {
                if high[axis] <= low[axis] {
                    return Err(Error::invalid(
                        "bounds must be two 3-vectors with high > low",
                    ));
                }
            }
            (*low, *high)
        }
        None => bounds_for(splats, config.padding),
    };

    let size = config.resolution;
    let voxel = [
        (high[0] - low[0]) / size as f64,
        (high[1] - low[1]) / size as f64,
        (high[2] - low[2]) / size as f64,
    ];
    if voxel.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
        return Err(Error::invalid(
            "bounds must have positive extent on every axis",
        ));
    }

    let dims = [size, size, size];
    let voxels = size
        .checked_mul(size)
        .and_then(|v| v.checked_mul(size))
        .ok_or_else(|| Error::invalid("resolution^3 overflows usize"))?;

    let min_sigma = config.min_splat_sigma_voxels * voxel[0].min(voxel[1]).min(voxel[2]);
    let voxel_f32 = [voxel[0] as f32, voxel[1] as f32, voxel[2] as f32];
    let low_f32 = [low[0] as f32, low[1] as f32, low[2] as f32];

    // --- preprocess splats into accumulation kernels -----------------------
    let mut scales = Vec::with_capacity(splats.len());
    for s in &splats.scales {
        scales.push([
            s[0].max(min_sigma),
            s[1].max(min_sigma),
            s[2].max(min_sigma),
        ]);
    }

    let mut opacities: Vec<f64> = splats.opacities.clone();
    if config.size_normalize {
        let tangential: Vec<f64> = scales
            .iter()
            .map(|s| (s[0] * s[1]).max(1e-12).sqrt())
            .collect();
        let reference = median(&tangential);
        for (opacity, t) in opacities.iter_mut().zip(tangential.iter()) {
            *opacity *= reference / (*t).max(1e-12);
        }
    }

    let cutoff = config.density_cutoff;
    let mut kernels: Vec<Kernel> = Vec::with_capacity(splats.len());
    for i in 0..splats.len() {
        let opacity = opacities[i];
        // contribution = opacity * exp(-0.5 * maha) > cutoff.
        let max_maha = if opacity > cutoff && cutoff > 0.0 {
            -2.0 * (cutoff / opacity).ln()
        } else if cutoff <= 0.0 {
            f64::INFINITY
        } else {
            // Never reaches the cutoff; the splat cannot influence the field.
            continue;
        };
        if max_maha <= 0.0 {
            continue;
        }

        let r = rotation_matrix(splats.rotations[i]);
        let s = scales[i];

        // variance[axis] = sum_j R[axis][j]^2 * scale[j]^2
        let mut radius = [1i64; 3];
        for axis in 0..3 {
            let mut variance = 0.0;
            for j in 0..3 {
                let rij = r[axis * 3 + j];
                variance += rij * rij * s[j] * s[j];
            }
            let extent = config.support_sigma * variance.max(0.0).sqrt() / voxel[axis];
            let r_i = extent.ceil() as i64;
            radius[axis] = r_i.clamp(1, config.max_radius);
        }

        let center = splats.positions[i];
        let mut lo = [0u32; 3];
        let mut hi = [0u32; 3];
        for axis in 0..3 {
            let base = ((center[axis] - low[axis]) / voxel[axis]).floor() as i64;
            let base = base.clamp(0, size as i64 - 1);
            let a = (base - radius[axis]).clamp(0, size as i64 - 1);
            let b = (base + radius[axis]).clamp(0, size as i64 - 1);
            lo[axis] = a as u32;
            hi[axis] = b as u32;
        }

        // m[i*3+j] = R[i][j] / scale[j]
        let mut m = [0f32; 9];
        for ii in 0..3 {
            for j in 0..3 {
                m[ii * 3 + j] = (r[ii * 3 + j] / s[j]) as f32;
            }
        }

        kernels.push(Kernel {
            center: [center[0] as f32, center[1] as f32, center[2] as f32],
            m,
            opacity: opacity as f32,
            lo,
            hi,
            max_maha: max_maha as f32,
        });
    }

    // --- accumulation ------------------------------------------------------
    let mut field = vec![0f32; voxels];
    if kernels.is_empty() {
        if let Some(cb) = progress {
            cb(1.0);
        }
        return Ok(FieldResult {
            field,
            dims,
            low,
            voxel,
        });
    }

    let threads = parallel::num_threads().max(1);
    // Keep slabs at least as deep as the largest support box so a splat lands in
    // only one or two slabs; use more slabs than threads for load balance.
    let min_depth = (2 * config.max_radius + 1) as usize;
    let target = size.div_ceil(2 * threads);
    let depth = min_depth.max(target).clamp(1, size);
    let slabs = size.div_ceil(depth);

    // Bin each kernel into the Z-slabs its support box overlaps. The same
    // kernel may appear in several slabs, which is required for seam-free
    // accumulation.
    let mut per_slab: Vec<Vec<u32>> = vec![Vec::new(); slabs];
    for (i, k) in kernels.iter().enumerate() {
        let first = k.lo[2] as usize / depth;
        let last = k.hi[2] as usize / depth;
        for list in &mut per_slab[first..=last] {
            list.push(i as u32);
        }
    }

    let words_per_z = size * size;
    let done = AtomicUsize::new(0);
    parallel::for_each_chunk_mut(&mut field, words_per_z * depth, |slab, chunk| {
        let z0 = slab * depth;
        let z_count = chunk.len() / words_per_z;
        let z1 = z0 + z_count; // exclusive

        for &idx in &per_slab[slab] {
            let k = &kernels[idx as usize];
            accumulate(chunk, z0, z1, k, low_f32, voxel_f32, size, cutoff as f32);
        }

        let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(cb) = progress {
            cb(finished as f64 / slabs as f64);
        }
    });

    if let Some(cb) = progress {
        cb(1.0);
    }

    Ok(FieldResult {
        field,
        dims,
        low,
        voxel,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate(
    chunk: &mut [f32],
    z0: usize,
    z1: usize,
    k: &Kernel,
    low: [f32; 3],
    voxel: [f32; 3],
    size: usize,
    cutoff: f32,
) {
    let zlo = (k.lo[2] as usize).max(z0);
    let zhi = (k.hi[2] as usize).min(z1 - 1);
    let xlo = k.lo[0] as usize;
    let xhi = k.hi[0] as usize;
    let ylo = k.lo[1] as usize;
    let yhi = k.hi[1] as usize;

    let [cx, cy, cz] = k.center;
    let m = &k.m;
    let max_maha = k.max_maha;
    let opacity = k.opacity;
    let [vx, vy, vz] = voxel;
    let [lx, ly, lz] = low;

    for z in zlo..=zhi {
        let dz = (lz + (z as f32 + 0.5) * vz) - cz;
        let plane = (z - z0) * size * size;
        for y in ylo..=yhi {
            let dy = (ly + (y as f32 + 0.5) * vy) - cy;
            let row = plane + y * size;
            for x in xlo..=xhi {
                let dx = (lx + (x as f32 + 0.5) * vx) - cx;

                let local0 = dx * m[0] + dy * m[3] + dz * m[6];
                let local1 = dx * m[1] + dy * m[4] + dz * m[7];
                let local2 = dx * m[2] + dy * m[5] + dz * m[8];
                let maha = local0 * local0 + local1 * local1 + local2 * local2;
                if maha > max_maha {
                    continue;
                }
                let contribution = opacity * (-0.5 * maha).exp();
                if contribution > cutoff {
                    chunk[row + x] += contribution;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{build_opacity_field, median};
    use crate::types::{ExtractConfig, Splats};

    #[test]
    fn median_does_not_reorder_the_input() {
        let values = [3.0, 1.0, 4.0, 1.5, 2.0];
        let original = values;
        assert!((median(&values) - 2.0).abs() < 1e-12);
        assert_eq!(values, original);

        let even = [4.0, 1.0, 3.0, 2.0];
        assert!((median(&even) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn size_normalization_uses_each_splats_own_scale() {
        let splats = Splats::new(
            vec![[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]],
            vec![[0.05, 0.05, 0.05], [0.2, 0.2, 0.2]],
            vec![[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            vec![1.0, 1.0],
            None,
        )
        .unwrap();
        let config = ExtractConfig {
            resolution: 64,
            size_normalize: true,
            min_splat_sigma_voxels: 0.0,
            density_cutoff: 1e-12,
            bounds: Some(([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
            ..ExtractConfig::default()
        };
        let field = build_opacity_field(&splats, &config, None).unwrap().field;
        let index = |x: usize, y: usize, z: usize| (z * 64 + y) * 64 + x;
        let small = field[index(16, 32, 32)];
        let large = field[index(48, 32, 32)];
        // reference = median(0.05, 0.2) = 0.125, so the factors are 2.5 and 0.625.
        assert!((small - 2.159).abs() < 0.05, "small={small}");
        assert!((large - 0.619).abs() < 0.03, "large={large}");
        assert!(
            small > large * 2.0,
            "normalization factors look swapped: small={small} large={large}"
        );
    }
}
