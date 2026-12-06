//! Marching cubes over a dense regular grid, parallel across Z-slabs.
//!
//! The algorithm runs in two passes:
//!
//! 1. Every cell independently emits triangles as triples of **global edge
//!    ids**. Cells never share mutable state, so this pass is embarrassingly
//!    parallel.
//! 2. The unique edge ids are sorted, each becomes exactly one vertex, and the
//!    faces are remapped. This guarantees globally shared vertices (no seams)
//!    and is itself parallel.
//!
//! A global edge id is `3 * anchor_point + axis`, where the anchor is the
//! lower-coordinate endpoint of the edge. This makes the id of a physical grid
//! edge identical no matter which neighbouring cell emitted it.

use crate::parallel;
use crate::tables::{EDGE_TABLE, TRI_TABLE};
use crate::types::Mesh;

/// Extract the iso-surface of `field` at `level`.
///
/// `field` is laid out as `(z * ny + y) * nx + x`. Vertices are returned in
/// world space using `low + index * voxel`.
pub fn marching_cubes(
    field: &[f32],
    dims: [usize; 3],
    level: f32,
    low: [f64; 3],
    voxel: [f64; 3],
) -> Mesh {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 2 {
        return Mesh::default();
    }
    let plane = nx * ny;

    // --- pass 1: emit faces as global edge ids -----------------------------
    let per_slab: Vec<Vec<[u32; 3]>> = parallel::map_range(0..nz - 1, |z| {
        let mut out: Vec<[u32; 3]> = Vec::new();
        let row0 = z * plane;
        let row1 = (z + 1) * plane;
        for y in 0..ny - 1 {
            let a = row0 + y * nx;
            let b = row1 + y * nx;
            for x in 0..nx - 1 {
                let v0 = field[a + x];
                let v1 = field[a + x + 1];
                let v2 = field[a + nx + x + 1];
                let v3 = field[a + nx + x];
                let v4 = field[b + x];
                let v5 = field[b + x + 1];
                let v6 = field[b + nx + x + 1];
                let v7 = field[b + nx + x];

                let mut ci = 0usize;
                if v0 > level {
                    ci |= 1;
                }
                if v1 > level {
                    ci |= 2;
                }
                if v2 > level {
                    ci |= 4;
                }
                if v3 > level {
                    ci |= 8;
                }
                if v4 > level {
                    ci |= 16;
                }
                if v5 > level {
                    ci |= 32;
                }
                if v6 > level {
                    ci |= 64;
                }
                if v7 > level {
                    ci |= 128;
                }
                if EDGE_TABLE[ci] == 0 {
                    continue;
                }

                let tri = &TRI_TABLE[ci];
                let mut t = 0;
                while t < 16 && tri[t] >= 0 {
                    let e0 = tri[t] as usize;
                    let e1 = tri[t + 1] as usize;
                    let e2 = tri[t + 2] as usize;
                    t += 3;

                    let id0 = edge_id(x, y, z, e0, nx, ny);
                    let id1 = edge_id(x, y, z, e1, nx, ny);
                    let id2 = edge_id(x, y, z, e2, nx, ny);
                    // Distinct global edges are the marching-cubes analogue
                    // of a non-degenerate triangle.
                    if id0 == id1 || id1 == id2 || id0 == id2 {
                        continue;
                    }
                    out.push([id0, id1, id2]);
                }
            }
        }
        out
    });

    let total: usize = per_slab.iter().map(Vec::len).sum();
    if total == 0 {
        return Mesh::default();
    }
    let mut faces: Vec<[u32; 3]> = Vec::with_capacity(total);
    for slab in per_slab {
        faces.extend(slab);
    }

    // --- pass 2: weld edges into vertices ----------------------------------
    let mut edge_ids: Vec<u32> = Vec::with_capacity(faces.len() * 3);
    for f in &faces {
        edge_ids.extend_from_slice(f);
    }
    parallel::sort_unstable(&mut edge_ids);
    edge_ids.dedup();

    let vertices: Vec<[f64; 3]> = parallel::map_slice(&edge_ids, |&id| {
        interpolate_edge(id, field, dims, level, low, voxel)
    });

    parallel::for_each_mut(&mut faces, |_, face| {
        for slot in face.iter_mut() {
            *slot = edge_ids
                .binary_search(slot)
                .expect("every emitted edge id is present in the welded set")
                as u32;
        }
    });

    // Orient consistently: for a closed surface the signed volume distinguishes
    // outward from inward winding.
    let signed_volume = parallel::sum_map(&faces, |f| {
        let a = vertices[f[0] as usize];
        let b = vertices[f[1] as usize];
        let c = vertices[f[2] as usize];
        let cross = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]
    });
    if signed_volume < 0.0 {
        parallel::for_each_mut(&mut faces, |_, f| f.swap(1, 2));
    }

    Mesh { vertices, faces }
}

#[inline]
fn edge_id(x: usize, y: usize, z: usize, edge: usize, nx: usize, ny: usize) -> u32 {
    let (ax, ay, az, axis) = match edge {
        0 => (x, y, z, 0u32),
        1 => (x + 1, y, z, 1),
        2 => (x, y + 1, z, 0),
        3 => (x, y, z, 1),
        4 => (x, y, z + 1, 0),
        5 => (x + 1, y, z + 1, 1),
        6 => (x, y + 1, z + 1, 0),
        7 => (x, y, z + 1, 1),
        8 => (x, y, z, 2),
        9 => (x + 1, y, z, 2),
        10 => (x + 1, y + 1, z, 2),
        11 => (x, y + 1, z, 2),
        _ => unreachable!("marching cubes edge index out of range"),
    };
    let point = (az * ny + ay) * nx + ax;
    (point as u32) * 3 + axis
}

#[inline]
fn interpolate_edge(
    id: u32,
    field: &[f32],
    dims: [usize; 3],
    level: f32,
    low: [f64; 3],
    voxel: [f64; 3],
) -> [f64; 3] {
    let [nx, ny, _nz] = dims;
    let point = (id / 3) as usize;
    let axis = id % 3;

    let x = point % nx;
    let rest = point / nx;
    let y = rest % ny;
    let z = rest / ny;

    let (x1, y1, z1) = match axis {
        0 => (x + 1, y, z),
        1 => (x, y + 1, z),
        _ => (x, y, z + 1),
    };

    let i0 = (z * ny + y) * nx + x;
    let i1 = (z1 * ny + y1) * nx + x1;
    let a = field[i0];
    let b = field[i1];
    let denom = b - a;
    let t = if denom.abs() < 1e-20 {
        0.5f64
    } else {
        ((level - a) / denom) as f64
    };
    let t = t.clamp(0.0, 1.0);

    let p0 = [
        low[0] + x as f64 * voxel[0],
        low[1] + y as f64 * voxel[1],
        low[2] + z as f64 * voxel[2],
    ];
    let p1 = [
        low[0] + x1 as f64 * voxel[0],
        low[1] + y1 as f64 * voxel[1],
        low[2] + z1 as f64 * voxel[2],
    ];
    [
        p0[0] + t * (p1[0] - p0[0]),
        p0[1] + t * (p1[1] - p0[1]),
        p0[2] + t * (p1[2] - p0[2]),
    ]
}
