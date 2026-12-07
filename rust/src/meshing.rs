//! Mesh cleanup: connected-component pruning and Taubin smoothing.

use std::collections::HashMap;

use crate::parallel;
use crate::types::Mesh;

/// Disjoint-set union used for connected components.
struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(count: usize) -> Self {
        Self {
            parent: (0..count as u32).collect(),
            rank: vec![0; count],
        }
    }

    /// Iterative find with path halving (no recursion, no stack growth).
    fn find(&mut self, mut x: u32) -> u32 {
        loop {
            let parent = self.parent[x as usize];
            if parent == x {
                return x;
            }
            let grandparent = self.parent[parent as usize];
            self.parent[x as usize] = grandparent;
            x = grandparent;
        }
    }

    fn union(&mut self, a: u32, b: u32) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra as usize] < self.rank[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        if self.rank[ra as usize] == self.rank[rb as usize] {
            self.rank[ra as usize] += 1;
        }
    }
}

fn union_faces(mesh: &Mesh) -> UnionFind {
    let mut uf = UnionFind::new(mesh.vertices.len());
    for f in &mesh.faces {
        uf.union(f[0], f[1]);
        uf.union(f[1], f[2]);
    }
    uf
}

/// Number of distinct connected components that contain at least one face.
pub fn component_count(mesh: &Mesh) -> usize {
    if mesh.faces.is_empty() {
        return 0;
    }
    let mut uf = union_faces(mesh);
    let mut roots: HashMap<u32, ()> = HashMap::new();
    for f in &mesh.faces {
        roots.insert(uf.find(f[0]), ());
    }
    roots.len()
}

/// Remove whole connected components smaller than `min_faces`.
///
/// Returns the compacted mesh and the number of components that were seen
/// before pruning (reported, never silent).
pub fn drop_small_components(mesh: Mesh, min_faces: usize) -> (Mesh, usize) {
    if mesh.faces.is_empty() {
        return (mesh, 0);
    }

    let mut uf = union_faces(&mesh);
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for f in &mesh.faces {
        *counts.entry(uf.find(f[0])).or_insert(0) += 1;
    }
    let components_seen = counts.len();

    if counts.values().all(|&c| c >= min_faces) {
        return (mesh, components_seen);
    }

    let mut faces: Vec<[u32; 3]> = Vec::new();
    for f in &mesh.faces {
        let root = uf.find(f[0]);
        if counts[&root] >= min_faces {
            faces.push(*f);
        }
    }

    // Compact vertices to those still referenced by a kept face.
    let mut remap = vec![u32::MAX; mesh.vertices.len()];
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    for f in &mut faces {
        for slot in f.iter_mut() {
            let old = *slot as usize;
            let mapped = remap[old];
            if mapped == u32::MAX {
                let new_index = vertices.len() as u32;
                remap[old] = new_index;
                vertices.push(mesh.vertices[old]);
                *slot = new_index;
            } else {
                *slot = mapped;
            }
        }
    }

    (Mesh { vertices, faces }, components_seen)
}

/// Volume-preserving Laplacian smoothing (Taubin lambda/mu).
pub fn taubin_smooth(mesh: Mesh, iterations: usize, lam: f64, mu: f64) -> Mesh {
    taubin_smooth_pinned(mesh, iterations, lam, mu, &[])
}

pub(crate) fn taubin_smooth_pinned(
    mesh: Mesh,
    iterations: usize,
    lam: f64,
    mu: f64,
    pins: &[bool],
) -> Mesh {
    if iterations == 0 || mesh.faces.is_empty() {
        return mesh;
    }
    let vertex_count = mesh.vertices.len();

    // Build a CSR neighbour list (directed edges, both directions).
    let mut degree = vec![0u32; vertex_count];
    for f in &mesh.faces {
        for k in 0..3 {
            degree[f[k] as usize] += 1;
            degree[f[(k + 1) % 3] as usize] += 1;
        }
    }
    let mut offsets = vec![0usize; vertex_count + 1];
    for i in 0..vertex_count {
        offsets[i + 1] = offsets[i] + degree[i] as usize;
    }
    let mut cursor = offsets.clone();
    let mut adjacency = vec![0u32; offsets[vertex_count]];
    for f in &mesh.faces {
        for k in 0..3 {
            let a = f[k] as usize;
            let b = f[(k + 1) % 3];
            adjacency[cursor[a]] = b;
            cursor[a] += 1;
            adjacency[cursor[b as usize]] = a as u32;
            cursor[b as usize] += 1;
        }
    }

    let mut current = mesh.vertices.clone();
    let mut next = current.clone();
    for _ in 0..iterations {
        for &factor in &[lam, mu] {
            parallel::for_each_mut(&mut next, |i, out| {
                let start = offsets[i];
                let end = offsets[i + 1];
                if start == end || pins.get(i) == Some(&true) {
                    *out = current[i];
                    return;
                }
                let count = (end - start) as f64;
                let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                for &j in &adjacency[start..end] {
                    let p = current[j as usize];
                    sx += p[0];
                    sy += p[1];
                    sz += p[2];
                }
                let base = current[i];
                out[0] = base[0] + factor * (sx / count - base[0]);
                out[1] = base[1] + factor * (sy / count - base[1]);
                out[2] = base[2] + factor * (sz / count - base[2]);
            });
            std::mem::swap(&mut current, &mut next);
        }
    }

    Mesh {
        vertices: current,
        faces: mesh.faces,
    }
}

/// Prune small components, then smooth.
pub fn clean_mesh(mesh: Mesh, min_faces: usize, smoothing_iterations: usize) -> (Mesh, usize) {
    let (mesh, components_seen) = drop_small_components(mesh, min_faces);
    let mesh = taubin_smooth(mesh, smoothing_iterations, 0.5, -0.53);
    (mesh, components_seen)
}
