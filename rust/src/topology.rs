//! Combinatorial topology diagnostics.

use crate::meshing::component_count;
use crate::parallel;
use crate::types::Mesh;

#[derive(Clone, Copy, Debug, Default)]
pub struct Topology {
    pub triangles: usize,
    pub components: usize,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
}

/// Triangle count, connected components, boundary and non-manifold edges.
pub fn topology(mesh: &Mesh) -> Topology {
    topology_and_pins(mesh, false).0
}

/// Optionally mark vertices on open or non-manifold edges for smoothing.
pub(crate) fn topology_and_pins(mesh: &Mesh, pin_defects: bool) -> (Topology, Vec<bool>) {
    let triangles = mesh.faces.len();
    let mut pins = if pin_defects {
        vec![false; mesh.vertices.len()]
    } else {
        Vec::new()
    };
    if triangles == 0 {
        return (Topology::default(), pins);
    }

    // One u64 key per undirected edge: min * vertex_count + max.
    let vertex_count = mesh.vertices.len() as u64;
    let mut keys: Vec<u64> = Vec::with_capacity(triangles * 3);
    for f in &mesh.faces {
        for k in 0..3 {
            let a = f[k] as u64;
            let b = f[(k + 1) % 3] as u64;
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            keys.push(lo * vertex_count + hi);
        }
    }
    parallel::sort_unstable(&mut keys);

    let mut boundary_edges = 0usize;
    let mut nonmanifold_edges = 0usize;
    let mut i = 0usize;
    while i < keys.len() {
        let mut j = i + 1;
        while j < keys.len() && keys[j] == keys[i] {
            j += 1;
        }
        match j - i {
            1 => boundary_edges += 1,
            n if n > 2 => nonmanifold_edges += 1,
            _ => {}
        }
        if pin_defects && j - i != 2 {
            pins[(keys[i] / vertex_count) as usize] = true;
            pins[(keys[i] % vertex_count) as usize] = true;
        }
        i = j;
    }

    (
        Topology {
            triangles,
            components: component_count(mesh),
            boundary_edges,
            nonmanifold_edges,
        },
        pins,
    )
}
