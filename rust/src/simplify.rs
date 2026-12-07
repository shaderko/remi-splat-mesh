//! Sparse voxel-guided edge collapse. A cell only limits which existing mesh
//! edges may collapse; spatial proximity alone never glues vertices together.

use crate::types::Mesh;

const MAX_PASSES: usize = 48;
const MAX_PITCH_MULTIPLIER: f64 = 16.0;

pub(crate) fn reduce(mesh: &mut Mesh, target: usize, origin: [f64; 3], pitch: f64) {
    if target == 0 || mesh.vertices.len() <= target || mesh.is_empty() {
        return;
    }
    let max_pitch = pitch * MAX_PITCH_MULTIPLIER;
    let mut current_pitch = pitch;
    let mut stalled = 0;
    for pass in 0..MAX_PASSES {
        let before = mesh.vertices.len();
        let needed = before - target;
        // Two staggered partitions let an edge straddling a cell border enter
        // the next batch without expanding the whole grid.
        let shift = if pass % 2 == 0 { 0.0 } else { 0.5 };
        let removed = collapse_batch(mesh, origin, current_pitch, shift, needed);
        if removed == needed {
            break;
        }
        if removed < before / 16 || removed == 0 {
            if current_pitch < max_pitch {
                current_pitch = (current_pitch * 2.0).min(max_pitch);
            } else if removed == 0 {
                stalled += 1;
                if stalled == 2 {
                    break;
                }
            }
        }
        if removed > 0 {
            stalled = 0;
        }
    }
}

struct Incidence {
    offsets: Vec<usize>,
    face_ids: Vec<u32>,
}

impl Incidence {
    fn new(mesh: &Mesh) -> Self {
        let mut offsets = vec![0; mesh.vertices.len() + 1];
        for face in &mesh.faces {
            for &v in face {
                offsets[v as usize + 1] += 1;
            }
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut face_ids = vec![0; mesh.faces.len() * 3];
        let mut cursor = offsets.clone();
        for (i, face) in mesh.faces.iter().enumerate() {
            for &v in face {
                let slot = &mut cursor[v as usize];
                face_ids[*slot] = i as u32;
                *slot += 1;
            }
        }
        Self { offsets, face_ids }
    }

    fn at(&self, v: u32) -> &[u32] {
        let i = v as usize;
        &self.face_ids[self.offsets[i]..self.offsets[i + 1]]
    }
}

#[derive(Default)]
struct Ring {
    vertices: Vec<u32>,
    edges: Vec<[u32; 2]>,
}

impl Ring {
    /// Only simplify interior vertices with a single circular fan. This locks
    /// open boundaries and leaves already non-manifold areas alone.
    fn read(&mut self, v: u32, incidence: &Incidence, mesh: &Mesh) -> bool {
        self.vertices.clear();
        self.edges.clear();
        let faces = incidence.at(v);
        if !(3..=64).contains(&faces.len()) {
            return false;
        }
        for &idx in faces {
            let f = mesh.faces[idx as usize];
            let i = f.iter().position(|&x| x == v).unwrap();
            let mut edge = [f[(i + 1) % 3], f[(i + 2) % 3]];
            edge.sort_unstable();
            self.edges.push(edge);
            self.vertices.extend(edge);
        }
        self.vertices.sort_unstable();
        let mut prev = u32::MAX;
        for pair in self.vertices.as_chunks::<2>().0 {
            if pair[0] != pair[1] || pair[0] == prev {
                return false;
            }
            prev = pair[0];
        }
        self.vertices.dedup();
        let start = self.vertices[0];
        let mut current = start;
        prev = u32::MAX;
        for step in 0..self.vertices.len() {
            let Some(next) = self.edges.iter().find_map(|&[a, b]| {
                if a == current && b != prev {
                    Some(b)
                } else if b == current && a != prev {
                    Some(a)
                } else {
                    None
                }
            }) else {
                return false;
            };
            if next == start {
                return step + 1 == self.vertices.len();
            }
            (prev, current) = (current, next);
        }
        false
    }

    fn can_join(&self, other: &Self) -> bool {
        let mut shared = self
            .vertices
            .iter()
            .copied()
            .filter(|v| other.vertices.binary_search(v).is_ok());
        let (Some(a), Some(b), None) = (shared.next(), shared.next(), shared.next()) else {
            return false;
        };
        // For an interior edge the two shared neighbors must be its two
        // opposite vertices. Forbid a shared link edge (e.g. a tetrahedron).
        !(self.edges.contains(&[a, b]) && other.edges.contains(&[a, b]))
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normal(p: [[f64; 3]; 3]) -> [f64; 3] {
    let [a, b, c] = sub(p[1], p[0]);
    let [x, y, z] = sub(p[2], p[0]);
    [b * z - c * y, c * x - a * z, a * y - b * x]
}

fn keeps_geometry(mesh: &Mesh, incidence: &Incidence, a: u32, b: u32, midpoint: [f64; 3]) -> bool {
    for &idx in incidence.at(a).iter().chain(incidence.at(b)) {
        let face = mesh.faces[idx as usize];
        if face.contains(&a) && face.contains(&b) {
            continue; // these two edge-incident triangles disappear
        }
        let current = normal(face.map(|v| mesh.vertices[v as usize]));
        let updated = normal(face.map(|v| {
            if v == a || v == b {
                midpoint
            } else {
                mesh.vertices[v as usize]
            }
        }));
        let alignment = dot(current, updated);
        let old_area = dot(current, current);
        let new_area = dot(updated, updated);
        // No flips, very large normal changes, or newly collapsed triangles.
        if !(alignment > 0.0
            && alignment * alignment >= 0.25 * old_area * new_area
            && new_area > 1e-8 * old_area)
        {
            return false;
        }
    }
    true
}

fn collapse_batch(
    mesh: &mut Mesh,
    origin: [f64; 3],
    pitch: f64,
    shift: f64,
    limit: usize,
) -> usize {
    let n = mesh.vertices.len();
    let cells: Vec<[i32; 3]> = mesh
        .vertices
        .iter()
        .map(|p| {
            std::array::from_fn(|axis| ((p[axis] - origin[axis]) / pitch + shift).floor() as i32)
        })
        .collect();
    let incidence = Incidence::new(mesh);
    let mut locked = vec![false; n];
    let mut remap: Vec<u32> = (0..n as u32).collect();
    let mut left = Ring::default();
    let mut right = Ring::default();
    let mut options = Vec::new();
    let mut removed = 0;
    for a in 0..n as u32 {
        let i = a as usize;
        if locked[i] || !left.read(a, &incidence, mesh) {
            continue;
        }
        let pos = mesh.vertices[i];
        options.clear();
        for &b in &left.vertices {
            let j = b as usize;
            if !locked[j] && cells[j] == cells[i] {
                let delta = sub(pos, mesh.vertices[j]);
                let length2 = dot(delta, delta);
                if length2 <= pitch * pitch {
                    options.push((length2, b));
                }
            }
        }
        options.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, b) in &options {
            let j = b as usize;
            if !right.read(b, &incidence, mesh) || !left.can_join(&right) {
                continue;
            }
            let midpoint = std::array::from_fn(|k| pos[k] + 0.5 * (mesh.vertices[j][k] - pos[k]));
            if !keeps_geometry(mesh, &incidence, a, b, midpoint) {
                continue;
            }
            mesh.vertices[i] = midpoint;
            remap[j] = a;
            // Endpoints in a batch cannot touch another collapsing edge's fan.
            locked[i] = true;
            locked[j] = true;
            for &v in left.vertices.iter().chain(&right.vertices) {
                locked[v as usize] = true;
            }
            removed += 1;
            break;
        }
        if removed == limit {
            break;
        }
    }

    if removed == 0 {
        return 0;
    }
    let mut compact = vec![0; n];
    let mut kept = 0;
    for i in 0..n {
        if remap[i] == i as u32 {
            compact[i] = kept as u32;
            mesh.vertices[kept] = mesh.vertices[i];
            kept += 1;
        }
    }
    mesh.vertices.truncate(kept);
    mesh.faces.retain_mut(|f| {
        *f = f.map(|v| compact[remap[v as usize] as usize]);
        f[0] != f[1] && f[1] != f[2] && f[2] != f[0]
    });
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshing::taubin_smooth_pinned;
    use crate::topology::{topology, topology_and_pins};

    #[test]
    fn nearby_open_sheets_reduce_without_welding_or_moving_boundaries() {
        let mut mesh = Mesh::default();
        const SIDE: u32 = 20;
        for z in [0.0, 0.0001] {
            let base = mesh.vertices.len() as u32;
            for y in 0..SIDE {
                for x in 0..SIDE {
                    mesh.vertices.push([f64::from(x), f64::from(y), z]);
                    if x + 1 < SIDE && y + 1 < SIDE {
                        let a = base + y * SIDE + x;
                        mesh.faces
                            .extend([[a, a + 1, a + SIDE], [a + 1, a + SIDE + 1, a + SIDE]]);
                    }
                }
            }
        }
        let (before, before_pins) = topology_and_pins(&mesh, true);
        let border: Vec<_> = mesh
            .vertices
            .iter()
            .copied()
            .zip(before_pins)
            .filter_map(|(p, pin)| pin.then_some(p))
            .collect();
        reduce(&mut mesh, 220, [0.0; 3], 1.0);
        assert_eq!(mesh.vertices.len(), 220);
        let (after, pins) = topology_and_pins(&mesh, true);
        assert_eq!(before.components, 2);
        assert_eq!(after.components, before.components);
        assert_eq!(after.boundary_edges, before.boundary_edges);
        assert_eq!(after.nonmanifold_edges, 0);
        let mesh = taubin_smooth_pinned(mesh, 2, 0.35, -0.37, &pins);
        let final_border: Vec<_> = mesh
            .vertices
            .iter()
            .copied()
            .zip(pins)
            .filter_map(|(p, pin)| pin.then_some(p))
            .collect();
        assert_eq!(border, final_border);
    }

    #[test]
    fn tetrahedron_is_kept_when_the_budget_is_not_topologically_possible() {
        let mut mesh = Mesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            faces: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        };
        reduce(&mut mesh, 3, [0.0; 3], 2.0);
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(topology(&mesh).boundary_edges, 0);
        assert_eq!(topology(&mesh).nonmanifold_edges, 0);
    }
}
