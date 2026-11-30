//! BMesh-style polygon topology.
//!
//! The renderer still consumes a triangle-only [`MeshData`] cache, but the
//! authoritative scene data is this structure: vertices, edges, per-face-corner
//! loops (with UVs) and n-gon faces. Operators rebuild a `BMesh` through
//! [`MeshBuilder`], which interns edges so shared edges are never duplicated.
//!
//! Adjacency is radial rather than half-edge: every loop stores the index of the
//! edge it lies on, and an edge may be looked up from its two vertices. Indices
//! are stable for the lifetime of a `BMesh`; topology edits return a new mesh.

use crate::scene::MeshData;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Blender's default auto-smooth angle: 30 degrees.
pub const DEFAULT_AUTO_SMOOTH_ANGLE: f32 = 0.523_598_8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SelectMode {
    Vertex,
    Edge,
    #[default]
    Face,
}

impl SelectMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Edge => "edge",
            Self::Face => "face",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "vertex" | "vert" | "verts" | "vertices" => Some(Self::Vertex),
            "edge" | "edges" => Some(Self::Edge),
            "face" | "faces" => Some(Self::Face),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BMVert {
    pub co: [f32; 3],
    pub selected: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BMEdge {
    /// The two vertex indices, in the winding of the first face that created it.
    pub v: [u32; 2],
    pub selected: bool,
    pub sharp: bool,
    pub seam: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BMLoop {
    pub vert: u32,
    /// Index into [`BMesh::edges`].
    pub edge: u32,
    pub uv: [f32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BMFace {
    /// Face corners in counter-clockwise order around the face normal.
    pub loops: Vec<BMLoop>,
    pub smooth: bool,
    pub material: u16,
    pub selected: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BMesh {
    pub verts: Vec<BMVert>,
    pub edges: Vec<BMEdge>,
    pub faces: Vec<BMFace>,
    #[serde(default)]
    pub select_mode: SelectMode,
    /// Smooth shading splits where the face angle exceeds this value.
    #[serde(default = "default_angle")]
    pub auto_smooth_angle: f32,
}

fn default_angle() -> f32 {
    DEFAULT_AUTO_SMOOTH_ANGLE
}

impl BMesh {
    pub fn new() -> Self {
        Self {
            verts: Vec::new(),
            edges: Vec::new(),
            faces: Vec::new(),
            select_mode: SelectMode::Face,
            auto_smooth_angle: DEFAULT_AUTO_SMOOTH_ANGLE,
        }
    }

    /// Blender's `from_pydata`: vertex positions plus polygon index lists.
    /// Quads and n-gons are preserved; nothing is triangulated.
    pub fn from_faces(vertices: &[[f32; 3]], faces: &[Vec<usize>]) -> Result<Self, String> {
        let mut builder = MeshBuilder::new();
        for co in vertices {
            builder.add_vert(*co);
        }
        for (index, face) in faces.iter().enumerate() {
            if face.len() < 3 {
                return Err(format!(
                    "Face {index} has {} vertices; a face needs at least 3. Call mesh_get_topology to inspect the mesh.",
                    face.len()
                ));
            }
            let mut verts = Vec::with_capacity(face.len());
            for &v in face {
                if v >= vertices.len() {
                    return Err(format!(
                        "Face {index} refers to vertex {v}, but only {} vertices were supplied. Call mesh_get_topology.",
                        vertices.len()
                    ));
                }
                verts.push(v as u32);
            }
            for pair in 0..verts.len() {
                if verts[pair] == verts[(pair + 1) % verts.len()] {
                    return Err(format!(
                        "Face {index} repeats vertex {} consecutively; remove the duplicate index.",
                        verts[pair]
                    ));
                }
            }
            let n = verts.len();
            let uvs: Vec<[f32; 2]> = (0..n)
                .map(|i| {
                    let angle = i as f32 / n as f32 * std::f32::consts::TAU;
                    [0.5 + 0.5 * angle.cos(), 0.5 + 0.5 * angle.sin()]
                })
                .collect();
            builder.add_face_full(&verts, &uvs, false, 0, true);
        }
        let mut mesh = builder.finish();
        mesh.select_mode = SelectMode::Face;
        Ok(mesh)
    }

    pub fn builder() -> MeshBuilder {
        MeshBuilder::new()
    }

    pub fn vert_count(&self) -> usize {
        self.verts.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.faces
            .iter()
            .map(|f| f.loops.len().saturating_sub(2))
            .sum()
    }

    pub fn stats(&self) -> MeshStats {
        MeshStats {
            verts: self.verts.len(),
            edges: self.edges.len(),
            faces: self.faces.len(),
            tris: self.triangle_count(),
            euler: self.verts.len() as i32 - self.edges.len() as i32
                + self.faces.len() as i32,
        }
    }

    pub fn face_verts(&self, face: usize) -> Vec<u32> {
        self.faces[face].loops.iter().map(|l| l.vert).collect()
    }

    pub fn face_uvs(&self, face: usize) -> Vec<[f32; 2]> {
        self.faces[face].loops.iter().map(|l| l.uv).collect()
    }

    pub fn face_edges(&self, face: usize) -> Vec<u32> {
        self.faces[face].loops.iter().map(|l| l.edge).collect()
    }

    pub fn face_center(&self, face: usize) -> Vec3 {
        let loops = &self.faces[face].loops;
        if loops.is_empty() {
            return Vec3::ZERO;
        }
        let sum = loops
            .iter()
            .fold(Vec3::ZERO, |acc, l| acc + Vec3::from(self.verts[l.vert as usize].co));
        sum / loops.len() as f32
    }

    /// Newell's method: robust for concave and non-planar n-gons.
    pub fn face_normal(&self, face: usize) -> Vec3 {
        let loops = &self.faces[face].loops;
        if loops.len() < 3 {
            return Vec3::Y;
        }
        let mut normal = Vec3::ZERO;
        for i in 0..loops.len() {
            let a = Vec3::from(self.verts[loops[i].vert as usize].co);
            let b = Vec3::from(self.verts[loops[(i + 1) % loops.len()].vert as usize].co);
            normal.x += (a.y - b.y) * (a.z + b.z);
            normal.y += (a.z - b.z) * (a.x + b.x);
            normal.z += (a.x - b.x) * (a.y + b.y);
        }
        if normal.length_squared() > 1e-20 {
            normal.normalize()
        } else {
            Vec3::Y
        }
    }

    pub fn face_area(&self, face: usize) -> f32 {
        let loops = &self.faces[face].loops;
        if loops.len() < 3 {
            return 0.0;
        }
        let origin = Vec3::from(self.verts[loops[0].vert as usize].co);
        let mut area = 0.0;
        for i in 1..loops.len() - 1 {
            let b = Vec3::from(self.verts[loops[i].vert as usize].co);
            let c = Vec3::from(self.verts[loops[i + 1].vert as usize].co);
            area += (b - origin).cross(c - origin).length() * 0.5;
        }
        area
    }

    pub fn edge_verts(&self, edge: u32) -> [u32; 2] {
        self.edges[edge as usize].v
    }

    pub fn edge_index(&self, a: u32, b: u32) -> Option<usize> {
        self.edges.iter().position(|e| {
            (e.v[0] == a && e.v[1] == b) || (e.v[0] == b && e.v[1] == a)
        })
    }

    pub fn edge_faces(&self, edge: u32) -> Vec<usize> {
        let mut out = Vec::new();
        for (index, face) in self.faces.iter().enumerate() {
            if face.loops.iter().any(|l| l.edge == edge) {
                out.push(index);
            }
        }
        out
    }

    pub fn vertex_edges(&self, vert: u32) -> Vec<u32> {
        self.edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.v[0] == vert || e.v[1] == vert)
            .map(|(i, _)| i as u32)
            .collect()
    }

    pub fn vertex_faces(&self, vert: u32) -> Vec<usize> {
        self.faces
            .iter()
            .enumerate()
            .filter(|(_, f)| f.loops.iter().any(|l| l.vert == vert))
            .map(|(i, _)| i)
            .collect()
    }

    /// Ordered (face, corner) fan around a vertex. The first entry is the
    /// starting face; the cap winding is resolved by the caller.
    pub fn vertex_fan(&self, vert: u32) -> Vec<(usize, usize)> {
        let incidences: Vec<(usize, usize)> = self
            .faces
            .iter()
            .enumerate()
            .flat_map(|(fi, face)| {
                face.loops
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.vert == vert)
                    .map(move |(li, _)| (fi, li))
            })
            .collect();
        if incidences.len() <= 1 {
            return incidences;
        }

        let corner_in = |face: usize, vert: u32| -> Option<usize> {
            self.faces[face]
                .loops
                .iter()
                .position(|l| l.vert == vert)
        };
        let other_face = |edge: u32, face: usize| -> Option<usize> {
            self.edge_faces(edge)
                .into_iter()
                .find(|candidate| *candidate != face)
        };

        let (start_face, start_corner) = incidences[0];
        let mut forward = vec![(start_face, start_corner)];
        let mut seen = HashSet::new();
        seen.insert(start_face);
        let mut current = (start_face, start_corner);
        loop {
            let face = &self.faces[current.0];
            let next_edge = face.loops[current.1].edge;
            let Some(g) = other_face(next_edge, current.0) else {
                break;
            };
            if !seen.insert(g) {
                break;
            }
            let Some(c) = corner_in(g, vert) else { break };
            forward.push((g, c));
            current = (g, c);
        }

        let mut backward = Vec::new();
        let mut seen_back = HashSet::new();
        seen_back.insert(start_face);
        let mut current = (start_face, start_corner);
        loop {
            let face = &self.faces[current.0];
            let n = face.loops.len();
            let prev_corner = (current.1 + n - 1) % n;
            let prev_edge = face.loops[prev_corner].edge;
            let Some(g) = other_face(prev_edge, current.0) else {
                break;
            };
            if !seen_back.insert(g) {
                break;
            }
            let Some(c) = corner_in(g, vert) else { break };
            backward.push((g, c));
            current = (g, c);
        }

        backward.reverse();
        backward.extend(forward);
        // Non-manifold fans may leave faces out; append them so no corner is lost.
        for incidence in incidences {
            if !backward.iter().any(|c| *c == incidence) {
                backward.push(incidence);
            }
        }
        backward
    }

    /// Triangulate one face into local corner indices (0..n). Convex fans and
    /// concave ear clipping, projected onto the face plane.
    pub fn triangulate_face_local(&self, face: usize) -> Vec<[usize; 3]> {
        let loops = &self.faces[face].loops;
        let n = loops.len();
        if n < 3 {
            return Vec::new();
        }
        if n == 3 {
            return vec![[0, 1, 2]];
        }
        let normal = self.face_normal(face);
        let center = self.face_center(face);
        let helper = if normal.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = normal.cross(helper).normalize();
        let v = normal.cross(u).normalize();
        let points: Vec<[f32; 2]> = loops
            .iter()
            .map(|l| {
                let p = Vec3::from(self.verts[l.vert as usize].co) - center;
                [p.dot(u), p.dot(v)]
            })
            .collect();

        let cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        };
        let point_in_tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> bool {
            let d1 = cross(a, b, p);
            let d2 = cross(b, c, p);
            let d3 = cross(c, a, p);
            let has_neg = d1 < -1e-9 || d2 < -1e-9 || d3 < -1e-9;
            let has_pos = d1 > 1e-9 || d2 > 1e-9 || d3 > 1e-9;
            !(has_neg && has_pos)
        };

        let mut remaining: Vec<usize> = (0..n).collect();
        let mut tris = Vec::with_capacity(n - 2);
        let mut guard = 0;
        while remaining.len() > 3 && guard < n * n {
            guard += 1;
            let mut clipped = false;
            for i in 0..remaining.len() {
                let prev = remaining[(i + remaining.len() - 1) % remaining.len()];
                let curr = remaining[i];
                let next = remaining[(i + 1) % remaining.len()];
                let a = points[prev];
                let b = points[curr];
                let c = points[next];
                if cross(a, b, c) <= 1e-11 {
                    continue;
                }
                let mut blocked = false;
                for &other in &remaining {
                    if other == prev || other == curr || other == next {
                        continue;
                    }
                    if point_in_tri(points[other], a, b, c) {
                        blocked = true;
                        break;
                    }
                }
                if blocked {
                    continue;
                }
                tris.push([prev, curr, next]);
                remaining.remove(i);
                clipped = true;
                break;
            }
            if !clipped {
                break;
            }
        }
        if remaining.len() == 3 {
            tris.push([remaining[0], remaining[1], remaining[2]]);
        } else {
            // Degenerate/self-intersecting face: fall back to a fan.
            tris.clear();
            for i in 1..n - 1 {
                tris.push([0, i, i + 1]);
            }
        }
        tris
    }

    /// Smooth corner normal, grouped by the auto-smooth angle and sharp edges.
    pub fn corner_normal(&self, face: usize, vert: u32) -> Vec3 {
        let face_normal = self.face_normal(face);
        if !self.faces[face].smooth {
            return face_normal;
        }
        let cos_limit = self.auto_smooth_angle.clamp(0.0, std::f32::consts::PI).cos();
        let mut stack = vec![face];
        let mut visited = HashSet::new();
        visited.insert(face);
        let mut sum = Vec3::ZERO;
        while let Some(current) = stack.pop() {
            if !self.faces[current].smooth {
                continue;
            }
            sum += self.face_normal(current) * self.face_area(current).max(1e-9);
            for lp in &self.faces[current].loops {
                if lp.vert != vert {
                    continue;
                }
                if self.edges[lp.edge as usize].sharp {
                    continue;
                }
                for other in self.edge_faces(lp.edge) {
                    if other == current || !visited.insert(other) {
                        continue;
                    }
                    if !self.faces[other].smooth {
                        continue;
                    }
                    if self.face_normal(current).dot(self.face_normal(other)) >= cos_limit {
                        stack.push(other);
                    }
                }
            }
        }
        if sum.length_squared() > 1e-20 {
            sum.normalize()
        } else {
            face_normal
        }
    }

    /// Triangle cache for the GPU. Vertices are split per face corner so each
    /// corner can carry its own normal and UV; normals honour per-face smooth
    /// flags, sharp edges and the auto-smooth angle.
    pub fn to_render_mesh(&self) -> MeshData {
        let mut out = MeshData::empty();
        for face_index in 0..self.faces.len() {
            let face = &self.faces[face_index];
            let flat_normal = self.face_normal(face_index);
            let triangles = self.triangulate_face_local(face_index);
            for tri in triangles {
                let base = out.positions.len() as u32;
                for &corner in &tri {
                    let loop_data = &face.loops[corner];
                    let vert = &self.verts[loop_data.vert as usize];
                    out.positions.push(vert.co);
                    let normal = if face.smooth {
                        self.corner_normal(face_index, loop_data.vert)
                    } else {
                        flat_normal
                    };
                    out.normals.push(normal.to_array());
                    out.uvs.push(loop_data.uv);
                }
                out.indices.extend_from_slice(&[base, base + 1, base + 2]);
            }
        }
        out
    }

    /// Validate topology without mutating it.
    pub fn validate(&self) -> MeshValidation {
        let mut issues = Vec::new();
        let mut degenerate_faces = Vec::new();
        let mut non_manifold_edges = Vec::new();

        for (vi, vert) in self.verts.iter().enumerate() {
            if !vert.co.iter().all(|c| c.is_finite()) {
                issues.push(format!("Vertex {vi} has a non-finite coordinate."));
            }
        }

        for (ei, edge) in self.edges.iter().enumerate() {
            if edge.v[0] as usize >= self.verts.len() || edge.v[1] as usize >= self.verts.len() {
                issues.push(format!("Edge {ei} refers to a missing vertex."));
            }
            if edge.v[0] == edge.v[1] {
                issues.push(format!("Edge {ei} has identical endpoints."));
            }
            let faces = self.edge_faces(ei as u32);
            if faces.len() > 2 {
                non_manifold_edges.push(ei);
                issues.push(format!(
                    "Edge {ei} is used by {} faces (non-manifold).",
                    faces.len()
                ));
            }
            if faces.is_empty() && !self.edges.is_empty() {
                // Loose edges are legal (Blender allows wire edges), not an issue.
            }
        }

        let mut edge_use = vec![0usize; self.edges.len()];
        for (fi, face) in self.faces.iter().enumerate() {
            if face.loops.len() < 3 {
                issues.push(format!("Face {fi} has fewer than 3 corners."));
                degenerate_faces.push(fi);
                continue;
            }
            let mut seen = HashSet::new();
            for (li, lp) in face.loops.iter().enumerate() {
                if lp.vert as usize >= self.verts.len() {
                    issues.push(format!("Face {fi} refers to missing vertex {}.", lp.vert));
                    continue;
                }
                if !seen.insert(lp.vert) {
                    issues.push(format!("Face {fi} uses vertex {} more than once.", lp.vert));
                    degenerate_faces.push(fi);
                }
                if lp.edge as usize >= self.edges.len() {
                    issues.push(format!("Face {fi} refers to missing edge {}.", lp.edge));
                    continue;
                }
                edge_use[lp.edge as usize] += 1;
                let next = face.loops[(li + 1) % face.loops.len()].vert;
                let edge = &self.edges[lp.edge as usize];
                let matches = (edge.v[0] == lp.vert && edge.v[1] == next)
                    || (edge.v[1] == lp.vert && edge.v[0] == next);
                if !matches {
                    issues.push(format!(
                        "Face {fi} loop {li} uses edge {} which does not join vertices {} and {}.",
                        lp.edge, lp.vert, next
                    ));
                }
            }
            if self.face_area(fi) < 1e-12 {
                degenerate_faces.push(fi);
                issues.push(format!("Face {fi} has zero area."));
            }
        }

        for (ei, count) in edge_use.iter().enumerate() {
            if *count > 2 {
                issues.push(format!("Edge {ei} is referenced {count} times by faces."));
            }
        }

        let boundary_edges = self
            .edges
            .iter()
            .enumerate()
            .filter(|(ei, _)| self.edge_faces(*ei as u32).len() == 1)
            .count();

        let euler = self.verts.len() as i32 - self.edges.len() as i32 + self.faces.len() as i32;
        MeshValidation {
            manifold: non_manifold_edges.is_empty(),
            degenerate_faces,
            non_manifold_edges,
            boundary_edges,
            euler,
            issues,
        }
    }

    /// glTF-friendly triangle buffers. glTF is triangle-only and Y-up, which
    /// matches the renderer's internal space.
    pub fn to_gltf(&self) -> GltfMesh {
        let render = self.to_render_mesh();
        GltfMesh {
            positions: render.positions,
            normals: render.normals,
            uvs: render.uvs,
            indices: render.indices,
        }
    }

    /// Build topology from glTF triangle buffers. Positions are welded, so the
    /// result has one vertex per unique position and triangle faces; quads are
    /// not recoverable from glTF and must be rebuilt by the author.
    pub fn from_gltf(gltf: &GltfMesh) -> Result<Self, String> {
        if gltf.indices.len() % 3 != 0 {
            return Err("glTF index buffer length is not a multiple of 3.".to_string());
        }
        let mut builder = MeshBuilder::new();
        let mut vertex_map: HashMap<[u32; 3], u32> = HashMap::new();
        let mut remap = Vec::with_capacity(gltf.positions.len());
        for co in gltf.positions.iter() {
            let key = [co[0].to_bits(), co[1].to_bits(), co[2].to_bits()];
            let index = *vertex_map.entry(key).or_insert_with(|| builder.add_vert(*co));
            remap.push(index);
        }
        for tri in gltf.indices.chunks_exact(3) {
            let a = *remap
                .get(tri[0] as usize)
                .ok_or_else(|| "glTF index out of range.".to_string())?;
            let b = *remap
                .get(tri[1] as usize)
                .ok_or_else(|| "glTF index out of range.".to_string())?;
            let c = *remap
                .get(tri[2] as usize)
                .ok_or_else(|| "glTF index out of range.".to_string())?;
            if a == b || b == c || a == c {
                continue;
            }
            let uv = |index: u32| -> [f32; 2] {
                gltf.uvs
                    .get(index as usize)
                    .copied()
                    .unwrap_or([0.0, 0.0])
            };
            builder.add_face_full(
                &[a, b, c],
                &[uv(tri[0]), uv(tri[1]), uv(tri[2])],
                false,
                0,
                true,
            );
        }
        Ok(builder.finish())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct MeshStats {
    pub verts: usize,
    pub edges: usize,
    pub faces: usize,
    pub tris: usize,
    pub euler: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct MeshValidation {
    pub manifold: bool,
    pub degenerate_faces: Vec<usize>,
    pub non_manifold_edges: Vec<usize>,
    pub boundary_edges: usize,
    pub euler: i32,
    pub issues: Vec<String>,
}

impl MeshValidation {
    pub fn is_valid(&self) -> bool {
        self.issues.is_empty()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GltfMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

/// Builder that interns edges. Every operator constructs a fresh BMesh through
/// this type, which keeps shared edges unique and indices stable.
pub struct MeshBuilder {
    pub mesh: BMesh,
    edge_map: HashMap<(u32, u32), u32>,
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self {
            mesh: BMesh::new(),
            edge_map: HashMap::new(),
        }
    }

    pub fn add_vert(&mut self, co: [f32; 3]) -> u32 {
        let index = self.mesh.verts.len() as u32;
        self.mesh.verts.push(BMVert { co, selected: false });
        index
    }

    pub fn add_vert_selected(&mut self, co: [f32; 3], selected: bool) -> u32 {
        let index = self.mesh.verts.len() as u32;
        self.mesh.verts.push(BMVert { co, selected });
        index
    }

    pub fn add_edge(&mut self, a: u32, b: u32) -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(index) = self.edge_map.get(&key) {
            return *index;
        }
        let index = self.mesh.edges.len() as u32;
        self.mesh.edges.push(BMEdge {
            v: [a, b],
            selected: false,
            sharp: false,
            seam: false,
        });
        self.edge_map.insert(key, index);
        index
    }

    pub fn add_face(&mut self, verts: &[u32]) -> u32 {
        let uvs: Vec<[f32; 2]> = (0..verts.len()).map(|_| [0.0, 0.0]).collect();
        self.add_face_full(verts, &uvs, false, 0, true)
    }

    pub fn add_face_full(
        &mut self,
        verts: &[u32],
        uvs: &[[f32; 2]],
        smooth: bool,
        material: u16,
        selected: bool,
    ) -> u32 {
        let mut loops = Vec::with_capacity(verts.len());
        for i in 0..verts.len() {
            let a = verts[i];
            let b = verts[(i + 1) % verts.len()];
            let edge = self.add_edge(a, b);
            loops.push(BMLoop {
                vert: a,
                edge,
                uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            });
        }
        let index = self.mesh.faces.len() as u32;
        self.mesh.faces.push(BMFace {
            loops,
            smooth,
            material,
            selected,
        });
        index
    }

    pub fn finish(self) -> BMesh {
        self.mesh
    }
}

impl Default for MeshBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Merge coincident vertices and rebuild faces. Returns the number merged.
pub fn weld(mesh: &BMesh, threshold: f32, selected_only: bool) -> (BMesh, usize) {
    let cell = threshold.max(1e-12);
    let mut buckets: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
    let mut remap = vec![u32::MAX; mesh.verts.len()];
    let mut merged = 0usize;

    for (index, vert) in mesh.verts.iter().enumerate() {
        if selected_only && !vert.selected {
            remap[index] = index as u32;
            continue;
        }
        let key = (
            (vert.co[0] / cell).floor() as i64,
            (vert.co[1] / cell).floor() as i64,
            (vert.co[2] / cell).floor() as i64,
        );
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let neighbour = (key.0 + dx, key.1 + dy, key.2 + dz);
                    if let Some(candidates) = buckets.get(&neighbour) {
                        for &candidate in candidates {
                            let other = Vec3::from(mesh.verts[candidate as usize].co);
                            if other.distance(Vec3::from(vert.co)) <= threshold {
                                found = Some(candidate);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        match found {
            Some(candidate) => {
                remap[index] = candidate;
                merged += 1;
            }
            None => {
                remap[index] = index as u32;
                buckets.entry(key).or_default().push(index as u32);
            }
        }
    }

    if merged == 0 {
        return (mesh.clone(), 0);
    }

    let mut builder = MeshBuilder::new();
    for (index, vert) in mesh.verts.iter().enumerate() {
        if remap[index] == index as u32 {
            builder.add_vert_selected(vert.co, vert.selected);
        }
    }
    for face in &mesh.faces {
        let verts: Vec<u32> = face
            .loops
            .iter()
            .map(|l| remap[l.vert as usize])
            .collect();
        // Drop consecutive duplicate vertices after welding.
        let mut cleaned = Vec::with_capacity(verts.len());
        for &v in &verts {
            if cleaned.last().copied() != Some(v) {
                cleaned.push(v);
            }
        }
        if cleaned.len() >= 3 && cleaned.first() != cleaned.last() {
            let uvs: Vec<[f32; 2]> = cleaned
                .iter()
                .map(|&v| {
                    face.loops
                        .iter()
                        .find(|l| remap[l.vert as usize] == v)
                        .map(|l| l.uv)
                        .unwrap_or([0.0, 0.0])
                })
                .collect();
            builder.add_face_full(&cleaned, &uvs, face.smooth, face.material, face.selected);
        }
    }
    let mut out = builder.finish();
    out.select_mode = mesh.select_mode;
    out.auto_smooth_angle = mesh.auto_smooth_angle;
    (out, merged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn cube_has_blender_topology_and_valid_euler() {
        let cube = primitives::cube(2.0);
        assert_eq!(cube.stats().verts, 8);
        assert_eq!(cube.stats().edges, 12);
        assert_eq!(cube.stats().faces, 6);
        assert_eq!(cube.stats().euler, 2);
        let validation = cube.validate();
        assert!(validation.is_valid(), "{:?}", validation.issues);
    }

    #[test]
    fn quads_survive_construction_and_render_triangulates() {
        let quad = BMesh::from_faces(
            &[
                [-1.0, 0.0, -1.0],
                [1.0, 0.0, -1.0],
                [1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
            ],
            &[vec![0, 1, 2, 3]],
        )
        .unwrap();
        assert_eq!(quad.faces.len(), 1);
        assert_eq!(quad.faces[0].loops.len(), 4);
        assert_eq!(quad.to_render_mesh().indices.len(), 6);
        assert!(quad.validate().is_valid());
    }

    #[test]
    fn concave_ngon_triangulates_without_losing_area() {
        let mesh = BMesh::from_faces(
            &[
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 2.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
            &[vec![0, 1, 2, 3, 4]],
        )
        .unwrap();
        assert_eq!(mesh.triangulate_face_local(0).len(), 3);
        assert_eq!(mesh.to_render_mesh().indices.len(), 9);
        assert!(mesh.validate().is_valid());
    }

    #[test]
    fn gltf_roundtrip_keeps_closed_surface() {
        let cube = primitives::cube(2.0);
        let gltf = cube.to_gltf();
        let roundtrip = BMesh::from_gltf(&gltf).unwrap();
        assert_eq!(roundtrip.verts.len(), 8);
        assert_eq!(roundtrip.faces.len(), 12);
        assert_eq!(roundtrip.stats().euler, 2);
        assert!(roundtrip.validate().is_valid());
    }

    #[test]
    fn smooth_cube_with_default_angle_keeps_sharp_corners() {
        let mut cube = primitives::cube(2.0);
        for face in &mut cube.faces {
            face.smooth = true;
        }
        // Adjacent cube faces are 90 degrees apart, beyond the 30 degree limit.
        let normal = cube.corner_normal(0, cube.faces[0].loops[0].vert);
        assert!((normal - cube.face_normal(0)).length() < 1e-4);
    }

    #[test]
    fn welding_merges_coincident_vertices() {
        let mesh = BMesh::from_faces(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
            ],
            &[vec![0, 1, 2], vec![3, 4, 5]],
        )
        .unwrap();
        let (welded, merged) = weld(&mesh, 1e-4, false);
        assert_eq!(merged, 2);
        assert_eq!(welded.verts.len(), 4);
        assert_eq!(welded.faces.len(), 2);
    }
}
