//! Blender primitives with real polygon topology.
//!
//! Defaults follow Blender 4.x add-operator values: cube `size=2`, plane
//! `size=2`, circle/UvSphere/IcoSphere/Cylinder/Cone `radius=1`, cylinder/cone
//! `depth=2`, UV sphere `segments=32, ring_count=16`, ico sphere
//! `subdivisions=2`, cylinder/cone `vertices=32`, torus
//! `major_segments=48, minor_segments=12, major_radius=1, minor_radius=0.25`.
//! Coordinates are the renderer's Y-up space, which is Blender's Z-up space
//! with (x, y, z) -> (x, z, -y).

use crate::bmesh::{BMesh, MeshBuilder, SelectMode};
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum PrimitiveKind {
    Cube,
    Plane,
    Circle,
    UvSphere,
    IcoSphere,
    Cylinder,
    Cone,
    Torus,
}

impl PrimitiveKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "cube" | "box" => Some(Self::Cube),
            "plane" => Some(Self::Plane),
            "circle" => Some(Self::Circle),
            "sphere" | "uv_sphere" | "uvsphere" => Some(Self::UvSphere),
            "ico_sphere" | "icosphere" => Some(Self::IcoSphere),
            "cylinder" => Some(Self::Cylinder),
            "cone" => Some(Self::Cone),
            "torus" => Some(Self::Torus),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cube => "cube",
            Self::Plane => "plane",
            Self::Circle => "circle",
            Self::UvSphere => "uv_sphere",
            Self::IcoSphere => "ico_sphere",
            Self::Cylinder => "cylinder",
            Self::Cone => "cone",
            Self::Torus => "torus",
        }
    }

    pub fn is_mesh(self) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrimitiveOptions {
    pub size: f32,
    pub radius: f32,
    pub radius2: f32,
    pub depth: f32,
    pub vertices: u32,
    pub ring_count: u32,
    pub subdivisions: u32,
    pub major_segments: u32,
    pub minor_segments: u32,
    pub major_radius: f32,
    pub minor_radius: f32,
}

impl Default for PrimitiveOptions {
    fn default() -> Self {
        Self {
            size: 2.0,
            radius: 1.0,
            radius2: 0.0,
            depth: 2.0,
            vertices: 32,
            ring_count: 16,
            subdivisions: 2,
            major_segments: 48,
            minor_segments: 12,
            major_radius: 1.0,
            minor_radius: 0.25,
        }
    }
}

fn finish(builder: MeshBuilder) -> BMesh {
    let mut mesh = builder.mesh;
    mesh.select_mode = SelectMode::Face;
    for vert in &mut mesh.verts {
        vert.selected = true;
    }
    for edge in &mut mesh.edges {
        edge.selected = true;
    }
    for face in &mut mesh.faces {
        face.selected = true;
    }
    mesh
}

pub fn make(kind: PrimitiveKind, options: PrimitiveOptions) -> BMesh {
    match kind {
        PrimitiveKind::Cube => cube(options.size),
        PrimitiveKind::Plane => plane(options.size),
        PrimitiveKind::Circle => circle(options.vertices, options.radius),
        PrimitiveKind::UvSphere => uv_sphere(options.vertices, options.ring_count, options.radius),
        PrimitiveKind::IcoSphere => ico_sphere(options.subdivisions, options.radius),
        PrimitiveKind::Cylinder => {
            cylinder(options.vertices, options.radius, options.depth)
        }
        PrimitiveKind::Cone => cone(
            options.vertices,
            options.radius,
            options.radius2,
            options.depth,
        ),
        PrimitiveKind::Torus => torus(
            options.major_segments,
            options.minor_segments,
            options.major_radius,
            options.minor_radius,
        ),
    }
}

fn quad(builder: &mut MeshBuilder, a: u32, b: u32, c: u32, d: u32) {
    builder.add_face_full(
        &[a, b, c, d],
        &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        false,
        0,
        true,
    );
}

pub fn cube(size: f32) -> BMesh {
    let h = (size * 0.5).abs().max(1e-6);
    let mut b = MeshBuilder::new();
    // Renderer Y-up. Winding is CCW seen from outside.
    let co = [
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ];
    for c in co {
        b.add_vert(c);
    }
    for face in [
        [0u32, 1, 5, 4], // bottom -Y
        [3, 7, 6, 2],    // top +Y
        [4, 5, 6, 7],    // front +Z
        [1, 0, 3, 2],    // back -Z
        [1, 2, 6, 5],    // right +X
        [0, 4, 7, 3],    // left -X
    ] {
        quad(&mut b, face[0], face[1], face[2], face[3]);
    }
    finish(b)
}

pub fn plane(size: f32) -> BMesh {
    let h = (size * 0.5).abs().max(1e-6);
    let mut b = MeshBuilder::new();
    for c in [[-h, 0.0, -h], [-h, 0.0, h], [h, 0.0, h], [h, 0.0, -h]] {
        b.add_vert(c);
    }
    quad(&mut b, 0, 1, 2, 3);
    finish(b)
}

/// Blender's circle defaults to no face (`fill_type='NOTHING'`).
pub fn circle(vertices: u32, radius: f32) -> BMesh {
    let n = vertices.max(3);
    let mut b = MeshBuilder::new();
    for i in 0..n {
        let theta = i as f32 / n as f32 * std::f32::consts::TAU;
        b.add_vert([radius * theta.cos(), 0.0, -radius * theta.sin()]);
    }
    for i in 0..n {
        b.add_edge(i, (i + 1) % n);
    }
    finish(b)
}

pub fn uv_sphere(segments: u32, rings: u32, radius: f32) -> BMesh {
    let segments = segments.max(3);
    let rings = rings.max(3);
    let mut b = MeshBuilder::new();
    let top = b.add_vert([0.0, radius, 0.0]);
    let mut ring_verts: Vec<Vec<u32>> = Vec::new();
    for ring in 1..rings {
        let phi = ring as f32 / rings as f32 * std::f32::consts::PI;
        let y = radius * phi.cos();
        let r = radius * phi.sin();
        let mut verts = Vec::new();
        for segment in 0..segments {
            let theta = segment as f32 / segments as f32 * std::f32::consts::TAU;
            verts.push(b.add_vert([r * theta.cos(), y, -r * theta.sin()]));
        }
        ring_verts.push(verts);
    }
    let bottom = b.add_vert([0.0, -radius, 0.0]);

    let uv_for = |segment: u32, ring: u32| -> [f32; 2] {
        [
            segment as f32 / segments as f32,
            1.0 - ring as f32 / rings as f32,
        ]
    };
    let first = &ring_verts[0];
    for segment in 0..segments {
        let next = (segment + 1) % segments;
        b.add_face_full(
            &[top, first[segment as usize], first[next as usize]],
            &[
                [0.5, 1.0],
                uv_for(segment, 1),
                uv_for(next, 1),
            ],
            false,
            0,
            true,
        );
    }
    for ring in 0..ring_verts.len() - 1 {
        let upper = &ring_verts[ring];
        let lower = &ring_verts[ring + 1];
        for segment in 0..segments {
            let next = (segment + 1) % segments;
            b.add_face_full(
                &[upper[segment as usize], lower[segment as usize], lower[next as usize], upper[next as usize]],
                &[
                    uv_for(segment, ring as u32 + 1),
                    uv_for(segment, ring as u32 + 2),
                    uv_for(next, ring as u32 + 2),
                    uv_for(next, ring as u32 + 1),
                ],
                false,
                0,
                true,
            );
        }
    }
    let last = ring_verts.last().unwrap();
    for segment in 0..segments {
        let next = (segment + 1) % segments;
        b.add_face_full(
            &[bottom, last[next as usize], last[segment as usize]],
            &[
                [0.5, 0.0],
                uv_for(next, rings - 1),
                uv_for(segment, rings - 1),
            ],
            false,
            0,
            true,
        );
    }
    finish(b)
}

pub fn ico_sphere(subdivisions: u32, radius: f32) -> BMesh {
    let subdivisions = subdivisions.clamp(1, 6);
    let t = (1.0 + 5.0_f32.sqrt()) / 2.0;
    let mut positions: Vec<Vec3> = vec![
        Vec3::new(-1.0, t, 0.0),
        Vec3::new(1.0, t, 0.0),
        Vec3::new(-1.0, -t, 0.0),
        Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t),
        Vec3::new(0.0, 1.0, t),
        Vec3::new(0.0, -1.0, -t),
        Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0),
        Vec3::new(t, 0.0, 1.0),
        Vec3::new(-t, 0.0, -1.0),
        Vec3::new(-t, 0.0, 1.0),
    ]
    .into_iter()
    .map(|v| v.normalize() * radius)
    .collect();
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    // Guarantee outward winding regardless of the table above.
    for face in &mut faces {
        let a = positions[face[0]];
        let b = positions[face[1]];
        let c = positions[face[2]];
        let normal = (b - a).cross(c - a);
        if normal.dot(a + b + c) < 0.0 {
            face.swap(1, 2);
        }
    }

    for _ in 1..subdivisions {
        let mut edge_midpoints: std::collections::HashMap<(usize, usize), usize> =
            std::collections::HashMap::new();
        let mut next_faces = Vec::new();
        for face in &faces {
            let mut mid = [0usize; 3];
            for i in 0..3 {
                let a = face[i];
                let b = face[(i + 1) % 3];
                let key = if a < b { (a, b) } else { (b, a) };
                let index = *edge_midpoints.entry(key).or_insert_with(|| {
                    let midpoint = (positions[a] + positions[b]).normalize() * radius;
                    positions.push(midpoint);
                    positions.len() - 1
                });
                mid[i] = index;
            }
            next_faces.push([face[0], mid[0], mid[2]]);
            next_faces.push([face[1], mid[1], mid[0]]);
            next_faces.push([face[2], mid[2], mid[1]]);
            next_faces.push([mid[0], mid[1], mid[2]]);
        }
        faces = next_faces;
    }

    let mut b = MeshBuilder::new();
    for p in positions {
        b.add_vert(p.to_array());
    }
    for face in faces {
        b.add_face_full(&[face[0] as u32, face[1] as u32, face[2] as u32], &[], false, 0, true);
    }
    finish(b)
}

pub fn cylinder(vertices: u32, radius: f32, depth: f32) -> BMesh {
    let n = vertices.max(3);
    let h = depth * 0.5;
    let mut b = MeshBuilder::new();
    let mut bottom = Vec::new();
    let mut top = Vec::new();
    for i in 0..n {
        let theta = i as f32 / n as f32 * std::f32::consts::TAU;
        let (s, c) = theta.sin_cos();
        bottom.push(b.add_vert([radius * c, -h, -radius * s]));
        top.push(b.add_vert([radius * c, h, -radius * s]));
    }
    for i in 0..n {
        let next = (i + 1) % n;
        b.add_face_full(
            &[bottom[i as usize], bottom[next as usize], top[next as usize], top[i as usize]],
            &[
                [i as f32 / n as f32, 0.0],
                [(i + 1) as f32 / n as f32, 0.0],
                [(i + 1) as f32 / n as f32, 1.0],
                [i as f32 / n as f32, 1.0],
            ],
            false,
            0,
            true,
        );
    }
    // N-gon caps, as Blender's cylinder with fill_type='NGON'.
    let mut cap_uvs = Vec::new();
    for i in 0..n {
        let theta = i as f32 / n as f32 * std::f32::consts::TAU;
        cap_uvs.push([0.5 + 0.5 * theta.cos(), 0.5 + 0.5 * theta.sin()]);
    }
    let bottom_loop: Vec<u32> = bottom.iter().copied().collect();
    b.add_face_full(&bottom_loop, &cap_uvs, false, 0, true);
    let mut top_loop = top.clone();
    top_loop.reverse();
    b.add_face_full(&top_loop, &cap_uvs, false, 0, true);
    finish(b)
}

pub fn cone(vertices: u32, radius1: f32, radius2: f32, depth: f32) -> BMesh {
    let n = vertices.max(3);
    let h = depth * 0.5;
    let mut b = MeshBuilder::new();
    let mut bottom = Vec::new();
    for i in 0..n {
        let theta = i as f32 / n as f32 * std::f32::consts::TAU;
        let (s, c) = theta.sin_cos();
        bottom.push(b.add_vert([radius1 * c, -h, -radius1 * s]));
    }
    let apex = if radius2 <= 1e-6 {
        Some(b.add_vert([0.0, h, 0.0]))
    } else {
        None
    };
    let mut top = Vec::new();
    if apex.is_none() {
        for i in 0..n {
            let theta = i as f32 / n as f32 * std::f32::consts::TAU;
            let (s, c) = theta.sin_cos();
            top.push(b.add_vert([radius2 * c, h, -radius2 * s]));
        }
    }
    for i in 0..n {
        let next = (i + 1) % n;
        match apex {
            Some(tip) => {
                b.add_face_full(
                    &[bottom[i as usize], bottom[next as usize], tip],
                    &[
                        [i as f32 / n as f32, 0.0],
                        [(i + 1) as f32 / n as f32, 0.0],
                        [(i as f32 + 0.5) / n as f32, 1.0],
                    ],
                    false,
                    0,
                    true,
                );
            }
            None => {
                b.add_face_full(
                    &[
                        bottom[i as usize],
                        bottom[next as usize],
                        top[next as usize],
                        top[i as usize],
                    ],
                    &[
                        [i as f32 / n as f32, 0.0],
                        [(i + 1) as f32 / n as f32, 0.0],
                        [(i + 1) as f32 / n as f32, 1.0],
                        [i as f32 / n as f32, 1.0],
                    ],
                    false,
                    0,
                    true,
                );
            }
        }
    }
    let mut cap_uvs = Vec::new();
    for i in 0..n {
        let theta = i as f32 / n as f32 * std::f32::consts::TAU;
        cap_uvs.push([0.5 + 0.5 * theta.cos(), 0.5 + 0.5 * theta.sin()]);
    }
    b.add_face_full(&bottom, &cap_uvs, false, 0, true);
    if !top.is_empty() {
        let mut top_loop = top.clone();
        top_loop.reverse();
        b.add_face_full(&top_loop, &cap_uvs, false, 0, true);
    }
    finish(b)
}

pub fn torus(
    major_segments: u32,
    minor_segments: u32,
    major_radius: f32,
    minor_radius: f32,
) -> BMesh {
    let major = major_segments.max(3);
    let minor = minor_segments.max(3);
    let mut b = MeshBuilder::new();
    let mut verts = Vec::new();
    for i in 0..major {
        let u = i as f32 / major as f32 * std::f32::consts::TAU;
        for j in 0..minor {
            let v = j as f32 / minor as f32 * std::f32::consts::TAU;
            let ring = major_radius + minor_radius * v.cos();
            verts.push(b.add_vert([
                ring * u.cos(),
                minor_radius * v.sin(),
                -ring * u.sin(),
            ]));
        }
    }
    let index = |i: u32, j: u32| -> u32 {
        verts[((i % major) * minor + (j % minor)) as usize]
    };
    for i in 0..major {
        for j in 0..minor {
            b.add_face_full(
                &[
                    index(i, j),
                    index(i + 1, j),
                    index(i + 1, j + 1),
                    index(i, j + 1),
                ],
                &[
                    [i as f32 / major as f32, j as f32 / minor as f32],
                    [(i + 1) as f32 / major as f32, j as f32 / minor as f32],
                    [(i + 1) as f32 / major as f32, (j + 1) as f32 / minor as f32],
                    [i as f32 / major as f32, (j + 1) as f32 / minor as f32],
                ],
                false,
                0,
                true,
            );
        }
    }
    finish(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid(mesh: &BMesh, label: &str) {
        let validation = mesh.validate();
        assert!(validation.is_valid(), "{label}: {:?}", validation.issues);
    }

    #[test]
    fn blender_default_counts() {
        let cube = cube(2.0);
        assert_eq!(cube.stats().verts, 8);
        assert_eq!(cube.stats().edges, 12);
        assert_eq!(cube.stats().faces, 6);
        assert_eq!(cube.stats().euler, 2);
        assert_valid(&cube, "cube");

        let plane = plane(2.0);
        assert_eq!(plane.stats().verts, 4);
        assert_eq!(plane.stats().faces, 1);
        assert_eq!(plane.stats().euler, 1);

        let circle = circle(32, 1.0);
        assert_eq!(circle.stats().verts, 32);
        assert_eq!(circle.stats().edges, 32);
        assert_eq!(circle.stats().faces, 0);

        let sphere = uv_sphere(32, 16, 1.0);
        assert_eq!(sphere.stats().verts, 482);
        assert_eq!(sphere.stats().edges, 992);
        assert_eq!(sphere.stats().faces, 512);
        assert_eq!(sphere.stats().euler, 2);
        assert_valid(&sphere, "uv sphere");

        let ico = ico_sphere(2, 1.0);
        assert_eq!(ico.stats().verts, 42);
        assert_eq!(ico.stats().edges, 120);
        assert_eq!(ico.stats().faces, 80);
        assert_eq!(ico.stats().euler, 2);
        assert_valid(&ico, "ico sphere");

        let cylinder = cylinder(32, 1.0, 2.0);
        assert_eq!(cylinder.stats().verts, 64);
        assert_eq!(cylinder.stats().edges, 96);
        assert_eq!(cylinder.stats().faces, 34);
        assert_eq!(cylinder.stats().euler, 2);
        assert_valid(&cylinder, "cylinder");

        let cone = cone(32, 1.0, 0.0, 2.0);
        assert_eq!(cone.stats().verts, 33);
        assert_eq!(cone.stats().edges, 64);
        assert_eq!(cone.stats().faces, 33);
        assert_eq!(cone.stats().euler, 2);
        assert_valid(&cone, "cone");

        let torus = torus(48, 12, 1.0, 0.25);
        assert_eq!(torus.stats().verts, 576);
        assert_eq!(torus.stats().edges, 1152);
        assert_eq!(torus.stats().faces, 576);
        assert_eq!(torus.stats().euler, 0);
        assert_valid(&torus, "torus");
    }

    #[test]
    fn cube_faces_point_outward() {
        let cube = cube(2.0);
        for face in 0..cube.faces.len() {
            let center = cube.face_center(face);
            assert!(
                cube.face_normal(face).dot(center) > 0.0,
                "face {face} points inward"
            );
        }
    }
}
