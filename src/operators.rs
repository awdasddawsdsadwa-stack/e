//! Blender-style mesh operators on [`BMesh`].
//!
//! Each operator consumes the current selection and returns a rebuilt mesh.
//! Operators that need a selection report which tool fixes the problem rather
//! than guessing, matching the MCP error contract.

use crate::bmesh::{weld, BMFace, BMesh, MeshBuilder, SelectMode};
use glam::Vec3;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default)]
pub struct OpResult {
    pub warnings: Vec<String>,
    pub note: Option<String>,
}

impl OpResult {
    pub fn ok() -> Self {
        Self::default()
    }

    pub fn with_note(note: impl Into<String>) -> Self {
        Self {
            warnings: Vec::new(),
            note: Some(note.into()),
        }
    }
}

fn v3(co: [f32; 3]) -> Vec3 {
    Vec3::from(co)
}

fn selected_faces(mesh: &BMesh) -> Vec<usize> {
    mesh.faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.selected)
        .map(|(i, _)| i)
        .collect()
}

fn selected_edges(mesh: &BMesh) -> Vec<usize> {
    mesh.edges
        .iter()
        .enumerate()
        .filter(|(_, e)| e.selected)
        .map(|(i, _)| i)
        .collect()
}

fn selected_verts(mesh: &BMesh) -> Vec<usize> {
    mesh.verts
        .iter()
        .enumerate()
        .filter(|(_, v)| v.selected)
        .map(|(i, _)| i)
        .collect()
}

pub fn selection_counts(mesh: &BMesh) -> (usize, usize, usize) {
    (
        mesh.verts.iter().filter(|v| v.selected).count(),
        mesh.edges.iter().filter(|e| e.selected).count(),
        mesh.faces.iter().filter(|f| f.selected).count(),
    )
}

/// Propagate selection between vertices, edges and faces according to `mode`.
pub fn sync_selection(mesh: &mut BMesh, mode: SelectMode) {
    mesh.select_mode = mode;
    match mode {
        SelectMode::Face => {
            let faces: Vec<usize> = mesh
                .faces
                .iter()
                .enumerate()
                .filter(|(_, f)| f.selected)
                .map(|(i, _)| i)
                .collect();
            for vert in &mut mesh.verts {
                vert.selected = false;
            }
            for edge in &mut mesh.edges {
                edge.selected = false;
            }
            for fi in faces {
                for lp in &mesh.faces[fi].loops {
                    mesh.verts[lp.vert as usize].selected = true;
                    mesh.edges[lp.edge as usize].selected = true;
                }
            }
        }
        SelectMode::Edge => {
            let edges: Vec<usize> = selected_edges(mesh);
            for vert in &mut mesh.verts {
                vert.selected = false;
            }
            for face in &mut mesh.faces {
                face.selected = false;
            }
            for ei in &edges {
                let e = &mesh.edges[*ei];
                mesh.verts[e.v[0] as usize].selected = true;
                mesh.verts[e.v[1] as usize].selected = true;
            }
            for fi in 0..mesh.faces.len() {
                let all = mesh.faces[fi].loops.iter().all(|l| {
                    mesh.edges[l.edge as usize].selected
                });
                mesh.faces[fi].selected = all;
            }
        }
        SelectMode::Vertex => {
            let verts: Vec<usize> = selected_verts(mesh);
            for edge in &mut mesh.edges {
                edge.selected = mesh.verts[edge.v[0] as usize].selected
                    && mesh.verts[edge.v[1] as usize].selected;
            }
            for fi in 0..mesh.faces.len() {
                let all = mesh.faces[fi]
                    .loops
                    .iter()
                    .all(|l| mesh.verts[l.vert as usize].selected);
                mesh.faces[fi].selected = all;
            }
            let _ = verts;
        }
    }
}

pub fn set_selection_all(mesh: &mut BMesh, mode: SelectMode, selected: bool) {
    for vert in &mut mesh.verts {
        vert.selected = selected;
    }
    for edge in &mut mesh.edges {
        edge.selected = selected;
    }
    for face in &mut mesh.faces {
        face.selected = selected;
    }
    sync_selection(mesh, mode);
}

pub fn clear_selection(mesh: &mut BMesh, mode: SelectMode) {
    set_selection_all(mesh, mode, false);
}

pub fn select_indices(
    mesh: &mut BMesh,
    mode: SelectMode,
    indices: &[usize],
    select: bool,
) -> Result<(), String> {
    let limit = match mode {
        SelectMode::Vertex => mesh.verts.len(),
        SelectMode::Edge => mesh.edges.len(),
        SelectMode::Face => mesh.faces.len(),
    };
    for &index in indices {
        if index >= limit {
            return Err(format!(
                "{} index {index} is out of range; the mesh has {limit} {}. Call mesh_get_topology.",
                match mode {
                    SelectMode::Vertex => "Vertex",
                    SelectMode::Edge => "Edge",
                    SelectMode::Face => "Face",
                },
                match mode {
                    SelectMode::Vertex => "vertices",
                    SelectMode::Edge => "edges",
                    SelectMode::Face => "faces",
                }
            ));
        }
    }
    for &index in indices {
        match mode {
            SelectMode::Vertex => mesh.verts[index].selected = select,
            SelectMode::Edge => mesh.edges[index].selected = select,
            SelectMode::Face => mesh.faces[index].selected = select,
        }
    }
    sync_selection(mesh, mode);
    Ok(())
}

// ---------------------------------------------------------------------------
// Extrude / inset
// ---------------------------------------------------------------------------

fn copy_edge_attributes(src: &BMesh, builder: &mut MeshBuilder, map: &[Option<u32>]) {
    for edge in &src.edges {
        let (Some(a), Some(b)) = (map[edge.v[0] as usize], map[edge.v[1] as usize]) else {
            continue;
        };
        let index = builder.add_edge(a, b) as usize;
        let dst = &mut builder.mesh.edges[index];
        dst.sharp = edge.sharp;
        dst.seam = edge.seam;
    }
}

fn add_face_copy(
    builder: &mut MeshBuilder,
    face: &BMFace,
    verts: &[u32],
    uvs: &[[f32; 2]],
) -> u32 {
    builder.add_face_full(verts, uvs, face.smooth, face.material, face.selected)
}

/// Extrude the selected region, duplicating boundary vertices and stitching side
/// walls. A translated single cube face yields V12 E20 F10.
pub fn extrude_region(
    mesh: &mut BMesh,
    translate: Vec3,
    move_along_normal: f32,
) -> Result<OpResult, String> {
    let faces = selected_faces(mesh);
    let mode = mesh.select_mode;
    if faces.is_empty() {
        if mode == SelectMode::Vertex {
            return Err(
                "Extrude needs at least one selected edge or face. Call mesh_select with mode=\"edge\" or mode=\"face\", by=\"all\"."
                    .into(),
            );
        }
        let edges = selected_edges(mesh);
        if edges.is_empty() {
            return Err(
                "Nothing is selected. Call mesh_select with by=\"all\" or by=\"index\" first."
                    .into(),
            );
        }
        // Edge extrude: duplicate each selected edge and bridge with a quad.
        // Edge extrude: duplicate each selected edge's vertices once, keep all
        // faces, and bridge every selected edge with a quad.
        let mut builder = MeshBuilder::new();
        for vert in &mesh.verts {
            builder.add_vert(vert.co);
        }
        let mut dup: Vec<Option<u32>> = vec![None; mesh.verts.len()];
        for &ei in &edges {
            for &v in &mesh.edges[ei].v {
                if dup[v as usize].is_none() {
                    let co = v3(mesh.verts[v as usize].co) + translate;
                    dup[v as usize] = Some(builder.add_vert_selected(co.to_array(), true));
                }
            }
        }
        for face in &mesh.faces {
            let verts: Vec<u32> = face.loops.iter().map(|l| l.vert).collect();
            let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
            add_face_copy(&mut builder, face, &verts, &uvs);
        }
        for ei in edges {
            let [a, b] = mesh.edges[ei].v;
            let an = dup[a as usize].unwrap();
            let bn = dup[b as usize].unwrap();
            let mut quad = [a, b, bn, an];
            if let Some(owner) = mesh.edge_faces(ei as u32).first() {
                let loops = &mesh.faces[*owner].loops;
                let n = loops.len();
                let forward = (0..n).any(|i| {
                    loops[i].vert == a && loops[(i + 1) % n].vert == b
                });
                if !forward {
                    quad = [b, a, an, bn];
                }
            }
            builder.add_face_full(&quad, &[], false, 0, true);
        }
        let mut out = builder.finish();
        sync_selection(&mut out, SelectMode::Face);
        *mesh = out;
        return Ok(OpResult::ok());
    }

    let mut region_normal = Vec3::ZERO;
    let mut dup: HashMap<u32, u32> = HashMap::new();
    for &fi in &faces {
        region_normal += mesh.face_normal(fi) * mesh.face_area(fi).max(1e-9);
    }
    region_normal = if region_normal.length_squared() > 1e-20 {
        region_normal.normalize()
    } else {
        Vec3::Y
    };
    let offset = translate + region_normal * move_along_normal;

    let selected: HashSet<usize> = faces.iter().copied().collect();
    let selected_vertex_count = {
        let mut set = HashSet::new();
        for &fi in &faces {
            for lp in &mesh.faces[fi].loops {
                set.insert(lp.vert);
            }
        }
        set.len()
    };
    let mut builder = MeshBuilder::new();
    for vert in &mesh.verts {
        builder.add_vert(vert.co);
    }
    let mut face_uses = HashSet::new();
    for &fi in &faces {
        for lp in &mesh.faces[fi].loops {
            face_uses.insert(lp.vert);
        }
    }
    for vert in face_uses {
        let index = builder.add_vert_selected(
            (v3(mesh.verts[vert as usize].co) + offset).to_array(),
            true,
        );
        dup.insert(vert, index);
    }
    let original_map: Vec<Option<u32>> = (0..mesh.verts.len())
        .map(|i| Some(i as u32))
        .collect();

    // Unselected faces keep the original vertices.
    for (fi, face) in mesh.faces.iter().enumerate() {
        if selected.contains(&fi) {
            continue;
        }
        let verts: Vec<u32> = face
            .loops
            .iter()
            .map(|lp| original_map[lp.vert as usize].unwrap())
            .collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        let mut copied = face.clone();
        copied.selected = false;
        add_face_copy(&mut builder, &copied, &verts, &uvs);
    }

    // Extruded top faces.
    for &fi in &faces {
        let face = &mesh.faces[fi];
        let verts: Vec<u32> = face.loops.iter().map(|l| dup[&l.vert]).collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        let mut copied = face.clone();
        copied.selected = true;
        add_face_copy(&mut builder, &copied, &verts, &uvs);
    }

    // Side walls on the region boundary.
    let selected_faces_set: HashSet<usize> = faces.iter().copied().collect();
    for &fi in &faces {
        let face = &mesh.faces[fi];
        let n = face.loops.len();
        for i in 0..n {
            let edge = face.loops[i].edge;
            let neighbours = mesh.edge_faces(edge);
            let selected_neighbours = neighbours
                .iter()
                .filter(|f| selected_faces_set.contains(f))
                .count();
            if selected_neighbours != 1 {
                continue;
            }
            let a = face.loops[i].vert;
            let b = face.loops[(i + 1) % n].vert;
            let an = *dup.get(&a).unwrap();
            let bn = *dup.get(&b).unwrap();
            builder.add_face_full(&[a, b, bn, an], &[], false, 0, true);
        }
    }

    let mut out = builder.finish();
    sync_selection(&mut out, SelectMode::Face);
    *mesh = out;
    let mut result = OpResult::ok();
    result.note = Some(format!(
        "extruded {selected_vertex_count} vertices along the region normal"
    ));
    Ok(result)
}

/// Inset the selected region as one island: new inner boundary vertices, ring
/// quads around the outside, interior vertices untouched.
pub fn inset_region(
    mesh: &mut BMesh,
    thickness: f32,
    depth: f32,
    use_even_offset: bool,
) -> Result<OpResult, String> {
    let faces = selected_faces(mesh);
    if faces.is_empty() {
        return Err(
            "Inset needs selected faces. Call mesh_select with mode=\"face\", by=\"all\" or by=\"index\"."
                .into(),
        );
    }
    if thickness.abs() < 1e-8 && depth.abs() < 1e-8 {
        return Err("Inset thickness and depth are both zero; set thickness to a positive number.".into());
    }
    let selected: HashSet<usize> = faces.iter().copied().collect();

    // Boundary edges of the region, with the face that owns them.
    let mut boundary: Vec<(usize, usize, u32, u32)> = Vec::new(); // face, loop, a, b
    for &fi in &faces {
        let face = &mesh.faces[fi];
        for i in 0..face.loops.len() {
            let edge = face.loops[i].edge;
            let owners = mesh.edge_faces(edge);
            if owners.iter().filter(|f| selected.contains(f)).count() == 1 {
                boundary.push((
                    fi,
                    i,
                    face.loops[i].vert,
                    face.loops[(i + 1) % face.loops.len()].vert,
                ));
            }
        }
    }
    if boundary.is_empty() {
        return Err(
            "The selected region has no boundary (it is a closed shell), so there is nothing to inset."
                .into(),
        );
    }

    let mut inward: HashMap<u32, Vec3> = HashMap::new();
    let mut inward_units: HashMap<u32, Vec<Vec3>> = HashMap::new();
    let mut region_normal = Vec3::ZERO;
    for &fi in &faces {
        region_normal += mesh.face_normal(fi);
    }
    region_normal = if region_normal.length_squared() > 1e-20 {
        region_normal.normalize()
    } else {
        Vec3::Y
    };

    for &(fi, _li, a, b) in &boundary {
        let normal = mesh.face_normal(fi);
        let edge_dir = (v3(mesh.verts[b as usize].co) - v3(mesh.verts[a as usize].co))
            .normalize_or_zero();
        let dir = normal.cross(edge_dir);
        *inward.entry(a).or_insert(Vec3::ZERO) += dir;
        *inward.entry(b).or_insert(Vec3::ZERO) += dir;
        inward_units.entry(a).or_default().push(dir);
        inward_units.entry(b).or_default().push(dir);
    }

    let mut builder = MeshBuilder::new();
    for vert in &mesh.verts {
        builder.add_vert_selected(vert.co, false);
    }
    let mut inner: HashMap<u32, u32> = HashMap::new();
    for (vert, sum) in &inward {
        let mut direction = *sum;
        if direction.length_squared() < 1e-20 {
            direction = region_normal;
        }
        direction = direction.normalize();
        let mut scale = thickness;
        if use_even_offset {
            if let Some(units) = inward_units.get(vert) {
                let min_dot = units
                    .iter()
                    .map(|u| direction.dot(*u))
                    .fold(f32::INFINITY, f32::min);
                if min_dot > 0.2 {
                    scale = thickness / min_dot;
                }
            }
        } else {
            scale = thickness;
        }
        let co = v3(mesh.verts[*vert as usize].co) + direction * scale + region_normal * depth;
        let index = builder.add_vert_selected(co.to_array(), true);
        inner.insert(*vert, index);
    }

    for (fi, face) in mesh.faces.iter().enumerate() {
        let verts: Vec<u32> = face
            .loops
            .iter()
            .map(|l| {
                if selected.contains(&fi) {
                    *inner.get(&l.vert).unwrap_or(&l.vert)
                } else {
                    l.vert
                }
            })
            .collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        let mut copied = face.clone();
        copied.selected = selected.contains(&fi);
        add_face_copy(&mut builder, &copied, &verts, &uvs);
    }

    for &(fi, _li, a, b) in &boundary {
        let ai = *inner.get(&a).unwrap();
        let bi = *inner.get(&b).unwrap();
        let face = &mesh.faces[fi];
        builder.add_face_full(
            &[a, b, bi, ai],
            &[],
            face.smooth,
            face.material,
            true,
        );
    }

    let mut out = builder.finish();
    sync_selection(&mut out, SelectMode::Face);
    *mesh = out;
    Ok(OpResult::with_note(format!(
        "inset {} boundary edges by {thickness:.4} m",
        boundary.len()
    )))
}

// ---------------------------------------------------------------------------
// Bevel
// ---------------------------------------------------------------------------

/// Chamfer every edge of the mesh. Partial edge bevels are not supported yet and
/// return an explanatory error instead of creating non-manifold geometry.
pub fn bevel_edges(
    mesh: &mut BMesh,
    offset: f32,
    segments: u32,
    affect: &str,
) -> Result<OpResult, String> {
    if offset <= 0.0 || !offset.is_finite() {
        return Err("Bevel offset must be greater than 0 metres.".into());
    }
    let mut warnings = Vec::new();
    if segments != 1 {
        warnings.push(format!(
            "segments={segments} requested; this build currently produces a single chamfer segment. Call mesh_bevel with segments=1 or use modifier_add subdivision_surface for rounded forms."
        ));
    }
    let affect_upper = affect.to_ascii_uppercase();
    if affect_upper == "VERTICES" {
        bevel_vertices(mesh, offset)?;
        return Ok(OpResult {
            warnings,
            note: Some("beveled selected vertices".into()),
        });
    }
    if affect_upper != "EDGES" {
        return Err("Bevel affect must be \"EDGES\" or \"VERTICES\".".into());
    }

    let selected = selected_edges(mesh);
    if selected.is_empty() {
        return Err(
            "Bevel has no selected edges. Call mesh_select with mode=\"edge\", by=\"all\" before mesh_bevel."
                .into(),
        );
    }
    if selected.len() != mesh.edges.len() {
        return Err(format!(
            "Partial edge bevel is not supported yet: {} of {} edges are selected. Select all edges (mesh_select mode=\"edge\", by=\"all\") or use modifier_add bevel. Call mesh_get_topology to inspect edges.",
            selected.len(),
            mesh.edges.len()
        ));
    }
    bevel_all_edges(mesh, offset)?;
    Ok(OpResult {
        warnings,
        note: Some(format!("beveled all {} edges", mesh.edges.len())),
    })
}

pub fn bevel_all_edges(mesh: &mut BMesh, offset: f32) -> Result<(), String> {
    let threshold = offset.max(1e-6);
    let mut builder = MeshBuilder::new();
    // One new vertex per face corner.
    let mut corner: Vec<Vec<u32>> = Vec::with_capacity(mesh.faces.len());
    for face in &mesh.faces {
        let n = face.loops.len();
        let mut row = Vec::with_capacity(n);
        for i in 0..n {
            let v = v3(mesh.verts[face.loops[i].vert as usize].co);
            let prev = v3(mesh.verts[face.loops[(i + n - 1) % n].vert as usize].co);
            let next = v3(mesh.verts[face.loops[(i + 1) % n].vert as usize].co);
            let mut co = v;
            if (prev - v).length_squared() > 1e-20 {
                co += (prev - v).normalize() * threshold;
            }
            if (next - v).length_squared() > 1e-20 {
                co += (next - v).normalize() * threshold;
            }
            row.push(builder.add_vert(co.to_array()));
        }
        corner.push(row);
    }

    // Shrunken original faces.
    for (fi, face) in mesh.faces.iter().enumerate() {
        let verts: Vec<u32> = corner[fi].clone();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        let mut copied = face.clone();
        copied.selected = false;
        add_face_copy(&mut builder, &copied, &verts, &uvs);
    }

    // One quad per original edge.
    for (ei, _edge) in mesh.edges.iter().enumerate() {
        let owners = mesh.edge_faces(ei as u32);
        if owners.len() != 2 {
            continue;
        }
        let f1 = owners[0];
        let f2 = owners[1];
        let find = |face: usize| -> Option<usize> {
            mesh.faces[face]
                .loops
                .iter()
                .position(|l| l.edge == ei as u32)
        };
        let (Some(i1), Some(i2)) = (find(f1), find(f2)) else {
            continue;
        };
        let n1 = mesh.faces[f1].loops.len();
        let n2 = mesh.faces[f2].loops.len();
        let a1 = corner[f1][i1];
        let b1 = corner[f1][(i1 + 1) % n1];
        let a2 = corner[f2][i2];
        let b2 = corner[f2][(i2 + 1) % n2];
        let smooth = mesh.faces[f1].smooth && mesh.faces[f2].smooth;
        let material = mesh.faces[f1].material;
        // The second face traverses the edge in the opposite direction, so
        // walk f2's copy from its b corner back to its a corner to keep the
        // chamfer facing outward.
        builder.add_face_full(&[a1, b2, a2, b1], &[], smooth, material, false);
    }

    // One cap per original vertex.
    for v in 0..mesh.verts.len() {
        let fan = mesh.vertex_fan(v as u32);
        if fan.len() < 3 {
            continue;
        }
        let mut verts = Vec::with_capacity(fan.len());
        let mut normal_sum = Vec3::ZERO;
        for &(fi, ci) in &fan {
            verts.push(corner[fi][ci]);
            normal_sum += mesh.face_normal(fi);
        }
        let a = v3(builder.mesh.verts[verts[0] as usize].co);
        let b = v3(builder.mesh.verts[verts[1] as usize].co);
        let c = v3(builder.mesh.verts[verts[2] as usize].co);
        let normal = (b - a).cross(c - a);
        if normal.dot(normal_sum) < 0.0 {
            verts.reverse();
        }
        let smooth = fan.iter().all(|(fi, _)| mesh.faces[*fi].smooth);
        builder.add_face_full(&verts, &[], smooth, 0, false);
    }

    let mut out = builder.finish();
    set_selection_all(&mut out, SelectMode::Face, true);
    out.select_mode = mesh.select_mode;
    *mesh = out;
    Ok(())
}

/// Vertex bevel: cut every selected corner with a plane and cap the hole.
pub fn bevel_vertices(mesh: &mut BMesh, offset: f32) -> Result<(), String> {
    let vertices = selected_verts(mesh);
    if vertices.is_empty() {
        return Err(
            "Vertex bevel has no selected vertices. Call mesh_select with mode=\"vertex\", by=\"all\"."
                .into(),
        );
    }
    let selected: HashSet<u32> = vertices.iter().map(|v| *v as u32).collect();
    let mut builder = MeshBuilder::new();
    // Copy every vertex, then one point per selected vertex/incident edge.
    let mut base = Vec::with_capacity(mesh.verts.len());
    for vert in &mesh.verts {
        base.push(builder.add_vert(vert.co));
    }
    let mut points: HashMap<(u32, u32), u32> = HashMap::new();
    for &v in &selected {
        for &edge in &mesh.vertex_edges(v) {
            let other = if mesh.edges[edge as usize].v[0] == v {
                mesh.edges[edge as usize].v[1]
            } else {
                mesh.edges[edge as usize].v[0]
            };
            let dir = v3(mesh.verts[other as usize].co) - v3(mesh.verts[v as usize].co);
            let co = v3(mesh.verts[v as usize].co)
                + dir.normalize_or_zero() * offset.min(dir.length() * 0.499);
            points.insert((v, edge), builder.add_vert(co.to_array()));
        }
    }

    for face in &mesh.faces {
        let n = face.loops.len();
        let mut verts = Vec::new();
        for i in 0..n {
            let v = face.loops[i].vert;
            if selected.contains(&v) {
                let prev_edge = face.loops[(i + n - 1) % n].edge;
                let next_edge = face.loops[i].edge;
                verts.push(*points.get(&(v, prev_edge)).unwrap());
                verts.push(*points.get(&(v, next_edge)).unwrap());
            } else {
                verts.push(base[v as usize]);
            }
        }
        let uvs: Vec<[f32; 2]> = face
            .loops
            .iter()
            .flat_map(|l| [l.uv, l.uv])
            .take(verts.len())
            .collect();
        let uvs = if verts.len() == face.loops.len() {
            face.loops.iter().map(|l| l.uv).collect()
        } else {
            uvs
        };
        let mut copied = face.clone();
        copied.selected = false;
        add_face_copy(&mut builder, &copied, &verts, &uvs);
    }

    for &v in &selected {
        let fan = mesh.vertex_fan(v);
        if fan.len() < 3 {
            continue;
        }
        let mut verts = Vec::new();
        let mut normal_sum = Vec3::ZERO;
        for &(fi, ci) in &fan {
            let lp = &mesh.faces[fi].loops[ci];
            verts.push(*points.get(&(v, lp.edge)).unwrap());
            normal_sum += mesh.face_normal(fi);
        }
        let a = v3(builder.mesh.verts[verts[0] as usize].co);
        let b = v3(builder.mesh.verts[verts[1] as usize].co);
        let c = v3(builder.mesh.verts[verts[2] as usize].co);
        let normal = (b - a).cross(c - a);
        if normal.dot(normal_sum) < 0.0 {
            verts.reverse();
        }
        builder.add_face_full(&verts, &[], false, 0, false);
    }

    let mut out = builder.finish();
    set_selection_all(&mut out, SelectMode::Face, true);
    *mesh = out;
    Ok(())
}

// ---------------------------------------------------------------------------
// Loop cut
// ---------------------------------------------------------------------------

/// Split the quad ring through `edge_index` with `number_cuts` cuts. A single cut
/// through a cube edge yields V12 E20 F10.
pub fn loop_cut(mesh: &mut BMesh, edge_index: Option<usize>, number_cuts: u32) -> Result<OpResult, String> {
    let number_cuts = number_cuts.clamp(1, 16);
    let start_edge = match edge_index {
        Some(index) => {
            if index >= mesh.edges.len() {
                return Err(format!(
                    "Edge {index} is out of range; the mesh has {} edges. Call mesh_get_topology.",
                    mesh.edges.len()
                ));
            }
            index
        }
        None => {
            let selected = selected_edges(mesh);
            *selected.first().ok_or_else(|| {
                "Loop cut needs an edge. Pass edge_index or select one with mesh_select mode=\"edge\", by=\"index\"."
                    .to_string()
            })?
        }
    };
    if mesh.edge_faces(start_edge as u32).len() != 2 {
        return Err(format!(
            "Edge {start_edge} does not have exactly two adjacent faces. Loop cut needs a manifold quad ring; call mesh_get_topology."
        ));
    }

    // Walk the quad strip through the edge's opposite edges. The faces in the
    // strip are the ones the cut passes through; the unique edges between them
    // are the edges that receive new vertices.
    let start_face = mesh.edge_faces(start_edge as u32)[0];
    let mut ring_faces: Vec<usize> = Vec::new();
    let mut ring_edges: Vec<usize> = vec![start_edge];
    let mut current_face = start_face;
    let mut enter_edge = start_edge;
    loop {
        if ring_faces.len() > mesh.faces.len() {
            return Err("Could not close the loop-cut ring; the quad strip is broken.".into());
        }
        let face = &mesh.faces[current_face];
        if face.loops.len() != 4 {
            return Err(format!(
                "Face {current_face} has {} sides; loop cut requires quads. Use mesh_subdivide or rebuild the mesh with quads. Call mesh_get_topology.",
                face.loops.len()
            ));
        }
        if ring_faces.contains(&current_face) {
            break;
        }
        let Some(loop_index) = face.loops.iter().position(|l| l.edge == enter_edge as u32) else {
            break;
        };
        ring_faces.push(current_face);
        let opposite = face.loops[(loop_index + 2) % 4].edge as usize;
        if !ring_edges.contains(&opposite) {
            ring_edges.push(opposite);
        }
        let next_face = mesh
            .edge_faces(opposite as u32)
            .into_iter()
            .find(|f| *f != current_face);
        match next_face {
            Some(next) if next != start_face => {
                current_face = next;
                enter_edge = opposite;
            }
            _ => break,
        }
    }
    if ring_faces.is_empty() {
        return Err("Could not build a quad ring through that edge.".into());
    }

    let mut builder = MeshBuilder::new();
    for vert in &mesh.verts {
        builder.add_vert(vert.co);
    }

    // Cut points per ring edge, ordered along the edge's stored direction.
    let mut cuts: HashMap<usize, Vec<u32>> = HashMap::new();
    for &edge in &ring_edges {
        let e = &mesh.edges[edge];
        let a = v3(mesh.verts[e.v[0] as usize].co);
        let b = v3(mesh.verts[e.v[1] as usize].co);
        let mut list = Vec::new();
        for cut in 1..=number_cuts {
            let t = cut as f32 / (number_cuts + 1) as f32;
            list.push(builder.add_vert_selected((a.lerp(b, t)).to_array(), true));
        }
        cuts.insert(edge, list);
    }

    let ring_set: HashSet<usize> = ring_faces.iter().copied().collect();
    for (fi, face) in mesh.faces.iter().enumerate() {
        if ring_set.contains(&fi) {
            continue;
        }
        let verts: Vec<u32> = face.loops.iter().map(|l| l.vert).collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        add_face_copy(&mut builder, face, &verts, &uvs);
    }

    let mut cross_edges = Vec::new();
    let cuts_along = |edge: usize, from: u32| -> Vec<u32> {
        let mut list = cuts[&edge].clone();
        if mesh.edges[edge].v[0] != from {
            list.reverse();
        }
        list
    };
    for &fi in &ring_faces {
        let face = &mesh.faces[fi];
        let mut edges_on_face = Vec::new();
        for &edge in &ring_edges {
            if let Some(index) = face.loops.iter().position(|l| l.edge == edge as u32) {
                edges_on_face.push((edge, index));
            }
        }
        if edges_on_face.len() != 2 {
            continue;
        }
        let (e1, i1) = edges_on_face[0];
        let (e2, i2) = edges_on_face[1];
        let a = face.loops[i1].vert;
        let b = face.loops[(i1 + 1) % 4].vert;
        let c = face.loops[i2].vert;
        let d = face.loops[(i2 + 1) % 4].vert;
        let mut p = vec![a];
        p.extend(cuts_along(e1, a));
        p.push(b);
        let mut q = vec![d];
        q.extend(cuts_along(e2, d));
        q.push(c);
        for k in 0..=number_cuts as usize {
            builder.add_face_full(
                &[p[k], p[k + 1], q[k + 1], q[k]],
                &[],
                face.smooth,
                face.material,
                true,
            );
            if k < number_cuts as usize {
                let ce = builder.add_edge(p[k + 1], q[k + 1]);
                cross_edges.push(ce);
            }
        }
    }

    let mut out = builder.finish();
    for edge in &mut out.edges {
        edge.selected = false;
    }
    for edge in cross_edges {
        if (edge as usize) < out.edges.len() {
            out.edges[edge as usize].selected = true;
        }
    }
    out.select_mode = SelectMode::Edge;
    for face in &mut out.faces {
        face.selected = false;
    }
    sync_selection(&mut out, SelectMode::Edge);
    *mesh = out;
    Ok(OpResult::with_note(format!(
        "cut {} faces with {number_cuts} loop cut(s)",
        ring_faces.len()
    )))
}

// ---------------------------------------------------------------------------
// Subdivide (simple, grid for quads)
// ---------------------------------------------------------------------------

pub fn subdivide(mesh: &mut BMesh, number_cuts: u32) -> Result<OpResult, String> {
    let number_cuts = number_cuts.clamp(1, 16);
    let faces = selected_faces(mesh);
    if faces.is_empty() {
        return Err(
            "Subdivide needs selected faces. Call mesh_select with mode=\"face\", by=\"all\" or by=\"index\"."
                .into(),
        );
    }
    let mut warnings = Vec::new();
    let selected: HashSet<usize> = faces.iter().copied().collect();

    // Split every edge used by a selected face into number_cuts+1 segments.
    let mut edge_points: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut builder = MeshBuilder::new();
    let mut map: Vec<Option<u32>> = (0..mesh.verts.len()).map(|i| Some(i as u32)).collect();
    for vert in &mesh.verts {
        builder.add_vert(vert.co);
    }
    let mut seen_edges = HashSet::new();
    for &fi in &faces {
        for lp in &mesh.faces[fi].loops {
            let edge = lp.edge as usize;
            if !seen_edges.insert(edge) {
                continue;
            }
            let e = &mesh.edges[edge];
            let a = v3(mesh.verts[e.v[0] as usize].co);
            let b = v3(mesh.verts[e.v[1] as usize].co);
            let mut points = Vec::new();
            for cut in 1..=number_cuts {
                let t = cut as f32 / (number_cuts + 1) as f32;
                points.push(builder.add_vert_selected(a.lerp(b, t).to_array(), true));
            }
            edge_points.insert(edge, points);
        }
    }

    // Unselected faces.
    for (fi, face) in mesh.faces.iter().enumerate() {
        if selected.contains(&fi) {
            continue;
        }
        let verts: Vec<u32> = face.loops.iter().map(|l| l.vert).collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        add_face_copy(&mut builder, face, &verts, &uvs);
    }

    for &fi in &faces {
        let face = &mesh.faces[fi];
        if face.loops.len() == 4 {
            let n = number_cuts as usize;
            // Build a (n+2)x(n+2) grid on the bilinear quad.
            let v = [
                v3(mesh.verts[face.loops[0].vert as usize].co),
                v3(mesh.verts[face.loops[1].vert as usize].co),
                v3(mesh.verts[face.loops[2].vert as usize].co),
                v3(mesh.verts[face.loops[3].vert as usize].co),
            ];
            let vids = [
                face.loops[0].vert,
                face.loops[1].vert,
                face.loops[2].vert,
                face.loops[3].vert,
            ];
            let edge_points_from = |edge: usize, from: u32| -> Vec<u32> {
                let mut list = edge_points.get(&edge).cloned().unwrap_or_default();
                if mesh.edges[edge].v[0] != from {
                    list.reverse();
                }
                list
            };
            let e0 = face.loops[0].edge as usize;
            let e1 = face.loops[1].edge as usize;
            let e2 = face.loops[2].edge as usize;
            let e3 = face.loops[3].edge as usize;
            let p01 = edge_points_from(e0, vids[0]);
            let p12 = edge_points_from(e1, vids[1]);
            let p23 = edge_points_from(e2, vids[3]); // v3 -> v2
            let p30 = edge_points_from(e3, vids[0]); // v0 -> v3
            let mut grid: Vec<Vec<u32>> = Vec::with_capacity(n + 2);
            for j in 0..=n + 1 {
                let mut row = Vec::with_capacity(n + 2);
                for i in 0..=n + 1 {
                    let co = if j == 0 {
                        if i == 0 {
                            v[0]
                        } else if i == n + 1 {
                            v[1]
                        } else {
                            v3(builder.mesh.verts[p01[i - 1] as usize].co)
                        }
                    } else if i == n + 1 {
                        if j == 0 {
                            v[1]
                        } else if j == n + 1 {
                            v[2]
                        } else {
                            v3(builder.mesh.verts[p12[j - 1] as usize].co)
                        }
                    } else if j == n + 1 {
                        if i == n + 1 {
                            v[2]
                        } else if i == 0 {
                            v[3]
                        } else {
                            v3(builder.mesh.verts[p23[i - 1] as usize].co)
                        }
                    } else if i == 0 {
                        if j == 0 {
                            v[0]
                        } else if j == n + 1 {
                            v[3]
                        } else {
                            v3(builder.mesh.verts[p30[j - 1] as usize].co)
                        }
                    } else {
                        let u = i as f32 / (n + 1) as f32;
                        let w = j as f32 / (n + 1) as f32;
                        (v[0] * (1.0 - u) * (1.0 - w)
                            + v[1] * u * (1.0 - w)
                            + v[2] * u * w
                            + v[3] * (1.0 - u) * w)
                    };
                    // Boundary points already exist; only add interior points.
                    let is_boundary = i == 0 || j == 0 || i == n + 1 || j == n + 1;
                    let index = if is_boundary {
                        if j == 0 {
                            if i == 0 {
                                face.loops[0].vert
                            } else if i == n + 1 {
                                face.loops[1].vert
                            } else {
                                p01[i - 1]
                            }
                        } else if j == n + 1 {
                            if i == 0 {
                                face.loops[3].vert
                            } else if i == n + 1 {
                                face.loops[2].vert
                            } else {
                                p23[i - 1]
                            }
                        } else if i == 0 {
                            p30[j - 1]
                        } else {
                            p12[j - 1]
                        }
                    } else {
                        builder.add_vert_selected(co.to_array(), true)
                    };
                    row.push(index);
                }
                grid.push(row);
            }
            for j in 0..=n {
                for i in 0..=n {
                    builder.add_face_full(
                        &[grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]],
                        &[],
                        face.smooth,
                        face.material,
                        true,
                    );
                }
            }
        } else {
            // N-gon / triangle: one center fan cut per edge.
            if number_cuts > 1 {
                warnings.push(format!(
                    "Face {fi} is an n-gon; number_cuts>1 is applied as a single center fan. Use quads for grid subdivision."
                ));
            }
            let n = face.loops.len();
            let center = mesh.face_center(fi).to_array();
            let center_vert = builder.add_vert_selected(center, true);
            let mut edge_mid = Vec::with_capacity(n);
            for i in 0..n {
                let edge = face.loops[i].edge as usize;
                let mid = edge_points.get(&edge).and_then(|p| p.first().copied()).unwrap_or_else(|| {
                    let a = v3(mesh.verts[face.loops[i].vert as usize].co);
                    let b = v3(mesh.verts[face.loops[(i + 1) % n].vert as usize].co);
                    builder.add_vert_selected(a.lerp(b, 0.5).to_array(), true)
                });
                edge_mid.push(mid);
            }
            for i in 0..n {
                let prev = (i + n - 1) % n;
                builder.add_face_full(
                    &[face.loops[i].vert, edge_mid[i], center_vert, edge_mid[prev]],
                    &[],
                    face.smooth,
                    face.material,
                    true,
                );
            }
        }
    }

    let mut out = builder.finish();
    sync_selection(&mut out, SelectMode::Face);
    *mesh = out;
    Ok(OpResult {
        warnings,
        note: Some(format!("subdivided {} faces", faces.len())),
    })
}

// ---------------------------------------------------------------------------
// Remove doubles / dissolve / delete
// ---------------------------------------------------------------------------

pub fn remove_doubles(mesh: &mut BMesh, threshold: f32) -> Result<OpResult, String> {
    if threshold < 0.0 || !threshold.is_finite() {
        return Err("Remove doubles threshold must be zero or a positive distance in metres.".into());
    }
    let (out, merged) = weld(mesh, threshold.max(1e-7), false);
    *mesh = out;
    Ok(OpResult::with_note(format!("merged {merged} vertices")))
}

fn boundary_loop(edges: &[u32], mesh: &BMesh) -> Result<Vec<u32>, String> {
    if edges.is_empty() {
        return Err("The operation has no boundary edges.".into());
    }
    let mut adjacency: HashMap<u32, Vec<u32>> = HashMap::new();
    for &edge in edges {
        let [a, b] = mesh.edges[edge as usize].v;
        adjacency.entry(a).or_default().push(b);
        adjacency.entry(b).or_default().push(a);
    }
    if adjacency.values().any(|list| list.len() != 2) {
        return Err(
            "The boundary is not a single closed loop; dissolve fewer elements or use mesh_fill per loop."
                .into(),
        );
    }
    let start = *adjacency.keys().next().unwrap();
    let mut order = vec![start];
    let mut previous = None;
    let mut current = start;
    loop {
        let nexts = &adjacency[&current];
        let next = if nexts[0] == previous.unwrap_or(u32::MAX) {
            nexts[1]
        } else {
            nexts[0]
        };
        if next == start {
            break;
        }
        order.push(next);
        previous = Some(current);
        current = next;
        if order.len() > adjacency.len() + 1 {
            return Err("The boundary loop could not be ordered.".into());
        }
    }
    if order.len() != adjacency.len() {
        return Err("The boundary contains more than one loop (a hole). Dissolve fewer elements.".into());
    }
    Ok(order)
}

fn dissolve_groups(
    mesh: &BMesh,
    groups: &[Vec<usize>],
    remove_verts: &HashSet<u32>,
) -> Result<BMesh, String> {
    let mut group_of = HashMap::new();
    for (g, group) in groups.iter().enumerate() {
        for fi in group {
            group_of.insert(*fi, g);
        }
    }
    if groups.is_empty() {
        return Err("Nothing selected to dissolve. Call mesh_select first.".into());
    }
    let mut builder = MeshBuilder::new();
    // Keep only vertices that are not removed.
    let mut map: Vec<Option<u32>> = vec![None; mesh.verts.len()];
    for (index, vert) in mesh.verts.iter().enumerate() {
        if !remove_verts.contains(&(index as u32)) {
            map[index] = Some(builder.add_vert(vert.co));
        }
    }
    for (fi, face) in mesh.faces.iter().enumerate() {
        if group_of.contains_key(&fi) {
            continue;
        }
        let Some(verts) = face
            .loops
            .iter()
            .map(|l| map[l.vert as usize])
            .collect::<Option<Vec<u32>>>()
        else {
            continue;
        };
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        add_face_copy(&mut builder, face, &verts, &uvs);
    }
    for (g, group) in groups.iter().enumerate() {
        let mut boundary = Vec::new();
        for &fi in group {
            let face = &mesh.faces[fi];
            for lp in &face.loops {
                let edge = lp.edge;
                let owners = mesh.edge_faces(edge);
                let owner_count = owners
                    .iter()
                    .filter(|f| group_of.get(f) == Some(&g))
                    .count();
                if owner_count == 1 {
                    boundary.push(lp.edge);
                }
            }
        }
        boundary.sort_unstable();
        boundary.dedup();
        if boundary.is_empty() {
            continue;
        }
        let loop_verts = match boundary_loop(&boundary, mesh) {
            Ok(loop_verts) => loop_verts,
            Err(message) => {
                // Keep the original faces if the region cannot be reduced to one n-gon.
                for &fi in group {
                    let face = &mesh.faces[fi];
                    if let Some(verts) = face
                        .loops
                        .iter()
                        .map(|l| map[l.vert as usize])
                        .collect::<Option<Vec<u32>>>()
                    {
                        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
                        add_face_copy(&mut builder, face, &verts, &uvs);
                    }
                }
                if group.len() > 1 {
                    return Err(message);
                }
                continue;
            }
        };
        let Some(verts) = loop_verts
            .iter()
            .map(|v| map[*v as usize])
            .collect::<Option<Vec<u32>>>()
        else {
            continue;
        };
        let reference = mesh.faces[group[0]].clone();
        let mut face = reference;
        face.selected = true;
        add_face_copy(&mut builder, &face, &verts, &[]);
    }
    let mut out = builder.finish();
    sync_selection(&mut out, mesh.select_mode);
    Ok(out)
}

pub fn dissolve(mesh: &mut BMesh, mode: &str) -> Result<OpResult, String> {
    let mode = mode.to_ascii_lowercase();
    let mut remove_verts = HashSet::new();
    let groups: Vec<Vec<usize>>;
    match mode.as_str() {
        "faces" => {
            let selected = selected_faces(mesh);
            if selected.is_empty() {
                return Err("Dissolve faces needs selected faces. Call mesh_select mode=\"face\" first.".into());
            }
            let mut dsu = Dsu::new(mesh.faces.len());
            let selected_set: HashSet<usize> = selected.iter().copied().collect();
            for edge in &mesh.edges {
                let owners = mesh.edge_faces(
                    mesh.edges
                        .iter()
                        .position(|e| e.v == edge.v)
                        .unwrap_or(0) as u32,
                );
                if owners.len() == 2
                    && selected_set.contains(&owners[0])
                    && selected_set.contains(&owners[1])
                {
                    dsu.union(owners[0], owners[1]);
                }
            }
            let mut by_root: HashMap<usize, Vec<usize>> = HashMap::new();
            for fi in selected {
                let root = dsu.find(fi);
                by_root.entry(root).or_default().push(fi);
            }
            groups = by_root.into_values().filter(|g| g.len() > 1).collect();
            if groups.is_empty() {
                return Err(
                    "The selected faces are not connected; Dissolve Faces needs two or more adjacent selected faces."
                        .into(),
                );
            }
        }
        "edges" => {
            let selected = selected_edges(mesh);
            if selected.is_empty() {
                return Err("Dissolve edges needs selected edges. Call mesh_select mode=\"edge\" first.".into());
            }
            let mut dsu = Dsu::new(mesh.faces.len());
            for &edge in &selected {
                let owners = mesh.edge_faces(edge as u32);
                if owners.len() == 2 {
                    dsu.union(owners[0], owners[1]);
                }
            }
            let mut by_root: HashMap<usize, Vec<usize>> = HashMap::new();
            for fi in 0..mesh.faces.len() {
                let root = dsu.find(fi);
                by_root.entry(root).or_default().push(fi);
            }
            groups = by_root.into_values().filter(|g| g.len() > 1).collect();
        }
        "verts" | "vertices" => {
            let selected = selected_verts(mesh);
            if selected.is_empty() {
                return Err("Dissolve vertices needs selected vertices. Call mesh_select mode=\"vertex\" first.".into());
            }
            remove_verts = selected.iter().map(|v| *v as u32).collect();
            let mut dsu = Dsu::new(mesh.faces.len());
            for &v in &selected {
                let incident = mesh.vertex_faces(v as u32);
                for window in incident.windows(2) {
                    dsu.union(window[0], window[1]);
                }
            }
            let mut by_root: HashMap<usize, Vec<usize>> = HashMap::new();
            for fi in 0..mesh.faces.len() {
                let root = dsu.find(fi);
                by_root.entry(root).or_default().push(fi);
            }
            groups = by_root.into_values().filter(|g| g.len() > 1).collect();
        }
        other => return Err(format!("Unknown dissolve mode \"{other}\"; use verts, edges or faces.")),
    }
    let out = dissolve_groups(mesh, &groups, &remove_verts)?;
    *mesh = out;
    Ok(OpResult::with_note(format!("dissolved {} face groups", groups.len())))
}

pub fn delete(mesh: &mut BMesh, mode: &str) -> Result<OpResult, String> {
    let mode = mode.to_ascii_lowercase();
    match mode.as_str() {
        "verts" | "vertices" => {
            let selected = selected_verts(mesh);
            if selected.is_empty() {
                return Err("Delete vertices needs selected vertices. Call mesh_select mode=\"vertex\" first.".into());
            }
            let selected: HashSet<u32> = selected.iter().map(|v| *v as u32).collect();
            let mut builder = MeshBuilder::new();
            let mut map = vec![None; mesh.verts.len()];
            for (index, vert) in mesh.verts.iter().enumerate() {
                if !selected.contains(&(index as u32)) {
                    map[index] = Some(builder.add_vert(vert.co));
                }
            }
            for face in &mesh.faces {
                if face.loops.iter().any(|l| selected.contains(&l.vert)) {
                    continue;
                }
                let verts: Vec<u32> = face.loops.iter().map(|l| map[l.vert as usize].unwrap()).collect();
                let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
                add_face_copy(&mut builder, face, &verts, &uvs);
            }
            let mut out = builder.finish();
            sync_selection(&mut out, mesh.select_mode);
            *mesh = out;
        }
        "edges" => {
            let selected = selected_edges(mesh);
            if selected.is_empty() {
                return Err("Delete edges needs selected edges. Call mesh_select mode=\"edge\" first.".into());
            }
            let selected: HashSet<u32> = selected.iter().map(|e| *e as u32).collect();
            let mut builder = MeshBuilder::new();
            for vert in &mesh.verts {
                builder.add_vert(vert.co);
            }
            for face in &mesh.faces {
                if face.loops.iter().any(|l| selected.contains(&l.edge)) {
                    continue;
                }
                let verts: Vec<u32> = face.loops.iter().map(|l| l.vert).collect();
                let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
                add_face_copy(&mut builder, face, &verts, &uvs);
            }
            let mut out = builder.finish();
            sync_selection(&mut out, mesh.select_mode);
            *mesh = out;
        }
        "faces" | "only_faces" => {
            let selected = selected_faces(mesh);
            if selected.is_empty() {
                return Err("Delete faces needs selected faces. Call mesh_select mode=\"face\" first.".into());
            }
            let selected: HashSet<usize> = selected.into_iter().collect();
            let mut builder = MeshBuilder::new();
            for vert in &mesh.verts {
                builder.add_vert(vert.co);
            }
            for (fi, face) in mesh.faces.iter().enumerate() {
                if selected.contains(&fi) {
                    continue;
                }
                let verts: Vec<u32> = face.loops.iter().map(|l| l.vert).collect();
                let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
                add_face_copy(&mut builder, face, &verts, &uvs);
            }
            let mut out = builder.finish();
            if mode == "faces" {
                let (pruned, _) = weld(&out, 1e-7, false);
                out = pruned;
            }
            sync_selection(&mut out, mesh.select_mode);
            *mesh = out;
        }
        other => return Err(format!("Unknown delete mode \"{other}\"; use verts, edges, faces or only_faces.")),
    }
    Ok(OpResult::ok())
}

// ---------------------------------------------------------------------------
// Bridge / fill / normals / shading / marks
// ---------------------------------------------------------------------------

fn loops_from_selected_edges(mesh: &BMesh) -> Result<Vec<Vec<u32>>, String> {
    let selected = selected_edges(mesh);
    if selected.is_empty() {
        return Err(
            "No edges are selected. Call mesh_select with mode=\"edge\" and by=\"all\" or by=\"index\"."
                .into(),
        );
    }
    let mut adjacency: HashMap<u32, Vec<u32>> = HashMap::new();
    for &edge in &selected {
        let [a, b] = mesh.edges[edge].v;
        adjacency.entry(a).or_default().push(b);
        adjacency.entry(b).or_default().push(a);
    }
    if adjacency.values().any(|list| list.len() != 2) {
        return Err(
            "Selected edges do not form closed loops (every vertex needs exactly two selected edges). Select two edge loops."
                .into(),
        );
    }
    let mut visited = HashSet::new();
    let mut loops = Vec::new();
    for &start in adjacency.keys() {
        if visited.contains(&start) {
            continue;
        }
        let mut order = vec![start];
        visited.insert(start);
        let mut previous = None;
        let mut current = start;
        loop {
            let nexts = &adjacency[&current];
            let next = if nexts[0] == previous.unwrap_or(u32::MAX) {
                nexts[1]
            } else {
                nexts[0]
            };
            if next == start {
                break;
            }
            if !visited.insert(next) {
                return Err("Selected edges form more than two loops or a self-intersection.".into());
            }
            order.push(next);
            previous = Some(current);
            current = next;
        }
        loops.push(order);
    }
    Ok(loops)
}

pub fn bridge_edge_loops(mesh: &mut BMesh) -> Result<OpResult, String> {
    let loops = loops_from_selected_edges(mesh)?;
    if loops.len() != 2 {
        return Err(format!(
            "Bridge needs exactly two closed edge loops; found {}. Select two loops with mesh_select mode=\"edge\"."
            , loops.len()
        ));
    }
    if loops[0].len() != loops[1].len() {
        return Err(format!(
            "Bridge loops have different lengths ({} and {}). Use mesh_fill or make the loops match.",
            loops[0].len(),
            loops[1].len()
        ));
    }
    let a = &loops[0];
    let b = &loops[1];
    let n = a.len();
    // Choose the rotation/direction with the smallest total distance.
    let mut best = (0usize, false, f32::INFINITY);
    for reverse in [false, true] {
        for shift in 0..n {
            let mut total = 0.0;
            for i in 0..n {
                let bi = if reverse {
                    (shift + n - i) % n
                } else {
                    (shift + i) % n
                };
                total += v3(mesh.verts[a[i] as usize].co)
                    .distance_squared(v3(mesh.verts[b[bi] as usize].co));
            }
            if total < best.2 {
                best = (shift, reverse, total);
            }
        }
    }
    let (shift, reverse, _) = best;
    let mapped: Vec<u32> = (0..n)
        .map(|i| if reverse { b[(shift + n - i) % n] } else { b[(shift + i) % n] })
        .collect();
    let mut builder = MeshBuilder::new();
    for vert in &mesh.verts {
        builder.add_vert(vert.co);
    }
    for face in &mesh.faces {
        let verts: Vec<u32> = face.loops.iter().map(|l| l.vert).collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        add_face_copy(&mut builder, face, &verts, &uvs);
    }
    for i in 0..n {
        let next = (i + 1) % n;
        builder.add_face_full(
            &[a[i], a[next], mapped[next], mapped[i]],
            &[],
            false,
            0,
            true,
        );
    }
    let mut out = builder.finish();
    sync_selection(&mut out, SelectMode::Face);
    *mesh = out;
    Ok(OpResult::with_note(format!("bridged two loops of {n} edges")))
}

pub fn fill(mesh: &mut BMesh) -> Result<OpResult, String> {
    let loops = loops_from_selected_edges(mesh)?;
    if loops.is_empty() {
        return Err("Fill found no edge loops in the selection.".into());
    }
    let mut builder = MeshBuilder::new();
    for vert in &mesh.verts {
        builder.add_vert(vert.co);
    }
    for face in &mesh.faces {
        let verts: Vec<u32> = face.loops.iter().map(|l| l.vert).collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        add_face_copy(&mut builder, face, &verts, &uvs);
    }
    for loop_verts in &loops {
        if loop_verts.len() < 3 {
            continue;
        }
        builder.add_face_full(loop_verts, &[], false, 0, true);
    }
    let mut out = builder.finish();
    sync_selection(&mut out, SelectMode::Face);
    *mesh = out;
    Ok(OpResult::with_note(format!("filled {} loop(s)", loops.len())))
}

/// Rewrite one face's loop-to-edge references after its vertex order changed.
fn rebuild_face_edges(mesh: &mut BMesh, face_index: usize) {
    let edges = mesh.edges.clone();
    let n = mesh.faces[face_index].loops.len();
    for i in 0..n {
        let a = mesh.faces[face_index].loops[i].vert;
        let b = mesh.faces[face_index].loops[(i + 1) % n].vert;
        if let Some(index) = edges
            .iter()
            .position(|e| (e.v[0] == a && e.v[1] == b) || (e.v[1] == a && e.v[0] == b))
        {
            mesh.faces[face_index].loops[i].edge = index as u32;
        }
    }
}

fn reverse_face(mesh: &mut BMesh, face_index: usize) {
    mesh.faces[face_index].loops.reverse();
    rebuild_face_edges(mesh, face_index);
}

pub fn flip_normals(mesh: &mut BMesh) -> Result<OpResult, String> {
    let selected = selected_faces(mesh);
    if selected.is_empty() {
        return Err(
            "Flip normals needs selected faces. Call mesh_select with mode=\"face\", by=\"all\"."
                .into(),
        );
    }
    for fi in selected {
        reverse_face(mesh, fi);
    }
    Ok(OpResult::with_note("flipped selected face normals".to_string()))
}

pub fn normals_make_consistent(mesh: &mut BMesh) -> Result<OpResult, String> {
    if mesh.faces.is_empty() {
        return Err("The mesh has no faces to recalculate.".into());
    }
    let mut visited = vec![false; mesh.faces.len()];
    let mut flipped = 0usize;
    for seed in 0..mesh.faces.len() {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        let mut component = vec![seed];
        let mut queue = vec![seed];
        while let Some(fi) = queue.pop() {
            let loops: Vec<(u32, u32)> = mesh.faces[fi]
                .loops
                .iter()
                .map(|l| (l.vert, l.edge))
                .collect();
            for (loop_index, (a, edge)) in loops.iter().enumerate() {
                let b = loops[(loop_index + 1) % loops.len()].0;
                let owners = mesh.edge_faces(*edge);
                if owners.len() != 2 {
                    continue;
                }
                let other = if owners[0] == fi { owners[1] } else { owners[0] };
                if visited[other] {
                    continue;
                }
                let other_loops = &mesh.faces[other].loops;
                let n = other_loops.len();
                // Two adjacent faces are consistently wound when they traverse
                // their shared edge in opposite directions.
                let same_direction = (0..n).any(|i| {
                    other_loops[i].vert == *a && other_loops[(i + 1) % n].vert == b
                });
                visited[other] = true;
                if same_direction {
                    reverse_face(mesh, other);
                    flipped += 1;
                }
                component.push(other);
                queue.push(other);
            }
        }
        // Closed components: make the signed volume positive.
        let volume: f32 = component
            .iter()
            .map(|&fi| {
                let loops = &mesh.faces[fi].loops;
                let a = v3(mesh.verts[loops[0].vert as usize].co);
                let mut vol = 0.0;
                for i in 1..loops.len() - 1 {
                    let b = v3(mesh.verts[loops[i].vert as usize].co);
                    let c = v3(mesh.verts[loops[i + 1].vert as usize].co);
                    vol += a.dot(b.cross(c)) / 6.0;
                }
                vol
            })
            .sum();
        if volume < 0.0 {
            for &fi in &component {
                reverse_face(mesh, fi);
            }
            flipped += component.len();
        }
    }
    Ok(OpResult::with_note(format!("flipped {flipped} faces")))
}

pub fn shade(mesh: &mut BMesh, smooth: bool, auto_smooth_angle_deg: f32) -> OpResult {
    let selected = selected_faces(mesh);
    let targets = if selected.is_empty() {
        (0..mesh.faces.len()).collect::<Vec<_>>()
    } else {
        selected
    };
    for fi in targets {
        mesh.faces[fi].smooth = smooth;
    }
    mesh.auto_smooth_angle = auto_smooth_angle_deg.to_radians().clamp(0.0, std::f32::consts::PI);
    OpResult::with_note(if smooth {
        "shaded smooth".to_string()
    } else {
        "shaded flat".to_string()
    })
}

pub fn mark(mesh: &mut BMesh, sharp: bool, value: bool) -> Result<OpResult, String> {
    let selected = selected_edges(mesh);
    if selected.is_empty() {
        return Err(
            "No edges are selected. Call mesh_select with mode=\"edge\", by=\"all\" or by=\"index\"."
                .into(),
        );
    }
    for edge in selected {
        if sharp {
            mesh.edges[edge].sharp = value;
        } else {
            mesh.edges[edge].seam = value;
        }
    }
    Ok(OpResult::with_note(format!(
        "{} {} edges",
        if value { "marked" } else { "cleared" },
        if sharp { "sharp" } else { "seam" }
    )))
}

// ---------------------------------------------------------------------------
// Modifiers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Modifier {
    pub name: String,
    pub enabled: bool,
    pub kind: ModifierKind,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModifierKind {
    Mirror {
        axis: u8,
        use_clip: bool,
        use_mirror_merge: bool,
        merge_threshold: f32,
    },
    Array {
        count: u32,
        offset: [f32; 3],
        use_relative_offset: bool,
    },
    Solidify {
        thickness: f32,
        offset: f32,
    },
    Bevel {
        offset: f32,
        segments: u32,
        angle_limit_deg: f32,
    },
    SubdivisionSurface {
        levels: u32,
    },
}

impl Modifier {
    pub fn type_name(&self) -> &'static str {
        match self.kind {
            ModifierKind::Mirror { .. } => "mirror",
            ModifierKind::Array { .. } => "array",
            ModifierKind::Solidify { .. } => "solidify",
            ModifierKind::Bevel { .. } => "bevel",
            ModifierKind::SubdivisionSurface { .. } => "subdivision_surface",
        }
    }
}

pub fn evaluate_modifiers(base: &BMesh, modifiers: &[Modifier]) -> Result<BMesh, String> {
    let mut current = base.clone();
    for modifier in modifiers {
        if !modifier.enabled {
            continue;
        }
        current = match &modifier.kind {
            ModifierKind::Mirror {
                axis,
                use_clip,
                use_mirror_merge,
                merge_threshold,
            } => mirror(&current, *axis, *use_clip, *use_mirror_merge, *merge_threshold)?,
            ModifierKind::Array {
                count,
                offset,
                use_relative_offset,
            } => array(&current, *count, *offset, *use_relative_offset),
            ModifierKind::Solidify { thickness, offset } => {
                solidify(&current, *thickness, *offset)?
            }
            ModifierKind::Bevel {
                offset,
                segments,
                angle_limit_deg,
            } => bevel_modifier(&current, *offset, *segments, *angle_limit_deg)?,
            ModifierKind::SubdivisionSurface { levels } => {
                let mut out = current;
                for _ in 0..(*levels).clamp(1, 6) {
                    out = catmull_clark(&out);
                }
                out
            }
        };
    }
    Ok(current)
}

fn mirror(
    mesh: &BMesh,
    axis: u8,
    use_clip: bool,
    use_mirror_merge: bool,
    merge_threshold: f32,
) -> Result<BMesh, String> {
    if axis > 2 {
        return Err("Mirror axis must be 0 (X), 1 (Y) or 2 (Z).".into());
    }
    // Blender axis -> render axis: X -> X, Y -> Z, Z -> Y.
    let render_axis = match axis {
        0 => 0usize,
        1 => 2,
        _ => 1,
    };
    let mut builder = MeshBuilder::new();
    let mut originals = Vec::with_capacity(mesh.verts.len());
    for vert in &mesh.verts {
        let mut co = vert.co;
        if use_clip && co[render_axis] * (if render_axis == 0 { 1.0 } else { 1.0 }) < 0.0 {
            co[render_axis] = 0.0;
        }
        originals.push(builder.add_vert(co));
    }
    let mut mirrored = Vec::with_capacity(mesh.verts.len());
    let mut reuse = vec![None; mesh.verts.len()];
    for (index, vert) in mesh.verts.iter().enumerate() {
        if use_mirror_merge && vert.co[render_axis].abs() <= merge_threshold.max(0.0) {
            reuse[index] = Some(originals[index]);
            mirrored.push(originals[index]);
        } else {
            let mut co = vert.co;
            co[render_axis] = -co[render_axis];
            let new = builder.add_vert(co);
            mirrored.push(new);
        }
    }
    for face in &mesh.faces {
        let verts: Vec<u32> = face.loops.iter().map(|l| originals[l.vert as usize]).collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        add_face_copy(&mut builder, face, &verts, &uvs);
    }
    for face in &mesh.faces {
        let mut verts: Vec<u32> = face
            .loops
            .iter()
            .map(|l| mirrored[l.vert as usize])
            .collect();
        verts.reverse();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        let mut copied = face.clone();
        copied.selected = false;
        add_face_copy(&mut builder, &copied, &verts, &uvs);
    }
    let mut out = builder.finish();
    sync_selection(&mut out, mesh.select_mode);
    Ok(out)
}

fn array(mesh: &BMesh, count: u32, offset: [f32; 3], relative: bool) -> BMesh {
    let count = count.clamp(1, 200);
    let (min, max) = mesh
        .verts
        .iter()
        .fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(lo, hi), v| {
            let p = v3(v.co);
            (lo.min(p), hi.max(p))
        });
    let size = if mesh.verts.is_empty() { Vec3::ZERO } else { max - min };
    let step = if relative {
        Vec3::new(size.x * offset[0], size.z * offset[2], -size.y * offset[1])
    } else {
        Vec3::new(offset[0], offset[2], -offset[1])
    };
    let mut builder = MeshBuilder::new();
    for copy in 0..count {
        let translation = step * copy as f32;
        let base = builder.mesh.verts.len() as u32;
        for vert in &mesh.verts {
            builder.add_vert((v3(vert.co) + translation).to_array());
        }
        for face in &mesh.faces {
            let verts: Vec<u32> = face.loops.iter().map(|l| base + l.vert).collect();
            let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
            add_face_copy(&mut builder, face, &verts, &uvs);
        }
    }
    let mut out = builder.finish();
    sync_selection(&mut out, mesh.select_mode);
    out
}

fn solidify(mesh: &BMesh, thickness: f32, offset: f32) -> Result<BMesh, String> {
    if thickness.abs() < 1e-9 {
        return Err("Solidify thickness must be greater than zero metres.".into());
    }
    let offset = offset.clamp(-1.0, 1.0);
    let mut sums = vec![Vec3::ZERO; mesh.verts.len()];
    for fi in 0..mesh.faces.len() {
        let n = mesh.face_normal(fi) * mesh.face_area(fi).max(1e-9);
        for lp in &mesh.faces[fi].loops {
            sums[lp.vert as usize] += n;
        }
    }
    let normals: Vec<Vec3> = sums
        .into_iter()
        .map(|n| if n.length_squared() > 1e-20 { n.normalize() } else { Vec3::Y })
        .collect();
    let outer_shift = thickness * (offset + 1.0) * 0.5;
    let inner_shift = -thickness * (1.0 - offset) * 0.5;
    let mut builder = MeshBuilder::new();
    let mut outer = Vec::with_capacity(mesh.verts.len());
    let mut inner = Vec::with_capacity(mesh.verts.len());
    for (index, vert) in mesh.verts.iter().enumerate() {
        outer.push(builder.add_vert((v3(vert.co) + normals[index] * outer_shift).to_array()));
        inner.push(builder.add_vert((v3(vert.co) + normals[index] * inner_shift).to_array()));
    }
    for face in &mesh.faces {
        let verts: Vec<u32> = face.loops.iter().map(|l| outer[l.vert as usize]).collect();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        add_face_copy(&mut builder, face, &verts, &uvs);
    }
    for face in &mesh.faces {
        let mut verts: Vec<u32> = face.loops.iter().map(|l| inner[l.vert as usize]).collect();
        verts.reverse();
        let uvs: Vec<[f32; 2]> = face.loops.iter().map(|l| l.uv).collect();
        let mut copied = face.clone();
        copied.selected = false;
        add_face_copy(&mut builder, &copied, &verts, &uvs);
    }
    for edge in &mesh.edges {
        if mesh.edge_faces(mesh.edges.iter().position(|e| e.v == edge.v).unwrap() as u32).len() == 2 {
            continue;
        }
        let [a, b] = edge.v;
        builder.add_face_full(
            &[outer[b as usize], outer[a as usize], inner[a as usize], inner[b as usize]],
            &[],
            false,
            0,
            false,
        );
    }
    let mut out = builder.finish();
    sync_selection(&mut out, mesh.select_mode);
    Ok(out)
}

fn bevel_modifier(
    mesh: &BMesh,
    offset: f32,
    _segments: u32,
    angle_limit_deg: f32,
) -> Result<BMesh, String> {
    let cos_limit = angle_limit_deg.to_radians().cos();
    let mut eligible = 0usize;
    for (ei, _) in mesh.edges.iter().enumerate() {
        let owners = mesh.edge_faces(ei as u32);
        if owners.len() == 2
            && mesh.face_normal(owners[0]).dot(mesh.face_normal(owners[1])) <= cos_limit
        {
            eligible += 1;
        }
    }
    if eligible != mesh.edges.len() {
        return Err(format!(
            "Bevel modifier currently supports all edges only: {eligible} of {} edges exceed angle_limit {angle_limit_deg} degrees. Set angle_limit to 0 or use mesh_bevel after selecting all edges.",
            mesh.edges.len()
        ));
    }
    let mut out = mesh.clone();
    bevel_all_edges(&mut out, offset)?;
    Ok(out)
}

/// Catmull-Clark. One level on the default cube gives 26 vertices and 24 quads.
pub fn catmull_clark(mesh: &BMesh) -> BMesh {
    let mut builder = MeshBuilder::new();
    let face_points: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| mesh.face_center(fi)).collect();

    let mut edge_points: Vec<Vec3> = Vec::with_capacity(mesh.edges.len());
    for (ei, edge) in mesh.edges.iter().enumerate() {
        let a = v3(mesh.verts[edge.v[0] as usize].co);
        let b = v3(mesh.verts[edge.v[1] as usize].co);
        let owners = mesh.edge_faces(ei as u32);
        if owners.len() == 2 {
            edge_points.push((a + b + face_points[owners[0]] + face_points[owners[1]]) / 4.0);
        } else {
            edge_points.push((a + b) * 0.5);
        }
    }

    let mut new_vertex_pos: Vec<Vec3> = Vec::with_capacity(mesh.verts.len());
    for (vi, vert) in mesh.verts.iter().enumerate() {
        let p = v3(vert.co);
        let faces = mesh.vertex_faces(vi as u32);
        let edges = mesh.vertex_edges(vi as u32);
        let boundary_edges: Vec<u32> = edges
            .iter()
            .copied()
            .filter(|e| mesh.edge_faces(*e).len() != 2)
            .collect();
        if !boundary_edges.is_empty() {
            let neighbours: Vec<Vec3> = boundary_edges
                .iter()
                .map(|e| {
                    let edge = &mesh.edges[*e as usize];
                    let other = if edge.v[0] == vi as u32 { edge.v[1] } else { edge.v[0] };
                    v3(mesh.verts[other as usize].co)
                })
                .collect();
            let sum: Vec3 = neighbours.iter().copied().sum();
            new_vertex_pos.push((p * 6.0 + sum) / (6.0 + neighbours.len() as f32));
            continue;
        }
        if faces.is_empty() || edges.is_empty() {
            new_vertex_pos.push(p);
            continue;
        }
        let f: Vec3 = faces.iter().map(|fi| face_points[*fi]).sum::<Vec3>() / faces.len() as f32;
        let r: Vec3 = edges
            .iter()
            .map(|e| {
                let edge = &mesh.edges[*e as usize];
                (v3(mesh.verts[edge.v[0] as usize].co) + v3(mesh.verts[edge.v[1] as usize].co)) * 0.5
            })
            .sum::<Vec3>()
            / edges.len() as f32;
        let n = edges.len() as f32;
        new_vertex_pos.push((f + r * 2.0 + p * (n - 3.0)) / n);
    }

    let mut vertex_handles = Vec::with_capacity(mesh.verts.len());
    for co in &new_vertex_pos {
        vertex_handles.push(builder.add_vert(co.to_array()));
    }
    let mut edge_handles = Vec::with_capacity(mesh.edges.len());
    for co in &edge_points {
        edge_handles.push(builder.add_vert(co.to_array()));
    }
    let mut face_handles = Vec::with_capacity(mesh.faces.len());
    for co in &face_points {
        face_handles.push(builder.add_vert(co.to_array()));
    }

    for (fi, face) in mesh.faces.iter().enumerate() {
        let n = face.loops.len();
        for i in 0..n {
            let v = vertex_handles[face.loops[i].vert as usize];
            let next_edge = edge_handles[face.loops[i].edge as usize];
            let prev_edge = edge_handles[face.loops[(i + n - 1) % n].edge as usize];
            let f = face_handles[fi];
            builder.add_face_full(
                &[v, next_edge, f, prev_edge],
                &[],
                face.smooth,
                face.material,
                face.selected,
            );
        }
    }
    let mut out = builder.finish();
    out.select_mode = mesh.select_mode;
    out.auto_smooth_angle = mesh.auto_smooth_angle;
    out
}

// ---------------------------------------------------------------------------
// DSU helper
// ---------------------------------------------------------------------------

struct Dsu {
    parent: Vec<usize>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, a: usize) -> usize {
        if self.parent[a] != a {
            self.parent[a] = self.find(self.parent[a]);
        }
        self.parent[a]
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

#[cfg(test)]
mod acceptance_tests {
    use super::*;
    use crate::primitives;

    fn cube_with_face_selected() -> BMesh {
        let mut cube = primitives::cube(2.0);
        set_selection_all(&mut cube, SelectMode::Face, false);
        cube.faces[0].selected = true;
        sync_selection(&mut cube, SelectMode::Face);
        cube
    }

    fn assert_clean(mesh: &BMesh, label: &str) {
        let validation = mesh.validate();
        assert!(validation.is_valid(), "{label}: {:?}", validation.issues);
        assert_eq!(validation.euler, 2, "{label} euler");
    }

    #[test]
    fn extrude_one_face_has_expected_topology() {
        let mut cube = cube_with_face_selected();
        extrude_region(&mut cube, Vec3::new(0.0, 1.0, 0.0), 0.0).unwrap();
        assert_eq!(cube.stats().verts, 12);
        assert_eq!(cube.stats().edges, 20);
        assert_eq!(cube.stats().faces, 10);
        assert_eq!(cube.stats().euler, 2);
        assert_clean(&cube, "extrude");
    }

    #[test]
    fn inset_one_face_has_expected_topology() {
        let mut cube = cube_with_face_selected();
        inset_region(&mut cube, 0.2, 0.0, false).unwrap();
        assert_eq!(cube.stats().verts, 12);
        assert_eq!(cube.stats().edges, 20);
        assert_eq!(cube.stats().faces, 10);
        assert_clean(&cube, "inset");
    }

    #[test]
    fn one_loop_cut_has_expected_topology() {
        let mut cube = primitives::cube(2.0);
        loop_cut(&mut cube, Some(0), 1).unwrap();
        assert_eq!(cube.stats().verts, 12);
        assert_eq!(cube.stats().edges, 20);
        assert_eq!(cube.stats().faces, 10);
        assert_clean(&cube, "loop cut");
    }

    #[test]
    fn bevel_all_edges_has_expected_topology() {
        let mut cube = primitives::cube(2.0);
        set_selection_all(&mut cube, SelectMode::Edge, true);
        bevel_edges(&mut cube, 0.2, 1, "EDGES").unwrap();
        assert_eq!(cube.stats().verts, 24);
        assert_eq!(cube.stats().edges, 48);
        assert_eq!(cube.stats().faces, 26);
        assert_clean(&cube, "bevel");
    }

    #[test]
    fn catmull_clark_level_one_has_expected_topology() {
        let cube = primitives::cube(2.0);
        let sub = catmull_clark(&cube);
        assert_eq!(sub.stats().verts, 26);
        assert_eq!(sub.stats().edges, 48);
        assert_eq!(sub.stats().faces, 24);
        assert_clean(&sub, "catmull clark");
        assert!(sub.faces.iter().all(|f| f.loops.len() == 4));
    }

    #[test]
    fn quad_stays_one_face_through_pipeline() {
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
        assert_eq!(quad.triangulate_face_local(0).len(), 2);
    }

    #[test]
    fn mirror_solidify_and_array_produce_valid_meshes() {
        let mut cube = primitives::cube(2.0);
        set_selection_all(&mut cube, SelectMode::Face, false);
        cube.faces[0].selected = true;
        sync_selection(&mut cube, SelectMode::Face);
        let mirror = evaluate_modifiers(
            &cube,
            &[Modifier {
                name: "Mirror".into(),
                enabled: true,
                kind: ModifierKind::Mirror {
                    axis: 0,
                    use_clip: false,
                    use_mirror_merge: true,
                    merge_threshold: 0.001,
                },
            }],
        )
        .unwrap();
        assert_eq!(mirror.stats().verts, 16);
        assert!(mirror.validate().is_valid());

        let plane = primitives::plane(2.0);
        let solid = evaluate_modifiers(
            &plane,
            &[Modifier {
                name: "Solidify".into(),
                enabled: true,
                kind: ModifierKind::Solidify { thickness: 0.2, offset: 0.0 },
            }],
        )
        .unwrap();
        assert_eq!(solid.stats().verts, 8);
        assert_eq!(solid.stats().faces, 6);
        assert!(solid.validate().is_valid());

        let array = evaluate_modifiers(
            &cube,
            &[Modifier {
                name: "Array".into(),
                enabled: true,
                kind: ModifierKind::Array {
                    count: 3,
                    offset: [2.0, 0.0, 0.0],
                    use_relative_offset: false,
                },
            }],
        )
        .unwrap();
        assert_eq!(array.stats().verts, 24);
        assert_eq!(array.stats().faces, 18);
        assert!(array.validate().is_valid());
    }
}
