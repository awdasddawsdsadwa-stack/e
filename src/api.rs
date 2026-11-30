//! Model Context Protocol tool implementations.
//!
//! Every tool takes Blender-space arguments (Z-up, metres, radians) and returns
//! a structured report. Mutating tools run against a snapshot and restore it if
//! the operation fails, so `run_operations` can be atomic.

use crate::bmesh::{BMesh, SelectMode};
use crate::convention::{
    bpy_euler_to_render, bpy_quat_to_render, bpy_scale_to_render, bpy_to_render,
    render_dimensions_to_bpy, render_euler_to_bpy, render_quat_to_bpy, render_scale_to_bpy,
    render_to_bpy,
};
use crate::operators::{
    self, evaluate_modifiers, Modifier, ModifierKind, OpResult,
};
use crate::primitives::{self, PrimitiveKind as PrimKind, PrimitiveOptions};
use crate::scene::{
    History, Material, MeshEntry, NodeId, NodeKind, PrimitiveKind as ScenePrimitive, Scene,
    SceneNode, Transform,
};
use crate::texture::{self, Pattern as TexturePattern, TextureOptions};
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

pub const MODELING_GUIDE: &str = include_str!("../docs/MODELING_GUIDE.md");

/// Tools implemented here. `view_screenshot` stays on the render thread and is
/// deliberately absent: it needs a GPU frame capture.
pub const TOOLS: &[&str] = &[
    "scene_get_info",
    "scene_undo",
    "scene_clear",
    "object_get_info",
    "object_create",
    "object_modify",
    "object_delete",
    "object_select",
    "mesh_create_from_faces",
    "mesh_get_topology",
    "mesh_select",
    "mesh_extrude_region",
    "mesh_inset",
    "mesh_bevel",
    "mesh_loopcut",
    "mesh_subdivide",
    "mesh_remove_doubles",
    "mesh_dissolve",
    "mesh_delete",
    "mesh_bridge_edge_loops",
    "mesh_fill",
    "mesh_normals",
    "mesh_shade",
    "mesh_get_modeling_guide",
    "modifier_add",
    "modifier_remove",
    "modifier_apply",
    "material_set",
    "material_generate_texture",
    "scene_get_polycount",
    "scene_get_materials",
    "scene_export",
    "asset_search",
    "asset_import",
    "execute_forge_code",
    "rig_create",
    "rig_add_bone",
    "rig_bind",
    "rig_pose",
    "run_operations",
];

pub fn is_tool(name: &str) -> bool {
    TOOLS.contains(&name)
}

/// Names used by Blender MCP servers, accepted as compatibility aliases but not
/// advertised by tools/list (the canonical tools are advertised instead).
pub const ALIASES: &[&str] = &[
    "get_scene_info",
    "get_object_info",
    "create_object",
    "modify_object",
    "delete_object",
    "select_object",
    "set_material",
    "get_modeling_guide",
    "get_polycount",
    "get_materials",
    "apply_material",
    "generate_procedural_texture",
    "get_mesh_topology",
    "transform_object",
    "set_dimensions",
    "undo",
    "redo",
    "save_blend_file",
];

pub fn handles(name: &str) -> bool {
    is_tool(name) || ALIASES.contains(&name)
}

/// Blender MCP clients use different argument names for the same object tools.
fn translated_params(params: &Value) -> Value {
    let mut out = params.clone();
    let map = [
        ("object_name", "name"),
        ("position", "location"),
        ("euler", "rotation_euler"),
        ("type", "primitive"),
        ("color", "base_color"),
        ("texture_type", "pattern"),
        ("resolution", "size"),
    ];
    for (from, to) in map {
        if let Some(value) = out.get(from).cloned() {
            if out.get(to).is_none() {
                out[to] = value;
            }
        }
    }
    if let Some(rotation) = out.get("rotation").and_then(Value::as_array) {
        if rotation.len() == 3 && out.get("rotation_euler").is_none() {
            out["rotation_euler"] = json!(rotation);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn number(params: &Value, key: &str, default: f32) -> f32 {
    params
        .get(key)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn number_opt(params: &Value, key: &str) -> Option<f32> {
    params.get(key).and_then(Value::as_f64).map(|v| v as f32)
}

fn integer(params: &Value, key: &str, default: u64) -> u64 {
    params.get(key).and_then(Value::as_u64).unwrap_or(default)
}

fn boolean(params: &Value, key: &str, default: bool) -> bool {
    params.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn array3(params: &Value, key: &str) -> Option<[f32; 3]> {
    let values = params.get(key)?.as_array()?;
    if values.len() != 3 {
        return None;
    }
    Some([
        values[0].as_f64()? as f32,
        values[1].as_f64()? as f32,
        values[2].as_f64()? as f32,
    ])
}

fn array4(params: &Value, key: &str) -> Option<[f32; 4]> {
    let values = params.get(key)?.as_array()?;
    if values.len() != 4 {
        return None;
    }
    Some([
        values[0].as_f64()? as f32,
        values[1].as_f64()? as f32,
        values[2].as_f64()? as f32,
        values[3].as_f64()? as f32,
    ])
}

fn indices(params: &Value, key: &str) -> Vec<usize> {
    params
        .get(key)
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_u64)
                .map(|v| v as usize)
                .collect()
        })
        .unwrap_or_default()
}

fn name_of(params: &Value) -> Option<&str> {
    ["name", "object", "mesh", "armature"]
        .iter()
        .find_map(|key| params.get(*key).and_then(Value::as_str))
}

fn scene_name_of(params: &Value) -> Option<&str> {
    ["name", "armature", "object"]
        .iter()
        .find_map(|key| params.get(*key).and_then(Value::as_str))
}

fn resolve_node(scene: &Scene, params: &Value) -> Result<NodeId, String> {
    if let Some(id) = params.get("id").and_then(Value::as_u64) {
        let id = id as NodeId;
        return scene
            .node(id)
            .map(|n| n.id)
            .ok_or_else(|| format!("Object id {id} does not exist. Call scene_get_info to list objects."));
    }
    if let Some(name) = name_of(params) {
        return scene
            .node_by_name(name)
            .map(|n| n.id)
            .ok_or_else(|| format!("Object \"{name}\" does not exist. Call scene_get_info to list object names."));
    }
    Err("Pass \"id\" or \"name\" to identify the object. Call scene_get_info.".into())
}

fn active_mesh(scene: &Scene, params: &Value) -> Result<NodeId, String> {
    let id = if params.get("id").is_some() || name_of(params).is_some() {
        resolve_node(scene, params)?
    } else {
        scene.selected.ok_or_else(|| {
            "No object is selected. Pass \"id\" or \"name\", or call object_select first.".to_string()
        })?
    };
    ensure_mesh(scene, id)?;
    Ok(id)
}

fn ensure_mesh(scene: &Scene, id: NodeId) -> Result<(), String> {
    match scene.node(id) {
        Some(node) if matches!(node.kind, NodeKind::Mesh { .. }) => Ok(()),
        Some(_) => Err(format!(
            "Object {id} is not a mesh. Use object_get_info to inspect its type."
        )),
        None => Err(format!(
            "Object id {id} does not exist. Call scene_get_info to list objects."
        )),
    }
}

fn mesh_entry<'a>(scene: &'a Scene, id: NodeId) -> Result<&'a MeshEntry, String> {
    scene
        .mesh_entry(id)
        .ok_or_else(|| format!("Mesh {id} has no editable topology. Recreate it with object_create."))
}

fn unique_name(scene: &Scene, base: &str) -> String {
    if scene.node_by_name(base).is_none() {
        return base.to_string();
    }
    for index in 1..10_000 {
        let candidate = format!("{base}.{index:03}");
        if scene.node_by_name(&candidate).is_none() {
            return candidate;
        }
    }
    format!("{base}.{id}", id = scene.next_id)
}

fn selection_json(mesh: &BMesh) -> Value {
    let verts: Vec<usize> = mesh
        .verts
        .iter()
        .enumerate()
        .filter(|(_, v)| v.selected)
        .map(|(i, _)| i)
        .collect();
    let edges: Vec<usize> = mesh
        .edges
        .iter()
        .enumerate()
        .filter(|(_, e)| e.selected)
        .map(|(i, _)| i)
        .collect();
    let faces: Vec<usize> = mesh
        .faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.selected)
        .map(|(i, _)| i)
        .collect();
    json!({
        "mode": mesh.select_mode.as_str(),
        "vertices": verts,
        "edges": edges,
        "faces": faces,
        "counts": {
            "vertices": verts.len(),
            "edges": edges.len(),
            "faces": faces.len(),
        }
    })
}

fn mesh_info_json(scene: &Scene, id: NodeId) -> Value {
    let Some(node) = scene.node(id) else {
        return Value::Null;
    };
    let Some(entry) = scene.mesh_entry(id) else {
        return Value::Null;
    };
    let stats = entry.bmesh.stats();
    let validation = entry.bmesh.validate();
    json!({
        "id": id,
        "name": node.name,
        "stats": {
            "vertices": stats.verts,
            "edges": stats.edges,
            "faces": stats.faces,
            "triangles": stats.tris,
            "euler": stats.euler,
        },
        "validation": {
            "valid": validation.is_valid(),
            "manifold": validation.manifold,
            "boundary_edges": validation.boundary_edges,
            "degenerate_faces": validation.degenerate_faces,
            "non_manifold_edges": validation.non_manifold_edges,
            "issues": validation.issues,
        },
        "selection": selection_json(&entry.bmesh),
        "modifiers": entry.modifiers.iter().enumerate().map(|(index, modifier)| json!({
            "index": index,
            "name": modifier.name,
            "type": modifier.type_name(),
            "enabled": modifier.enabled,
        })).collect::<Vec<_>>(),
        "auto_smooth_angle_deg": entry.bmesh.auto_smooth_angle.to_degrees(),
    })
}

fn report(
    scene: &Scene,
    id: Option<NodeId>,
    summary: &str,
    warnings: &[String],
    next_steps: &[&str],
) -> Value {
    json!({
        "ok": true,
        "summary": summary,
        "mesh": id.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
        "selection": id
            .and_then(|id| scene.mesh_entry(id))
            .map(|entry| selection_json(&entry.bmesh))
            .unwrap_or(Value::Null),
        "warnings": warnings,
        "next_steps": next_steps,
    })
}

fn op_report(scene: &Scene, id: NodeId, op: OpResult, summary: &str) -> Value {
    let mut warnings = op.warnings;
    if let Some(note) = op.note {
        if !note.is_empty() {
            warnings.insert(0, note);
        }
    }
    report(
        scene,
        Some(id),
        summary,
        &warnings,
        &[
            "mesh_get_topology",
            "mesh_select",
            "modifier_add",
            "view_screenshot",
        ],
    )
}

/// Snapshot, mutate, roll back on failure, then record one undo step.
fn mutate<F>(scene: &mut Scene, history: &mut History, record: bool, f: F) -> Result<Value, String>
where
    F: FnOnce(&mut Scene) -> Result<Value, String>,
{
    let snapshot = scene.clone();
    match f(scene) {
        Ok(value) => {
            if record {
                history.push(&snapshot);
            }
            Ok(value)
        }
        Err(error) => {
            *scene = snapshot;
            Err(error)
        }
    }
}

fn bmesh_op<F>(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    id: NodeId,
    summary: &str,
    f: F,
) -> Result<Value, String>
where
    F: FnOnce(&mut BMesh) -> Result<OpResult, String>,
{
    mutate(scene, history, record, |scene| {
        let result = {
            let entry = scene
                .mesh_entry_mut(id)
                .ok_or_else(|| "Mesh has no editable topology.".to_string())?;
            f(&mut entry.bmesh)?
        };
        scene.sync_mesh_render(id)?;
        Ok(op_report(scene, id, result, summary))
    })
}

// ---------------------------------------------------------------------------
// Scene and object tools
// ---------------------------------------------------------------------------

fn scene_get_info(scene: &Scene) -> Result<Value, String> {
    let nodes: Vec<Value> = scene
        .nodes
        .iter()
        .map(|node| {
            let mut value = json!({
                "id": node.id,
                "name": node.name,
                "type": match &node.kind {
                    NodeKind::Empty => "empty",
                    NodeKind::Mesh { .. } => "mesh",
                    NodeKind::Camera => "camera",
                    NodeKind::Light { .. } => "light",
                    NodeKind::Armature { .. } => "armature",
                },
                "parent": node.parent,
                "visible": node.visible,
                "location": render_to_bpy(node.transform.position),
                "rotation_euler": render_euler_to_bpy(node.transform.euler()),
                "scale": render_scale_to_bpy(node.transform.scale),
            });
            if let Some(entry) = scene.mesh_entry(node.id) {
                let stats = entry.bmesh.stats();
                value["mesh"] = json!({
                    "vertices": stats.verts,
                    "edges": stats.edges,
                    "faces": stats.faces,
                    "modifiers": entry.modifiers.len(),
                });
            }
            value
        })
        .collect();
    Ok(json!({
        "ok": true,
        "summary": format!("{} objects, {} selected", scene.nodes.len(), scene.selected.is_some() as u8),
        "convention": {
            "up_axis": "Z",
            "forward_axis": "-Y",
            "units": "metres",
            "rotation_units": "radians",
            "rotation_order": "XYZ",
        },
        "selected": scene.selected,
        "nodes": nodes,
        "timeline": {
            "frame": scene.timeline.frame,
            "start": scene.timeline.frame_start,
            "end": scene.timeline.frame_end,
            "fps": scene.timeline.fps,
        },
        "warnings": [],
        "next_steps": ["object_get_info", "object_create", "mesh_get_modeling_guide"],
    }))
}

fn scene_clear(scene: &mut Scene, history: &mut History, record: bool) -> Result<Value, String> {
    mutate(scene, history, record, |scene| {
        let removed = scene
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, NodeKind::Mesh { .. } | NodeKind::Empty | NodeKind::Armature { .. }))
            .count();
        scene.nodes.retain(|node| {
            !matches!(
                node.kind,
                NodeKind::Mesh { .. } | NodeKind::Empty | NodeKind::Armature { .. }
            )
        });
        scene.meshes.clear();
        scene.skinning.clear();
        scene.selected = None;
        scene.revision += 1;
        Ok(json!({
            "ok": true,
            "summary": format!("Removed {removed} object(s); camera and lights kept."),
            "mesh": Value::Null,
            "selection": Value::Null,
            "warnings": [],
            "next_steps": ["object_create"],
        }))
    })
}

fn object_info(scene: &Scene, id: NodeId) -> Value {
    let Some(node) = scene.node(id) else {
        return Value::Null;
    };
    let mut value = json!({
        "id": node.id,
        "name": node.name,
        "type": match &node.kind {
            NodeKind::Empty => "empty",
            NodeKind::Mesh { .. } => "mesh",
            NodeKind::Camera => "camera",
            NodeKind::Light { .. } => "light",
            NodeKind::Armature { .. } => "armature",
        },
        "parent": node.parent,
        "visible": node.visible,
        "location": render_to_bpy(node.transform.position),
        "rotation_euler": render_euler_to_bpy(node.transform.euler()),
        "rotation_quaternion": render_quat_to_bpy(node.transform.rotation),
        "scale": render_scale_to_bpy(node.transform.scale),
    });
    if let Some(entry) = scene.mesh_entry(id) {
        let stats = entry.bmesh.stats();
        let (min, max) = local_bounds(&entry.bmesh);
        let size_bpy = render_dimensions_to_bpy((max - min).to_array());
        let scale = render_scale_to_bpy(node.transform.scale);
        value["mesh"] = mesh_info_json(scene, id);
        value["dimensions"] = json!([
            size_bpy[0] * scale[0].abs(),
            size_bpy[1] * scale[1].abs(),
            size_bpy[2] * scale[2].abs(),
        ]);
        value["local_size"] = json!(size_bpy);
        value["stats"] = json!({
            "vertices": stats.verts,
            "edges": stats.edges,
            "faces": stats.faces,
        });
        value["material"] = match &node.kind {
            NodeKind::Mesh { material, .. } => material.summary_json(),
            _ => Value::Null,
        };
    }
    value
}

fn local_bounds(mesh: &BMesh) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for vert in &mesh.verts {
        let p = Vec3::from(vert.co);
        min = min.min(p);
        max = max.max(p);
    }
    if mesh.verts.is_empty() {
        (Vec3::ZERO, Vec3::ZERO)
    } else {
        (min, max)
    }
}

fn object_get_info(scene: &Scene, params: &Value) -> Result<Value, String> {
    let id = resolve_node(scene, params)?;
    Ok(json!({
        "ok": true,
        "summary": format!("Object {id}: {}", scene.node(id).map(|n| n.name.clone()).unwrap_or_default()),
        "object": object_info(scene, id),
        "mesh": mesh_info_json(scene, id),
        "warnings": [],
        "next_steps": ["object_modify", "mesh_get_topology", "mesh_select"],
    }))
}

fn primitive_options(params: &Value) -> PrimitiveOptions {
    let mut options = PrimitiveOptions::default();
    if let Some(size) = number_opt(params, "size") {
        options.size = size;
    }
    if let Some(radius) = number_opt(params, "radius") {
        options.radius = radius;
    }
    if let Some(radius2) = number_opt(params, "radius2") {
        options.radius2 = radius2;
    }
    if let Some(depth) = number_opt(params, "depth") {
        options.depth = depth;
    }
    if let Some(vertices) = params.get("vertices").and_then(Value::as_u64) {
        options.vertices = vertices.clamp(3, 256) as u32;
    }
    if let Some(rings) = params
        .get("rings")
        .or_else(|| params.get("ring_count"))
        .and_then(Value::as_u64)
    {
        options.ring_count = rings.clamp(3, 128) as u32;
    }
    if let Some(subdivisions) = params.get("subdivisions").and_then(Value::as_u64) {
        options.subdivisions = subdivisions.clamp(1, 6) as u32;
    }
    if let Some(segments) = params.get("major_segments").and_then(Value::as_u64) {
        options.major_segments = segments.clamp(3, 256) as u32;
    }
    if let Some(segments) = params.get("minor_segments").and_then(Value::as_u64) {
        options.minor_segments = segments.clamp(3, 128) as u32;
    }
    if let Some(radius) = number_opt(params, "major_radius") {
        options.major_radius = radius;
    }
    if let Some(radius) = number_opt(params, "minor_radius") {
        options.minor_radius = radius;
    }
    options
}

pub(crate) fn insert_mesh_node(
    scene: &mut Scene,
    mesh: BMesh,
    name: String,
    material: Material,
    primitive: Option<ScenePrimitive>,
) -> NodeId {
    let id = scene.next_id;
    scene.next_id += 1;
    let render = mesh.to_render_mesh();
    scene.nodes.push(SceneNode {
        id,
        name,
        parent: None,
        transform: Transform::default(),
        visible: true,
        kind: NodeKind::Mesh {
            mesh: render,
            material,
            primitive,
        },
    });
    scene.meshes.insert(
        id,
        MeshEntry {
            bmesh: mesh,
            modifiers: Vec::new(),
        },
    );
    scene.selected = Some(id);
    scene.revision += 1;
    id
}

fn parse_primitive(params: &Value) -> Result<PrimKind, String> {
    let name = params
        .get("primitive")
        .or_else(|| params.get("type"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            "object_create needs \"primitive\": cube, sphere, ico_sphere, cylinder, cone, plane, circle or torus."
                .to_string()
        })?;
    PrimKind::parse(name).ok_or_else(|| {
        format!(
            "Unknown primitive \"{name}\". Use cube, sphere, ico_sphere, cylinder, cone, plane, circle or torus."
        )
    })
}

fn object_create(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let kind = parse_primitive(params)?;
    let options = primitive_options(params);
    let mesh = primitives::make(kind, options);
    let base = params
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| kind.as_str().replace('_', " ").to_string());
    let name = unique_name(scene, &base);
    let primitive = match kind {
        PrimKind::Cube => Some(ScenePrimitive::Cube),
        PrimKind::Plane => Some(ScenePrimitive::Plane),
        PrimKind::Circle => None,
        PrimKind::UvSphere | PrimKind::IcoSphere => Some(ScenePrimitive::Sphere),
        PrimKind::Cylinder => Some(ScenePrimitive::Cylinder),
        PrimKind::Cone => Some(ScenePrimitive::Cone),
        PrimKind::Torus => Some(ScenePrimitive::Torus),
    };
    mutate(scene, history, record, |scene| {
        let material = Material {
            base_color: array4(params, "base_color").unwrap_or([0.72, 0.74, 0.78, 1.0]),
            roughness: number(params, "roughness", 0.75),
            metallic: number(params, "metallic", 0.0),
            ..Default::default()
        };
        let id = insert_mesh_node(scene, mesh, name.clone(), material, primitive);
        let node = scene.node_mut(id).unwrap();
        if let Some(location) = array3(params, "location") {
            node.transform.position = bpy_to_render(location);
        }
        if let Some(euler) = array3(params, "rotation_euler") {
            node.transform.rotation = glam::Quat::from_euler(
                glam::EulerRot::XYZ,
                bpy_euler_to_render(euler)[0],
                bpy_euler_to_render(euler)[1],
                bpy_euler_to_render(euler)[2],
            )
            .to_array();
        }
        if let Some(scale) = array3(params, "scale") {
            node.transform.scale = bpy_scale_to_render(scale);
        }
        scene.sync_mesh_render(id)?;
        Ok(json!({
            "ok": true,
            "summary": format!("Created {} \"{}\"", kind.as_str(), name),
            "object_id": id,
            "object": object_info(scene, id),
            "mesh": mesh_info_json(scene, id),
            "selection": scene.mesh_entry(id).map(|entry| selection_json(&entry.bmesh)),
            "warnings": [],
            "next_steps": ["mesh_select", "mesh_extrude_region", "modifier_add"],
        }))
    })
}

fn object_modify(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = resolve_node(scene, params)?;
    let dimensions = array3(params, "dimensions");
    let dimension_scale = dimensions.and_then(|dimensions| {
        let entry = scene.meshes.get(&id)?;
        let node = scene.node(id)?;
        let (min, max) = local_bounds(&entry.bmesh);
        let local = render_dimensions_to_bpy((max - min).to_array());
        let mut scale = render_scale_to_bpy(node.transform.scale);
        for axis in 0..3 {
            if local[axis].abs() > 1e-6 && dimensions[axis] > 0.0 {
                scale[axis] = dimensions[axis] / local[axis].abs();
            }
        }
        Some(scale)
    });
    mutate(scene, history, record, |scene| {
        let node = scene
            .node_mut(id)
            .ok_or_else(|| "Object disappeared before modification.".to_string())?;
        if let Some(location) = array3(params, "location") {
            node.transform.position = bpy_to_render(location);
        }
        if let Some(euler) = array3(params, "rotation_euler") {
            let rendered = bpy_euler_to_render(euler);
            node.transform.set_euler(rendered[0], rendered[1], rendered[2]);
        }
        if let Some(quaternion) = array4(params, "rotation_quaternion") {
            node.transform.rotation = bpy_quat_to_render(quaternion);
        }
        if let Some(scale) = array3(params, "scale") {
            node.transform.scale = bpy_scale_to_render(scale);
        }
        if let Some(visible) = params.get("visible").and_then(Value::as_bool) {
            node.visible = visible;
        }
        if let Some(name) = params.get("new_name").and_then(Value::as_str) {
            node.name = name.to_string();
        }
        if let Some(scale) = dimension_scale {
            node.transform.scale = bpy_scale_to_render(scale);
        }
        scene.revision += 1;
        Ok(json!({
            "ok": true,
            "summary": format!("Updated object {id}"),
            "object": object_info(scene, id),
            "mesh": mesh_info_json(scene, id),
            "selection": scene.mesh_entry(id).map(|entry| selection_json(&entry.bmesh)),
            "warnings": [],
            "next_steps": ["object_get_info", "view_screenshot"],
        }))
    })
}

fn object_delete(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    mutate(scene, history, record, |scene| {
        if boolean(params, "all", false) {
            let removed = scene.nodes.len();
            scene.nodes.clear();
            scene.meshes.clear();
            scene.skinning.clear();
            scene.selected = None;
            scene.revision += 1;
            return Ok(report(scene, None, &format!("Deleted {removed} objects"), &[], &["object_create"]));
        }
        let id = resolve_node(scene, params)?;
        let name = scene.node(id).map(|n| n.name.clone()).unwrap_or_default();
        if !scene.delete_node(id) {
            return Err(format!("Object {id} could not be deleted."));
        }
        Ok(report(
            scene,
            None,
            &format!("Deleted \"{name}\""),
            &[],
            &["scene_get_info", "object_create"],
        ))
    })
}

fn object_select(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    mutate(scene, history, record, |scene| {
        if params.get("name").and_then(Value::as_str) == Some("")
            || boolean(params, "none", false)
        {
            scene.selected = None;
        } else {
            let id = resolve_node(scene, params)?;
            scene.selected = Some(id);
        }
        Ok(json!({
            "ok": true,
            "summary": "Selection updated",
            "selected": scene.selected,
            "object": scene.selected.map(|id| object_info(scene, id)),
            "mesh": scene.selected.map(|id| mesh_info_json(scene, id)),
            "warnings": [],
            "next_steps": ["mesh_select", "object_get_info"],
        }))
    })
}

// ---------------------------------------------------------------------------
// Mesh creation and readback
// ---------------------------------------------------------------------------

fn mesh_create_from_faces(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let vertices = params
        .get("vertices")
        .and_then(Value::as_array)
        .ok_or_else(|| "mesh_create_from_faces needs \"vertices\": an array of [x, y, z] Blender positions.".to_string())?;
    let mut converted = Vec::with_capacity(vertices.len());
    for (index, vertex) in vertices.iter().enumerate() {
        let values = vertex
            .as_array()
            .filter(|v| v.len() == 3)
            .ok_or_else(|| format!("Vertex {index} must be [x, y, z] in Blender space."))?;
        converted.push(bpy_to_render([
            values[0].as_f64().unwrap_or(0.0) as f32,
            values[1].as_f64().unwrap_or(0.0) as f32,
            values[2].as_f64().unwrap_or(0.0) as f32,
        ]));
    }
    let faces = params
        .get("faces")
        .and_then(Value::as_array)
        .ok_or_else(|| "mesh_create_from_faces needs \"faces\": an array of vertex-index arrays (quads and n-gons allowed).".to_string())?;
    let mut loops = Vec::with_capacity(faces.len());
    for (index, face) in faces.iter().enumerate() {
        let values = face
            .as_array()
            .ok_or_else(|| format!("Face {index} must be an array of vertex indices."))?;
        loops.push(
            values
                .iter()
                .filter_map(Value::as_u64)
                .map(|v| v as usize)
                .collect::<Vec<_>>(),
        );
    }
    let mesh = BMesh::from_faces(&converted, &loops)?;
    let name = unique_name(
        scene,
        params.get("name").and_then(Value::as_str).unwrap_or("Mesh"),
    );
    mutate(scene, history, record, |scene| {
        let material = Material {
            base_color: array4(params, "base_color").unwrap_or([0.72, 0.74, 0.78, 1.0]),
            ..Default::default()
        };
        let id = insert_mesh_node(scene, mesh.clone(), name.clone(), material, None);
        scene.sync_mesh_render(id)?;
        Ok(json!({
            "ok": true,
            "summary": format!("Created mesh \"{name}\" with {} vertices and {} faces", mesh.stats().verts, mesh.stats().faces),
            "object_id": id,
            "object": object_info(scene, id),
            "mesh": mesh_info_json(scene, id),
            "selection": scene.mesh_entry(id).map(|entry| selection_json(&entry.bmesh)),
            "warnings": [],
            "next_steps": ["mesh_select", "mesh_extrude_region", "mesh_get_topology"],
        }))
    })
}

fn mesh_get_topology(scene: &Scene, params: &Value) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let entry = mesh_entry(scene, id)?;
    let mesh = &entry.bmesh;
    let offset = integer(params, "offset", 0) as usize;
    let limit = integer(params, "limit", 200).clamp(1, 5000) as usize;
    let include_uvs = boolean(params, "include_uvs", true);
    let verts: Vec<Value> = mesh
        .verts
        .iter()
        .enumerate()
        .skip(offset)
        .take(limit)
        .map(|(index, vert)| {
            json!({
                "index": index,
                "co": render_to_bpy(vert.co),
                "selected": vert.selected,
            })
        })
        .collect();
    let edges: Vec<Value> = mesh
        .edges
        .iter()
        .enumerate()
        .skip(offset)
        .take(limit)
        .map(|(index, edge)| {
            json!({
                "index": index,
                "verts": edge.v,
                "selected": edge.selected,
                "sharp": edge.sharp,
                "seam": edge.seam,
            })
        })
        .collect();
    let faces: Vec<Value> = mesh
        .faces
        .iter()
        .enumerate()
        .skip(offset)
        .take(limit)
        .map(|(index, face)| {
            let mut value = json!({
                "index": index,
                "verts": face.loops.iter().map(|l| l.vert).collect::<Vec<_>>(),
                "smooth": face.smooth,
                "material": face.material,
                "selected": face.selected,
                "normal": render_to_bpy(mesh.face_normal(index).to_array()),
            });
            if include_uvs {
                value["uvs"] = json!(face.loops.iter().map(|l| l.uv).collect::<Vec<_>>());
            }
            value
        })
        .collect();
    let stats = mesh.stats();
    Ok(json!({
        "ok": true,
        "summary": format!(
            "Mesh {id}: {} vertices, {} edges, {} faces ({} triangles, Euler {})",
            stats.verts, stats.edges, stats.faces, stats.tris, stats.euler
        ),
        "object_id": id,
        "stats": {
            "vertices": stats.verts,
            "edges": stats.edges,
            "faces": stats.faces,
            "triangles": stats.tris,
            "euler": stats.euler,
        },
        "validation": mesh_info_json(scene, id)["validation"].clone(),
        "selection": selection_json(mesh),
        "vertices": verts,
        "edges": edges,
        "faces": faces,
        "offset": offset,
        "limit": limit,
        "truncated": [
            stats.verts > offset + limit,
            stats.edges > offset + limit,
            stats.faces > offset + limit,
        ],
        "warnings": [],
        "next_steps": ["mesh_select", "mesh_extrude_region", "mesh_get_modeling_guide"],
    }))
}

// ---------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------

fn component_faces(mesh: &BMesh, seed: usize) -> HashSet<usize> {
    let mut visited = HashSet::new();
    let mut stack = vec![seed];
    visited.insert(seed);
    while let Some(face) = stack.pop() {
        for edge in mesh.face_edges(face) {
            for other in mesh.edge_faces(edge) {
                if visited.insert(other) {
                    stack.push(other);
                }
            }
        }
    }
    visited
}

fn component_edges(mesh: &BMesh, seed: usize) -> HashSet<usize> {
    let mut visited = HashSet::new();
    let mut stack = vec![seed];
    visited.insert(seed);
    while let Some(edge) = stack.pop() {
        for &vert in &mesh.edges[edge].v {
            for other in mesh.vertex_edges(vert) {
                if visited.insert(other as usize) {
                    stack.push(other as usize);
                }
            }
        }
    }
    visited
}

/// All edges reachable from `seed` by crossing quads to their opposite edge.
fn edge_loop(mesh: &BMesh, seed: usize) -> HashSet<usize> {
    let mut result = HashSet::new();
    result.insert(seed);
    let mut queue = vec![seed];
    while let Some(edge) = queue.pop() {
        for face in mesh.edge_faces(edge as u32) {
            let face = &mesh.faces[face];
            if face.loops.len() != 4 {
                continue;
            }
            if let Some(index) = face.loops.iter().position(|l| l.edge == edge as u32) {
                let opposite = face.loops[(index + 2) % 4].edge as usize;
                if result.insert(opposite) {
                    queue.push(opposite);
                }
            }
        }
    }
    result
}

fn edge_predicate(mesh: &BMesh, wants: impl Fn(usize, &BMesh) -> bool) -> HashSet<usize> {
    (0..mesh.edges.len())
        .filter(|&edge| wants(edge, mesh))
        .collect()
}

fn mesh_select(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let mode_name = params.get("mode").and_then(Value::as_str).unwrap_or("face");
    let mode = SelectMode::parse(mode_name)
        .ok_or_else(|| "mode must be \"vertex\", \"edge\" or \"face\".".to_string())?;
    let by = params.get("by").and_then(Value::as_str).unwrap_or("all");
    let select = boolean(params, "select", true);
    mutate(scene, history, record, |scene| {
        let entry = scene
            .mesh_entry_mut(id)
            .ok_or_else(|| "Mesh has no editable topology.".to_string())?;
        let mesh = &mut entry.bmesh;
        let report_note;
        match by {
            "all" => {
                operators::set_selection_all(mesh, mode, select);
                report_note = format!("{} all {}s", if select { "selected" } else { "deselected" }, mode_name);
            }
            "none" => {
                operators::set_selection_all(mesh, mode, false);
                report_note = "cleared selection".to_string();
            }
            "index" => {
                let list = indices(params, "indices");
                if list.is_empty() {
                    return Err("by=\"index\" needs a non-empty \"indices\" array.".into());
                }
                operators::select_indices(mesh, mode, &list, select)?;
                report_note = format!("{} {} {}(s)", if select { "selected" } else { "deselected" }, list.len(), mode_name);
            }
            "linked" => {
                let seed = params
                    .get("seed")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                operators::set_selection_all(mesh, mode, false);
                match mode {
                    SelectMode::Face => {
                        if seed >= mesh.faces.len() {
                            return Err(format!("Seed face {seed} is out of range; the mesh has {} faces.", mesh.faces.len()));
                        }
                        for face in component_faces(mesh, seed) {
                            mesh.faces[face].selected = select;
                        }
                    }
                    SelectMode::Edge => {
                        if seed >= mesh.edges.len() {
                            return Err(format!("Seed edge {seed} is out of range; the mesh has {} edges.", mesh.edges.len()));
                        }
                        for edge in component_edges(mesh, seed) {
                            mesh.edges[edge].selected = select;
                        }
                    }
                    SelectMode::Vertex => {
                        if seed >= mesh.verts.len() {
                            return Err(format!("Seed vertex {seed} is out of range; the mesh has {} vertices.", mesh.verts.len()));
                        }
                        let mut visited = HashSet::new();
                        let mut stack = vec![seed as u32];
                        visited.insert(seed as u32);
                        while let Some(vert) = stack.pop() {
                            for edge in mesh.vertex_edges(vert) {
                                let other = if mesh.edges[edge as usize].v[0] == vert {
                                    mesh.edges[edge as usize].v[1]
                                } else {
                                    mesh.edges[edge as usize].v[0]
                                };
                                if visited.insert(other) {
                                    stack.push(other);
                                }
                            }
                        }
                        for vert in visited {
                            mesh.verts[vert as usize].selected = select;
                        }
                    }
                }
                operators::sync_selection(mesh, mode);
                report_note = format!("{} linked {mode_name} island at {seed}", if select { "selected" } else { "deselected" });
            }
            "material" => {
                let material = integer(params, "material", 0) as u16;
                for face in &mut mesh.faces {
                    face.selected = select && face.material == material;
                }
                operators::sync_selection(mesh, SelectMode::Face);
                report_note = format!("selected faces with material {material}");
            }
            "facing" | "normal_direction" => {
                let direction = array3(params, "direction").unwrap_or([0.0, 0.0, 1.0]);
                let render_dir = Vec3::from(bpy_to_render(direction)).normalize_or_zero();
                let min_dot = number(params, "min_dot", 0.5);
                operators::set_selection_all(mesh, SelectMode::Face, false);
                let mut count = 0;
                for face in 0..mesh.faces.len() {
                    if mesh.face_normal(face).dot(render_dir) >= min_dot {
                        mesh.faces[face].selected = select;
                        count += 1;
                    }
                }
                operators::sync_selection(mesh, SelectMode::Face);
                report_note = format!("selected {count} face(s) facing {:?}", direction);
            }
            "loop" => {
                let seed = params.get("seed").and_then(Value::as_u64).unwrap_or(0) as usize;
                if seed >= mesh.edges.len() {
                    return Err(format!("Seed edge {seed} is out of range; the mesh has {} edges. Call mesh_get_topology.", mesh.edges.len()));
                }
                let loop_edges = edge_loop(mesh, seed);
                operators::set_selection_all(mesh, SelectMode::Edge, false);
                for edge in loop_edges {
                    mesh.edges[edge].selected = select;
                }
                operators::sync_selection(mesh, SelectMode::Edge);
                report_note = format!("{} edge loop through edge {seed}", if select { "selected" } else { "deselected" });
            }
            "boundary" | "sharp" | "non_manifold" => {
                let wanted = edge_predicate(mesh, |edge, mesh| match by {
                    "boundary" => mesh.edge_faces(edge as u32).len() == 1,
                    "sharp" => mesh.edges[edge].sharp,
                    _ => mesh.edge_faces(edge as u32).len() != 2,
                });
                operators::set_selection_all(mesh, mode, false);
                match mode {
                    SelectMode::Edge => {
                        for edge in wanted {
                            mesh.edges[edge].selected = select;
                        }
                    }
                    SelectMode::Face => {
                        for edge in wanted {
                            for face in mesh.edge_faces(edge as u32) {
                                mesh.faces[face].selected = select;
                            }
                        }
                    }
                    SelectMode::Vertex => {
                        for edge in wanted {
                            for vert in mesh.edges[edge].v {
                                mesh.verts[vert as usize].selected = select;
                            }
                        }
                    }
                }
                operators::sync_selection(mesh, mode);
                report_note = format!("{} {by} elements", if select { "selected" } else { "deselected" });
            }
            "box" => {
                let min = array3(params, "min").unwrap_or([-1.0, -1.0, -1.0]);
                let max = array3(params, "max").unwrap_or([1.0, 1.0, 1.0]);
                let min = Vec3::from(bpy_to_render(min));
                let max = Vec3::from(bpy_to_render(max));
                let inside = |p: Vec3| (0..3).all(|axis| p[axis] >= min[axis] && p[axis] <= max[axis]);
                operators::set_selection_all(mesh, mode, false);
                match mode {
                    SelectMode::Vertex => {
                        for vert in 0..mesh.verts.len() {
                            if inside(Vec3::from(mesh.verts[vert].co)) {
                                mesh.verts[vert].selected = select;
                            }
                        }
                    }
                    SelectMode::Edge => {
                        for edge in 0..mesh.edges.len() {
                            if mesh.edges[edge].v.iter().any(|&v| inside(Vec3::from(mesh.verts[v as usize].co))) {
                                mesh.edges[edge].selected = select;
                            }
                        }
                    }
                    SelectMode::Face => {
                        for face in 0..mesh.faces.len() {
                            if mesh.faces[face].loops.iter().any(|l| inside(Vec3::from(mesh.verts[l.vert as usize].co))) {
                                mesh.faces[face].selected = select;
                            }
                        }
                    }
                }
                operators::sync_selection(mesh, mode);
                report_note = format!("{} elements inside the box", if select { "selected" } else { "deselected" });
            }
            other => {
                return Err(format!(
                    "Unknown selection method \"{other}\". Use all, none, index, linked, loop, material, facing, boundary, sharp, non_manifold or box. Call mesh_get_topology to inspect the mesh."
                ))
            }
        }
        let selected = selection_json(mesh);
        scene.revision += 1;
        Ok(json!({
            "ok": true,
            "summary": report_note,
            "mesh": mesh_info_json(scene, id),
            "selection": selected,
            "warnings": [],
            "next_steps": ["mesh_extrude_region", "mesh_inset", "mesh_bevel", "mesh_loopcut"],
        }))
    })
}

// ---------------------------------------------------------------------------
// Mesh operators
// ---------------------------------------------------------------------------

fn mesh_extrude_region(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let translate = bpy_to_render(array3(params, "translate").unwrap_or([0.0, 0.0, 0.0]));
    let along = number(params, "move_along_normal", 0.0);
    if Vec3::from(translate).length_squared() < 1e-12 && along.abs() < 1e-12 {
        return Err("Extrude needs a non-zero translate or move_along_normal.".into());
    }
    bmesh_op(scene, history, record, id, "Extruded the selected region", |mesh| {
        operators::extrude_region(mesh, Vec3::from(translate), along)
    })
}

fn mesh_inset(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let thickness = number(params, "thickness", 0.05);
    let depth = number(params, "depth", 0.0);
    let even = boolean(params, "use_even_offset", false);
    bmesh_op(scene, history, record, id, "Inset the selected region", |mesh| {
        operators::inset_region(mesh, thickness, depth, even)
    })
}

fn mesh_bevel(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let offset = number(params, "offset", 0.1);
    let segments = integer(params, "segments", 1).clamp(1, 64) as u32;
    let affect = params.get("affect").and_then(Value::as_str).unwrap_or("EDGES");
    let profile = number(params, "profile", 0.5);
    let angle_limit = number(params, "angle_limit_deg", 30.0);
    bmesh_op(scene, history, record, id, "Beveled selected topology", |mesh| {
        let mut result = operators::bevel_edges(mesh, offset, segments, affect)?;
        if (profile - 0.5).abs() > 1e-3 {
            result.warnings.push(format!(
                "profile={profile} is recorded but Forge bevels use a circular chamfer (see DEVIATIONS.md)."
            ));
        }
        if (angle_limit - 30.0).abs() > 1e-3 {
            result.warnings.push(format!(
                "angle_limit_deg={angle_limit} is recorded but Forge bevels all selected edges (see DEVIATIONS.md)."
            ));
        }
        Ok(result)
    })
}

fn mesh_loopcut(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let edge = params.get("edge_index").and_then(Value::as_u64).map(|v| v as usize);
    let cuts = integer(params, "number_cuts", 1).clamp(1, 16) as u32;
    bmesh_op(scene, history, record, id, "Cut a quad loop", |mesh| {
        operators::loop_cut(mesh, edge, cuts)
    })
}

fn mesh_subdivide(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let cuts = integer(params, "number_cuts", 1).clamp(1, 16) as u32;
    bmesh_op(scene, history, record, id, "Subdivided selected faces", |mesh| {
        operators::subdivide(mesh, cuts)
    })
}

fn mesh_remove_doubles(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let threshold = number(params, "threshold", 0.0001);
    bmesh_op(scene, history, record, id, "Merged coincident vertices", |mesh| {
        operators::remove_doubles(mesh, threshold)
    })
}

fn mesh_dissolve(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let mode = params.get("mode").and_then(Value::as_str).unwrap_or("faces").to_string();
    bmesh_op(scene, history, record, id, "Dissolved selected topology", |mesh| {
        operators::dissolve(mesh, &mode)
    })
}

fn mesh_delete(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let mode = params.get("mode").and_then(Value::as_str).unwrap_or("faces").to_string();
    bmesh_op(scene, history, record, id, "Deleted selected topology", |mesh| {
        operators::delete(mesh, &mode)
    })
}

fn mesh_bridge(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    bmesh_op(scene, history, record, id, "Bridged two edge loops", |mesh| {
        operators::bridge_edge_loops(mesh)
    })
}

fn mesh_fill(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    bmesh_op(scene, history, record, id, "Filled selected edge loops", |mesh| {
        operators::fill(mesh)
    })
}

fn mesh_normals(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let action = params.get("action").and_then(Value::as_str).unwrap_or("make_consistent");
    bmesh_op(scene, history, record, id, "Updated normals", |mesh| match action {
        "flip" => operators::flip_normals(mesh),
        "make_consistent" | "recalculate" => operators::normals_make_consistent(mesh),
        other => Err(format!(
            "Unknown normals action \"{other}\"; use \"flip\" or \"make_consistent\"."
        )),
    })
}

fn mesh_shade(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let smooth = boolean(params, "smooth", true);
    let angle = number(params, "auto_smooth_angle_deg", 30.0);
    let sharp = params.get("sharp").and_then(Value::as_bool);
    let seam = params.get("seam").and_then(Value::as_bool);
    bmesh_op(scene, history, record, id, "Updated shading and edge marks", |mesh| {
        let mut result = operators::shade(mesh, smooth, angle);
        if let Some(value) = sharp {
            let marked = operators::mark(mesh, true, value)?;
            result.warnings.extend(marked.warnings);
            result.note = Some(match result.note {
                Some(note) => format!("{note}; {}", marked.note.unwrap_or_default()),
                None => marked.note.unwrap_or_default(),
            });
        }
        if let Some(value) = seam {
            let marked = operators::mark(mesh, false, value)?;
            result.warnings.extend(marked.warnings);
            result.note = Some(match result.note {
                Some(note) => format!("{note}; {}", marked.note.unwrap_or_default()),
                None => marked.note.unwrap_or_default(),
            });
        }
        Ok(result)
    })
}

fn mesh_guide(scene: &Scene, params: &Value) -> Result<Value, String> {
    let id = params
        .get("id")
        .and_then(Value::as_u64)
        .map(|v| v as NodeId)
        .or(scene.selected);
    Ok(json!({
        "ok": true,
        "summary": "Forge modeling guide (Blender Z-up, metres, radians)",
        "guide": MODELING_GUIDE,
        "line_count": MODELING_GUIDE.lines().count(),
        "mesh": id.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
        "selection": id
            .and_then(|id| scene.mesh_entry(id))
            .map(|entry| selection_json(&entry.bmesh))
            .unwrap_or(Value::Null),
        "warnings": [],
        "next_steps": ["object_create", "mesh_select", "mesh_extrude_region"],
    }))
}

// ---------------------------------------------------------------------------
// Modifiers
// ---------------------------------------------------------------------------

fn modifier_from_params(params: &Value) -> Result<Modifier, String> {
    let kind_name = params
        .get("type")
        .or_else(|| params.get("modifier"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            "modifier_add needs \"type\": mirror, array, solidify, bevel or subdivision_surface."
                .to_string()
        })?;
    let kind = match kind_name {
        "mirror" => {
            let axis = params.get("axis").and_then(Value::as_str).unwrap_or("X");
            let index = match axis.to_ascii_uppercase().as_str() {
                "X" | "0" => 0,
                "Y" | "1" => 1,
                "Z" | "2" => 2,
                other => return Err(format!("Mirror axis must be X, Y, Z or 0, 1, 2; got \"{other}\".")),
            };
            ModifierKind::Mirror {
                axis: index,
                use_clip: boolean(params, "use_clip", false),
                use_mirror_merge: boolean(params, "use_mirror_merge", true),
                merge_threshold: number(params, "merge_threshold", 0.001),
            }
        }
        "array" => ModifierKind::Array {
            count: integer(params, "count", 2).clamp(1, 200) as u32,
            offset: array3(params, "offset").unwrap_or([1.0, 0.0, 0.0]),
            use_relative_offset: boolean(params, "use_relative_offset", true),
        },
        "solidify" => ModifierKind::Solidify {
            thickness: number(params, "thickness", 0.1),
            offset: number(params, "offset", -1.0),
        },
        "bevel" => ModifierKind::Bevel {
            offset: number(params, "offset", 0.05),
            segments: integer(params, "segments", 1).clamp(1, 64) as u32,
            angle_limit_deg: number(params, "angle_limit_deg", 30.0),
        },
        "subdivision_surface" | "subsurf" => ModifierKind::SubdivisionSurface {
            levels: integer(params, "levels", 1).clamp(1, 6) as u32,
        },
        other => {
            return Err(format!(
                "Unknown modifier \"{other}\". Use mirror, array, solidify, bevel or subdivision_surface."
            ))
        }
    };
    let base = kind_name.replace('_', " ");
    Ok(Modifier {
        name: params
            .get("modifier_name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or(base),
        enabled: boolean(params, "enabled", true),
        kind,
    })
}

fn modifier_add(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    let modifier = modifier_from_params(params)?;
    mutate(scene, history, record, |scene| {
        {
            let entry = scene
                .mesh_entry_mut(id)
                .ok_or_else(|| "Mesh has no editable topology.".to_string())?;
            entry.modifiers.push(modifier);
        }
        scene.sync_mesh_render(id)?;
        Ok(report(
            scene,
            Some(id),
            "Added modifier",
            &[],
            &["modifier_apply", "modifier_remove", "view_screenshot"],
        ))
    })
}

fn modifier_remove(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    mutate(scene, history, record, |scene| {
        let entry = scene
            .mesh_entry_mut(id)
            .ok_or_else(|| "Mesh has no editable topology.".to_string())?;
        let index = if let Some(index) = params.get("index").and_then(Value::as_u64) {
            index as usize
        } else if let Some(name) = params.get("modifier_name").and_then(Value::as_str) {
            entry
                .modifiers
                .iter()
                .position(|m| m.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| format!("No modifier named \"{name}\"."))?
        } else if !entry.modifiers.is_empty() {
            entry.modifiers.len() - 1
        } else {
            return Err("The mesh has no modifiers to remove.".into());
        };
        if index >= entry.modifiers.len() {
            return Err(format!(
                "Modifier index {index} is out of range; the stack has {} modifier(s).",
                entry.modifiers.len()
            ));
        }
        entry.modifiers.remove(index);
        scene.sync_mesh_render(id)?;
        Ok(report(
            scene,
            Some(id),
            "Removed modifier",
            &[],
            &["modifier_add", "object_get_info"],
        ))
    })
}

fn modifier_apply(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = active_mesh(scene, params)?;
    mutate(scene, history, record, |scene| {
        let entry = scene
            .mesh_entry_mut(id)
            .ok_or_else(|| "Mesh has no editable topology.".to_string())?;
        if entry.modifiers.is_empty() {
            return Err("The mesh has no modifiers to apply.".into());
        }
        let index = params
            .get("index")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        if index >= entry.modifiers.len() {
            return Err(format!(
                "Modifier index {index} is out of range; the stack has {} modifier(s).",
                entry.modifiers.len()
            ));
        }
        let modifier = entry.modifiers[index].clone();
        let applied = evaluate_modifiers(&entry.bmesh, &[modifier.clone()])?;
        entry.bmesh = applied;
        entry.modifiers.remove(index);
        scene.sync_mesh_render(id)?;
        Ok(report(
            scene,
            Some(id),
            &format!("Applied modifier \"{}\"", modifier.name),
            &[],
            &["mesh_get_topology", "modifier_add"],
        ))
    })
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

fn material_set(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let id = resolve_node(scene, params)?;
    ensure_mesh(scene, id)?;
    let texture_path = params
        .get("texture_path")
        .and_then(Value::as_str)
        .map(str::to_string);
    let texture = match &texture_path {
        Some(path) => Some(crate::texture::from_image_file(path, None).map_err(|error| {
            format!("material_set could not load \"{path}\": {error}. Check the file path and use a PNG or JPEG.")
        })?),
        None => None,
    };
    let texture_slot = params
        .get("texture_slot")
        .and_then(Value::as_str)
        .unwrap_or("albedo")
        .to_string();
    mutate(scene, history, record, |scene| {
        let material = scene
            .material_mut(id)
            .ok_or_else(|| "Object is not a mesh.".to_string())?;
        if let Some(tex) = texture {
            match texture_slot.as_str() {
                "albedo" | "base_color" => material.albedo = Some(tex),
                "roughness" => material.roughness_map = Some(tex),
                "normal" => material.normal_map = Some(tex),
                other => {
                    return Err(format!(
                        "Unknown texture_slot \"{other}\"; use albedo, roughness or normal."
                    ))
                }
            }
        }
        if let Some(color) = array4(params, "base_color") {
            material.base_color = color;
        }
        if let Some(value) = number_opt(params, "roughness") {
            material.roughness = value.clamp(0.0, 1.0);
        }
        if let Some(value) = number_opt(params, "metallic") {
            material.metallic = value.clamp(0.0, 1.0);
        }
        scene.revision += 1;
        Ok(json!({
            "ok": true,
            "summary": "Updated material",
            "mesh": mesh_info_json(scene, id),
            "selection": scene.mesh_entry(id).map(|entry| selection_json(&entry.bmesh)),
            "material": scene.material_mut(id).map(|m| m.summary_json()),
            "warnings": [],
            "next_steps": ["material_generate_texture", "view_screenshot"],
        }))
    })
}

fn pattern_from_name(name: &str) -> Result<TexturePattern, String> {
    match name {
        "checkerboard" => Ok(TexturePattern::Checkerboard),
        "value_noise" => Ok(TexturePattern::ValueNoise),
        "wood" => Ok(TexturePattern::Wood),
        "brick" => Ok(TexturePattern::Brick),
        "gradient" => Ok(TexturePattern::Gradient),
        "scratches" => Ok(TexturePattern::Scratches),
        other => Err(format!(
            "Unknown texture pattern \"{other}\". Use checkerboard, value_noise, wood, brick, gradient or scratches."
        )),
    }
}

fn material_generate_texture(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
    texture_limit: u32,
) -> Result<Value, String> {
    let id = resolve_node(scene, params)?;
    ensure_mesh(scene, id)?;
    let pattern_name = params
        .get("pattern")
        .and_then(Value::as_str)
        .ok_or_else(|| "material_generate_texture needs \"pattern\".".to_string())?;
    let pattern = pattern_from_name(pattern_name)?;
    let size = integer(params, "size", 256).clamp(2, texture_limit as u64) as u32;
    let mut options = TextureOptions::default();
    if let Some(color) = params.get("color_a").and_then(Value::as_array) {
        if color.len() == 4 {
            options.color_a = [
                color[0].as_u64().unwrap_or(0) as u8,
                color[1].as_u64().unwrap_or(0) as u8,
                color[2].as_u64().unwrap_or(0) as u8,
                color[3].as_u64().unwrap_or(255) as u8,
            ];
        }
    }
    if let Some(color) = params.get("color_b").and_then(Value::as_array) {
        if color.len() == 4 {
            options.color_b = [
                color[0].as_u64().unwrap_or(0) as u8,
                color[1].as_u64().unwrap_or(0) as u8,
                color[2].as_u64().unwrap_or(0) as u8,
                color[3].as_u64().unwrap_or(255) as u8,
            ];
        }
    }
    if let Some(scale) = number_opt(params, "scale") {
        options.scale = scale;
    }
    if let Some(seed) = params.get("seed").and_then(Value::as_u64) {
        options.seed = seed as u32;
    }
    let texture = texture::generate(pattern, size, &options);
    let slot = params.get("slot").and_then(Value::as_str).unwrap_or("albedo");
    mutate(scene, history, record, |scene| {
        let material = scene
            .material_mut(id)
            .ok_or_else(|| "Object is not a mesh.".to_string())?;
        match slot {
            "albedo" | "base_color" => material.albedo = Some(texture.clone()),
            "roughness" => material.roughness_map = Some(texture.clone()),
            "normal" => material.normal_map = Some(texture.clone()),
            other => {
                return Err(format!(
                    "Unknown texture slot \"{other}\"; use albedo, roughness or normal."
                ))
            }
        }
        scene.revision += 1;
        Ok(json!({
            "ok": true,
            "summary": format!("Generated {pattern_name} texture into {slot}"),
            "texture": texture.summary_json(),
            "mesh": mesh_info_json(scene, id),
            "selection": scene.mesh_entry(id).map(|entry| selection_json(&entry.bmesh)),
            "warnings": [],
            "next_steps": ["material_set", "view_screenshot"],
        }))
    })
}

// ---------------------------------------------------------------------------
// Rigging
// ---------------------------------------------------------------------------

fn rig_info(scene: &Scene, id: NodeId) -> Value {
    match scene.node(id).map(|n| &n.kind) {
        Some(NodeKind::Armature { armature, pose }) => json!({
            "id": id,
            "name": scene.node(id).map(|n| n.name.clone()),
            "bones": armature.bones.iter().enumerate().map(|(index, bone)| {
                let (head, tail) = armature.bone_head_tail(index, pose);
                json!({
                    "index": index,
                    "name": bone.name,
                    "parent": bone.parent,
                    "head": render_to_bpy(head.to_array()),
                    "tail": render_to_bpy(tail.to_array()),
                    "length": bone.length,
                    "pose_euler": pose.get(index).map(|t| render_euler_to_bpy(t.euler())),
                })
            }).collect::<Vec<_>>(),
        }),
        _ => Value::Null,
    }
}

fn rig_create(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    mutate(scene, history, record, |scene| {
        let name = unique_name(
            scene,
            params.get("name").and_then(Value::as_str).unwrap_or("Armature"),
        );
        let id = scene.create_armature(Some(name.clone()));
        if let Some(location) = array3(params, "location") {
            if let Some(node) = scene.node_mut(id) {
                node.transform.position = bpy_to_render(location);
            }
        }
        Ok(json!({
            "ok": true,
            "summary": format!("Created armature \"{name}\""),
            "armature": rig_info(scene, id),
            "mesh": Value::Null,
            "selection": Value::Null,
            "warnings": [],
            "next_steps": ["rig_add_bone", "rig_bind", "rig_pose"],
        }))
    })
}

fn rig_add_bone(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let armature_id = if params.get("armature_id").is_some()
        || params.get("armature").is_some()
        || params.get("id").is_some()
    {
        resolve_node(scene, params)?
    } else {
        scene
            .selected
            .ok_or_else(|| "Select an armature or pass armature_id.".to_string())?
    };
    let name = params
        .get("bone")
        .or_else(|| params.get("bone_name"))
        .and_then(Value::as_str)
        .unwrap_or("Bone")
        .to_string();
    let parent = if let Some(parent_name) = params.get("parent").and_then(Value::as_str) {
        let node = scene
            .node(armature_id)
            .ok_or_else(|| "Armature not found.".to_string())?;
        match &node.kind {
            NodeKind::Armature { armature, .. } => armature
                .bones
                .iter()
                .position(|bone| bone.name.eq_ignore_ascii_case(parent_name)),
            _ => return Err("Object is not an armature.".into()),
        }
    } else {
        params.get("parent_index").and_then(Value::as_u64).map(|v| v as usize)
    };
    let head = bpy_to_render(array3(params, "head").unwrap_or([0.0, 0.0, 0.0]));
    let tail = bpy_to_render(array3(params, "tail").unwrap_or([0.0, 0.0, 1.0]));
    mutate(scene, history, record, |scene| {
        let index = scene.add_bone(armature_id, name.clone(), parent, head, tail)?;
        Ok(json!({
            "ok": true,
            "summary": format!("Added bone \"{name}\" at index {index}"),
            "bone_index": index,
            "armature": rig_info(scene, armature_id),
            "mesh": Value::Null,
            "selection": Value::Null,
            "warnings": [],
            "next_steps": ["rig_add_bone", "rig_bind", "rig_pose"],
        }))
    })
}

fn rig_bind(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let mesh_id = if params.get("mesh_id").is_some() || params.get("mesh").is_some() {
        resolve_node(scene, params)?
    } else {
        scene
            .selected
            .ok_or_else(|| "Select a mesh or pass mesh_id.".to_string())?
    };
    ensure_mesh(scene, mesh_id)?;
    let armature_id = if params.get("armature_id").is_some() || params.get("armature").is_some() {
        if let Some(id) = params.get("armature_id").and_then(Value::as_u64) {
            id as NodeId
        } else if let Some(name) = params.get("armature").and_then(Value::as_str) {
            scene
                .node_by_name(name)
                .map(|n| n.id)
                .ok_or_else(|| format!("Armature \"{name}\" not found."))?
        } else {
            return Err("Pass armature_id or armature.".into());
        }
    } else {
        return Err("Pass armature_id or armature to bind to.".into());
    };
    let weights = integer(params, "max_weights", 4).clamp(1, 4) as usize;
    let scene_name = scene_name_of(params).map(str::to_string);
    mutate(scene, history, record, |scene| {
        let count = scene.bind_skin(mesh_id, armature_id, weights)?;
        let _ = scene_name;
        Ok(json!({
            "ok": true,
            "summary": format!("Bound {count} vertices to armature {armature_id}"),
            "mesh": mesh_info_json(scene, mesh_id),
            "selection": scene.mesh_entry(mesh_id).map(|entry| selection_json(&entry.bmesh)),
            "armature": rig_info(scene, armature_id),
            "warnings": [],
            "next_steps": ["rig_pose", "view_screenshot"],
        }))
    })
}

fn rig_pose(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    let armature_id = resolve_node(scene, params)?;
    mutate(scene, history, record, |scene| {
        if boolean(params, "reset", false) {
            let count = scene.reset_pose(armature_id)?;
            return Ok(json!({
                "ok": true,
                "summary": format!("Reset {count} bones"),
                "armature": rig_info(scene, armature_id),
                "mesh": Value::Null,
                "selection": Value::Null,
                "warnings": [],
                "next_steps": ["rig_pose", "view_screenshot"],
            }));
        }
        let bone = if let Some(index) = params.get("bone_index").and_then(Value::as_u64) {
            index as usize
        } else if let Some(name) = params.get("bone").and_then(Value::as_str) {
            let node = scene
                .node(armature_id)
                .ok_or_else(|| "Armature not found.".to_string())?;
            match &node.kind {
                NodeKind::Armature { armature, .. } => armature
                    .bones
                    .iter()
                    .position(|b| b.name.eq_ignore_ascii_case(name))
                    .ok_or_else(|| format!("Bone \"{name}\" not found."))?,
                _ => return Err("Object is not an armature.".into()),
            }
        } else {
            return Err("rig_pose needs \"bone\" or \"bone_index\".".into());
        };
        let mut transform = Transform::default();
        if let Some(euler) = array3(params, "rotation_euler") {
            let rendered = bpy_euler_to_render(euler);
            transform.set_euler(rendered[0], rendered[1], rendered[2]);
        } else if let Some(quaternion) = array4(params, "rotation_quaternion") {
            transform.rotation = bpy_quat_to_render(quaternion);
        }
        if let Some(location) = array3(params, "location") {
            transform.position = bpy_to_render(location);
        }
        scene.set_bone_pose(armature_id, bone, transform)?;
        Ok(json!({
            "ok": true,
            "summary": format!("Posed bone {bone}"),
            "armature": rig_info(scene, armature_id),
            "mesh": Value::Null,
            "selection": Value::Null,
            "warnings": [],
            "next_steps": ["rig_pose", "view_screenshot"],
        }))
    })
}

// ---------------------------------------------------------------------------
// Batch
// ---------------------------------------------------------------------------

fn run_operations(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
    texture_limit: u32,
) -> Result<Value, String> {
    let operations = params
        .get("operations")
        .and_then(Value::as_array)
        .ok_or_else(|| "run_operations needs \"operations\": an array of {tool, arguments} objects.".to_string())?;
    if operations.is_empty() {
        return Err("run_operations received an empty operation list.".into());
    }
    let snapshot = scene.clone();
    let mut results = Vec::with_capacity(operations.len());
    for (index, operation) in operations.iter().enumerate() {
        let tool = operation
            .get("tool")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Operation {index} is missing \"tool\"."))?;
        if tool == "run_operations" {
            *scene = snapshot;
            return Err("run_operations cannot be nested.".into());
        }
        let arguments = operation
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        match dispatch_inner(scene, history, texture_limit, tool, &arguments, false) {
            Ok(value) => results.push(json!({
                "tool": tool,
                "ok": value.get("ok").and_then(Value::as_bool).unwrap_or(true),
                "summary": value.get("summary").cloned().unwrap_or(Value::Null),
            })),
            Err(error) => {
                *scene = snapshot;
                return Err(format!(
                    "Operation {index} ({tool}) failed and the batch was rolled back: {error}"
                ));
            }
        }
    }
    if record {
        history.push(&snapshot);
    }
    let selected = scene.selected;
    Ok(json!({
        "ok": true,
        "summary": format!("Ran {} operations atomically", results.len()),
        "operations": results,
        "mesh": selected.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
        "selection": selected
            .and_then(|id| scene.mesh_entry(id))
            .map(|entry| selection_json(&entry.bmesh))
            .unwrap_or(Value::Null),
        "warnings": [],
        "next_steps": ["view_screenshot", "mesh_get_topology"],
    }))
}

// ---------------------------------------------------------------------------
// Compatibility with Blender MCP helpers and export
// ---------------------------------------------------------------------------

fn scene_polycount(scene: &Scene) -> Result<Value, String> {
    let mut objects = Vec::new();
    let mut totals = json!({"objects": 0, "vertices": 0, "edges": 0, "faces": 0, "triangles": 0});
    for node in &scene.nodes {
        let Some(entry) = scene.mesh_entry(node.id) else { continue };
        let stats = entry.bmesh.stats();
        totals["objects"] = json!(totals["objects"].as_u64().unwrap_or(0) + 1);
        for (key, value) in [
            ("vertices", stats.verts),
            ("edges", stats.edges),
            ("faces", stats.faces),
            ("triangles", stats.tris),
        ] {
            totals[key] = json!(totals[key].as_u64().unwrap_or(0) + value as u64);
        }
        objects.push(json!({
            "id": node.id,
            "name": node.name,
            "vertices": stats.verts,
            "edges": stats.edges,
            "faces": stats.faces,
            "triangles": stats.tris,
            "modifiers": entry.modifiers.len(),
        }));
    }
    Ok(json!({
        "ok": true,
        "summary": format!(
            "{} mesh object(s), {} vertices, {} edges, {} faces, {} triangles",
            totals["objects"], totals["vertices"], totals["edges"], totals["faces"], totals["triangles"]
        ),
        "totals": totals,
        "objects": objects,
        "mesh": scene.selected.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
        "selection": scene.selected
            .and_then(|id| scene.mesh_entry(id))
            .map(|entry| selection_json(&entry.bmesh))
            .unwrap_or(Value::Null),
        "warnings": [],
        "next_steps": ["mesh_get_topology", "scene_export"],
    }))
}

fn scene_materials(scene: &Scene) -> Result<Value, String> {
    let materials: Vec<Value> = scene
        .nodes
        .iter()
        .filter_map(|node| match &node.kind {
            NodeKind::Mesh { material, .. } => Some(json!({
                "object_id": node.id,
                "object": node.name,
                "material": material.summary_json(),
            })),
            _ => None,
        })
        .collect();
    Ok(json!({
        "ok": true,
        "summary": format!("{} material slot(s) across {} mesh object(s)", materials.len(), materials.len()),
        "materials": materials,
        "mesh": scene.selected.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
        "selection": scene.selected
            .and_then(|id| scene.mesh_entry(id))
            .map(|entry| selection_json(&entry.bmesh))
            .unwrap_or(Value::Null),
        "warnings": [],
        "next_steps": ["material_set", "material_generate_texture", "scene_export"],
    }))
}

fn scene_export_tool(scene: &Scene, params: &Value) -> Result<Value, String> {
    let path = params
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| "scene_export needs a \"path\", for example \"C:/models/forge_scene.glb\".".to_string())?;
    let format = params.get("format").and_then(Value::as_str).unwrap_or("");
    let report = crate::exporter::export(scene, path, format)?;
    Ok(json!({
        "ok": true,
        "summary": format!(
            "Exported {} object(s) / {} triangle(s) to {} ({}, {} bytes)",
            report.objects, report.triangles, report.path, report.format.as_str(), report.bytes
        ),
        "export": report.summary_json(),
        "mesh": scene.selected.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
        "selection": scene.selected
            .and_then(|id| scene.mesh_entry(id))
            .map(|entry| selection_json(&entry.bmesh))
            .unwrap_or(Value::Null),
        "warnings": report.warnings,
        "next_steps": ["scene_get_polycount", "view_screenshot"],
    }))
}

// ---------------------------------------------------------------------------
// Assets and Forge code
// ---------------------------------------------------------------------------

fn asset_search_tool(_scene: &Scene, params: &Value) -> Result<Value, String> {
    crate::assets::search(params)
}

fn asset_import_tool(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    params: &Value,
) -> Result<Value, String> {
    mutate(scene, history, record, |scene| {
        let report = crate::assets::import(scene, params)?;
        let warnings: Vec<String> = report["warnings"]
            .as_array()
            .map(|items| items.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default();
        let id = scene.selected;
        Ok(json!({
            "ok": true,
            "summary": report["summary"].clone(),
            "import": report,
            "mesh": id.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
            "selection": id
                .and_then(|id| scene.mesh_entry(id))
                .map(|entry| selection_json(&entry.bmesh))
                .unwrap_or(Value::Null),
            "warnings": warnings,
            "next_steps": ["scene_get_polycount", "view_screenshot", "scene_export"],
        }))
    })
}

fn execute_forge_code_tool(
    scene: &mut Scene,
    history: &mut History,
    record: bool,
    texture_limit: u32,
    params: &Value,
) -> Result<Value, String> {
    let code = params
        .get("code")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            "execute_forge_code needs \"code\": one Forge tool call per line, for example `object_create({\"primitive\":\"cube\"})`.".to_string()
        })?;
    let steps = crate::script::parse(code)?;
    let snapshot = scene.clone();
    let mut variables: HashMap<String, Value> = HashMap::new();
    let mut results = Vec::with_capacity(steps.len());
    for (index, step) in steps.iter().enumerate() {
        if [
            "run_operations",
            "execute_forge_code",
            "scene_undo",
            "undo",
            "redo",
        ]
        .contains(&step.tool.as_str())
        {
            *scene = snapshot;
            return Err(format!(
                "Script step {} (\"{}\") changes history and cannot run inside execute_forge_code.",
                index + 1,
                step.tool
            ));
        }
        let arguments = match crate::script::resolve(&step.arguments, &variables) {
            Ok(arguments) => arguments,
            Err(error) => {
                *scene = snapshot;
                return Err(format!("Script step {} failed: {error}", index + 1));
            }
        };
        let value = match dispatch_inner(scene, history, texture_limit, &step.tool, &arguments, false) {
            Ok(value) => value,
            Err(error) => {
                *scene = snapshot;
                return Err(format!("Script step {} ({}) failed: {error}", index + 1, step.tool));
            }
        };
        if let Some(name) = &step.variable {
            variables.insert(name.clone(), value.clone());
        }
        results.push(json!({
            "step": index + 1,
            "tool": step.tool,
            "summary": value.get("summary").cloned().unwrap_or(Value::Null),
        }));
    }
    if record {
        history.push(&snapshot);
    }
    let id = scene.selected;
    Ok(json!({
        "ok": true,
        "summary": format!("Executed {} Forge tool call(s)", results.len()),
        "results": results,
        "variables": Value::Object(variables.into_iter().collect()),
        "mesh": id.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
        "selection": id
            .and_then(|id| scene.mesh_entry(id))
            .map(|entry| selection_json(&entry.bmesh))
            .unwrap_or(Value::Null),
        "warnings": [],
        "next_steps": ["scene_get_info", "mesh_get_topology", "view_screenshot"],
    }))
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

pub fn dispatch(
    scene: &mut Scene,
    history: &mut History,
    texture_limit: u32,
    tool: &str,
    params: &Value,
) -> Result<Value, String> {
    dispatch_inner(scene, history, texture_limit, tool, params, true)
}

fn dispatch_inner(
    scene: &mut Scene,
    history: &mut History,
    texture_limit: u32,
    tool: &str,
    params: &Value,
    record: bool,
) -> Result<Value, String> {
    match tool {
        "scene_get_info" => scene_get_info(scene),
        "scene_undo" => {
            if history.undo(scene) {
                Ok(json!({
                    "ok": true,
                    "summary": "Undid the last operation",
                    "mesh": scene.selected.map(|id| mesh_info_json(scene, id)).unwrap_or(Value::Null),
                    "selection": scene.selected
                        .and_then(|id| scene.mesh_entry(id))
                        .map(|entry| selection_json(&entry.bmesh))
                        .unwrap_or(Value::Null),
                    "warnings": [],
                    "next_steps": ["scene_get_info"],
                }))
            } else {
                Err("Nothing to undo.".into())
            }
        }
        "scene_clear" => scene_clear(scene, history, record),
        "object_get_info" => object_get_info(scene, params),
        "object_create" => object_create(scene, history, record, params),
        "object_modify" => object_modify(scene, history, record, params),
        "object_delete" => object_delete(scene, history, record, params),
        "object_select" => object_select(scene, history, record, params),
        "mesh_create_from_faces" => mesh_create_from_faces(scene, history, record, params),
        "mesh_get_topology" => mesh_get_topology(scene, params),
        "mesh_select" => mesh_select(scene, history, record, params),
        "mesh_extrude_region" => mesh_extrude_region(scene, history, record, params),
        "mesh_inset" => mesh_inset(scene, history, record, params),
        "mesh_bevel" => mesh_bevel(scene, history, record, params),
        "mesh_loopcut" => mesh_loopcut(scene, history, record, params),
        "mesh_subdivide" => mesh_subdivide(scene, history, record, params),
        "mesh_remove_doubles" => mesh_remove_doubles(scene, history, record, params),
        "mesh_dissolve" => mesh_dissolve(scene, history, record, params),
        "mesh_delete" => mesh_delete(scene, history, record, params),
        "mesh_bridge_edge_loops" => mesh_bridge(scene, history, record, params),
        "mesh_fill" => mesh_fill(scene, history, record, params),
        "mesh_normals" => mesh_normals(scene, history, record, params),
        "mesh_shade" => mesh_shade(scene, history, record, params),
        "mesh_get_modeling_guide" => mesh_guide(scene, params),
        "modifier_add" => modifier_add(scene, history, record, params),
        "modifier_remove" => modifier_remove(scene, history, record, params),
        "modifier_apply" => modifier_apply(scene, history, record, params),
        "material_set" => material_set(scene, history, record, params),
        "material_generate_texture" => {
            material_generate_texture(scene, history, record, params, texture_limit)
        }
        "rig_create" => rig_create(scene, history, record, params),
        "rig_add_bone" => rig_add_bone(scene, history, record, params),
        "rig_bind" => rig_bind(scene, history, record, params),
        "rig_pose" => rig_pose(scene, history, record, params),
        "run_operations" => run_operations(scene, history, record, params, texture_limit),
        "scene_get_polycount" | "get_polycount" => scene_polycount(scene),
        "scene_get_materials" | "get_materials" => scene_materials(scene),
        "scene_export" => scene_export_tool(scene, params),
        "asset_search" => asset_search_tool(scene, params),
        "asset_import" => asset_import_tool(scene, history, record, params),
        "execute_forge_code" => {
            execute_forge_code_tool(scene, history, record, texture_limit, params)
        }
        // Blender MCP compatibility aliases. They are accepted over tools/call
        // but not advertised; tools/list shows only canonical names.
        "get_scene_info" => scene_get_info(scene),
        "get_object_info" => object_get_info(scene, &translated_params(params)),
        "create_object" => object_create(scene, history, record, &translated_params(params)),
        "modify_object" | "transform_object" => {
            object_modify(scene, history, record, &translated_params(params))
        }
        "delete_object" => object_delete(scene, history, record, &translated_params(params)),
        "select_object" => object_select(scene, history, record, &translated_params(params)),
        "set_material" | "apply_material" => {
            material_set(scene, history, record, &translated_params(params))
        }
        "generate_procedural_texture" => {
            material_generate_texture(scene, history, record, &translated_params(params), texture_limit)
        }
        "get_modeling_guide" => mesh_guide(scene, params),
        "get_mesh_topology" => mesh_get_topology(scene, &translated_params(params)),
        "set_dimensions" => object_modify(scene, history, record, &translated_params(params)),
        "undo" => dispatch_inner(scene, history, texture_limit, "scene_undo", &json!({}), record),
        "redo" => Err(
            "Forge undo is one-directional and has no redo. Rebuild the edit with run_operations, or call scene_get_info to inspect the current state.".into(),
        ),
        "save_blend_file" => Err(
            "Forge cannot write .blend files. Call scene_export with format=\"glb\" (or \"gltf\", \"obj\", \"fbx\") to write an interchange file.".into(),
        ),
        other => Err(format!(
            "Unknown tool \"{other}\". Call tools/list for the advertised tools, or check docs/DEVIATIONS.md for Blender MCP compatibility aliases."
        )),
    }
}
