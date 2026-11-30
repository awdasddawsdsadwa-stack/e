//! Scene export: glTF 2.0 (.gltf/.glb), OBJ+MTL and ASCII FBX.
//!
//! Exports the **evaluated** mesh (modifier stack applied), converted to the
//! triangle render cache. glTF and OBJ use the renderer's Y-up frame, which is
//! also the glTF/Blender-OBJ default. FBX is written in Blender's Z-up frame.

use crate::convention::render_to_bpy;
use crate::operators::evaluate_modifiers;
use crate::scene::{MeshData, NodeKind, Scene};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Gltf,
    Glb,
    Obj,
    Fbx,
}

impl Format {
    pub fn as_str(self) -> &'static str {
        match self {
            Format::Gltf => "gltf",
            Format::Glb => "glb",
            Format::Obj => "obj",
            Format::Fbx => "fbx",
        }
    }

    pub fn extension(self) -> &'static str {
        self.as_str()
    }
}

pub fn parse_format(value: &str, path: &str) -> Result<Format, String> {
    let name = if value.is_empty() {
        Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
    } else {
        value
    };
    match name.trim().trim_start_matches('.').to_ascii_lowercase().as_str() {
        "gltf" => Ok(Format::Gltf),
        "glb" => Ok(Format::Glb),
        "obj" => Ok(Format::Obj),
        "fbx" => Ok(Format::Fbx),
        other => Err(format!(
            "Unsupported export format \"{other}\". Use gltf, glb, obj or fbx."
        )),
    }
}

#[derive(Clone, Debug)]
pub struct ExportObject {
    pub name: String,
    pub mesh: MeshData,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub transform: crate::scene::Transform,
}

fn evaluated_objects(scene: &Scene) -> Result<Vec<ExportObject>, String> {
    let mut objects = Vec::new();
    for node in &scene.nodes {
        let (source, material) = match &node.kind {
            NodeKind::Mesh { material, .. } => (material, material),
            _ => continue,
        };
        let Some(entry) = scene.mesh_entry(node.id) else { continue };
        let mesh = evaluate_modifiers(&entry.bmesh, &entry.modifiers)?;
        objects.push(ExportObject {
            name: node.name.clone(),
            mesh: mesh.to_render_mesh(),
            base_color: source.base_color,
            roughness: material.roughness,
            metallic: material.metallic,
            transform: node.transform,
        });
    }
    Ok(objects)
}

#[derive(Clone, Debug)]
pub struct ExportReport {
    pub path: String,
    pub format: Format,
    pub bytes: u64,
    pub objects: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub warnings: Vec<String>,
}

impl ExportReport {
    pub fn summary_json(&self) -> Value {
        json!({
            "path": self.path,
            "format": self.format.as_str(),
            "bytes": self.bytes,
            "objects": self.objects,
            "vertices": self.vertices,
            "triangles": self.triangles,
            "warnings": self.warnings,
        })
    }
}

pub fn export(scene: &Scene, path: &str, format: &str) -> Result<ExportReport, String> {
    let format = parse_format(format, path)?;
    if path.trim().is_empty() {
        return Err("Export needs a non-empty \"path\". Example: \"C:/models/forge_scene.glb\".".into());
    }
    let objects = evaluated_objects(scene)?;
    if objects.is_empty() {
        return Err("There are no mesh objects to export. Call object_create first.".into());
    }
    let vertices = objects.iter().map(|o| o.mesh.positions.len()).sum();
    let triangles = objects.iter().map(|o| o.mesh.indices.len() / 3).sum();
    let mut warnings = Vec::new();
    let bytes = match format {
        Format::Gltf => {
            // Keep .gltf self-contained with a base64 buffer so a single file
            // is enough for agents and external viewers.
            let (json_text, _) = gltf_json(&objects, true);
            write_file(path, json_text.as_bytes())?
        }
        Format::Glb => {
            let (json_text, binary) = gltf_json(&objects, true);
            let data = glb_container(json_text.as_bytes(), &binary);
            write_file(path, &data)?
        }
        Format::Obj => {
            let (obj, mtl) = obj_text(&objects);
            if let Some(mtl_path) = obj_mtl_path(path) {
                let _ = write_file(&mtl_path, mtl.as_bytes())?;
            } else {
                warnings.push("Material .mtl file was not written; write the .obj to a path with a filename.".into());
            }
            write_file(path, obj.as_bytes())?
        }
        Format::Fbx => {
            warnings.push("ASCII FBX was written; Blender import has not been verified in this build. glTF/GLB is the recommended interchange format.".into());
            write_file(path, fbx_ascii(&objects).as_bytes())?
        }
    };
    Ok(ExportReport {
        path: path.to_string(),
        format,
        bytes,
        objects: objects.len(),
        vertices,
        triangles,
        warnings,
    })
}

fn write_file(path: &str, data: &[u8]) -> Result<u64, String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("Could not create export directory \"{}\": {e}", parent.display())
            })?;
        }
    }
    fs::write(path, data)
        .map_err(|e| format!("Could not write export file \"{path}\": {e}"))?;
    Ok(data.len() as u64)
}

fn obj_mtl_path(path: &str) -> Option<String> {
    let path = Path::new(path);
    let stem = path.file_stem()?.to_str()?;
    let mut mtl = path.to_path_buf();
    mtl.set_file_name(format!("{stem}.mtl"));
    Some(mtl.to_string_lossy().into_owned())
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Build glTF JSON plus its binary buffer. With `embed`, the buffer becomes a
/// base64 data URI so a `.gltf` is self-contained; GLB uses a real BIN chunk.
fn gltf_json(objects: &[ExportObject], embed: bool) -> (String, Vec<u8>) {
    let mut binary = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();
    let mut materials = Vec::new();

    for (object_index, object) in objects.iter().enumerate() {
        let positions = &object.mesh.positions;
        let normals = &object.mesh.normals;
        let uvs = &object.mesh.uvs;
        let indices = &object.mesh.indices;

        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in positions {
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
        }
        if positions.is_empty() {
            min = [0.0; 3];
            max = [0.0; 3];
        }

        let mut add_view = |data: &[u8]| -> usize {
            let index = buffer_views.len();
            buffer_views.push(json!({"buffer": 0, "byteOffset": binary.len(), "byteLength": data.len()}));
            binary.extend_from_slice(data);
            index
        };
        let mut position_bytes = Vec::new();
        for p in positions {
            for value in p {
                push_f32(&mut position_bytes, *value);
            }
        }
        let mut normal_bytes = Vec::new();
        for n in normals {
            for value in n {
                push_f32(&mut normal_bytes, *value);
            }
        }
        let mut uv_bytes = Vec::new();
        for uv in uvs {
            push_f32(&mut uv_bytes, uv[0]);
            push_f32(&mut uv_bytes, uv[1]);
        }
        let mut index_bytes = Vec::new();
        for index in indices {
            push_u32(&mut index_bytes, *index);
        }

        let pos_view = add_view(&position_bytes);
        let norm_view = add_view(&normal_bytes);
        let uv_view = add_view(&uv_bytes);
        let index_view = add_view(&index_bytes);

        let pos_accessor = accessors.len();
        accessors.push(json!({
            "bufferView": pos_view, "componentType": 5126, "count": positions.len(),
            "type": "VEC3", "min": min, "max": max,
        }));
        let norm_accessor = accessors.len();
        accessors.push(json!({
            "bufferView": norm_view, "componentType": 5126, "count": normals.len(), "type": "VEC3",
        }));
        let uv_accessor = accessors.len();
        accessors.push(json!({
            "bufferView": uv_view, "componentType": 5126, "count": uvs.len(), "type": "VEC2",
        }));
        let index_accessor = accessors.len();
        accessors.push(json!({
            "bufferView": index_view, "componentType": 5125, "count": indices.len(), "type": "SCALAR",
        }));

        materials.push(json!({
            "name": format!("{}_material", object.name),
            "pbrMetallicRoughness": {
                "baseColorFactor": object.base_color,
                "metallicFactor": object.metallic,
                "roughnessFactor": object.roughness,
            },
            "doubleSided": true,
        }));
        meshes.push(json!({
            "name": object.name,
            "primitives": [{
                "attributes": {
                    "POSITION": pos_accessor,
                    "NORMAL": norm_accessor,
                    "TEXCOORD_0": uv_accessor,
                },
                "indices": index_accessor,
                "material": object_index,
                "mode": 4,
            }],
        }));
        nodes.push(json!({
            "name": object.name,
            "mesh": object_index,
            "translation": object.transform.position,
            "rotation": object.transform.rotation,
            "scale": object.transform.scale,
        }));
    }

    let buffer = if embed {
        json!({"byteLength": binary.len(), "uri": format!("data:application/octet-stream;base64,{}", STANDARD.encode(&binary))})
    } else {
        json!({"byteLength": binary.len()})
    };
    let root = json!({
        "asset": {"version": "2.0", "generator": "Forge"},
        "scene": 0,
        "scenes": [{"nodes": (0..nodes.len()).collect::<Vec<_>>()}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [buffer],
    });
    (serde_json::to_string_pretty(&root).unwrap_or_else(|_| root.to_string()), binary)
}

fn glb_container(json_text: &[u8], binary: &[u8]) -> Vec<u8> {
    let json_padded = (json_text.len() + 3) & !3;
    let bin_padded = (binary.len() + 3) & !3;
    let total = 12 + 8 + json_padded + 8 + bin_padded;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // 'glTF'
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_padded as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // 'JSON'
    out.extend_from_slice(json_text);
    out.resize(20 + json_padded, b' ');
    out.extend_from_slice(&(bin_padded as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // 'BIN\0'
    out.extend_from_slice(binary);
    out.resize(total, 0);
    out
}

fn obj_text(objects: &[ExportObject]) -> (String, String) {
    let mut obj = String::from("# Exported by Forge\n");
    let mut mtl = String::from("# Exported by Forge\n");
    for object in objects {
        obj.push_str(&format!("o {}\n", object.name));
        for p in &object.mesh.positions {
            obj.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
        }
        for uv in &object.mesh.uvs {
            obj.push_str(&format!("vt {} {}\n", uv[0], uv[1]));
        }
        for n in &object.mesh.normals {
            obj.push_str(&format!("vn {} {} {}\n", n[0], n[1], n[2]));
        }
        mtl.push_str(&format!("newmtl {}_material\n", object.name));
        mtl.push_str(&format!(
            "Kd {} {} {}\nKs {} {} {}\nNs {}\n",
            object.base_color[0],
            object.base_color[1],
            object.base_color[2],
            object.metallic,
            object.metallic,
            object.metallic,
            (1.0 - object.roughness) * 1000.0,
        ));
        obj.push_str(&format!("usemtl {}_material\n", object.name));
        for tri in object.mesh.indices.chunks_exact(3) {
            let face = tri
                .iter()
                .map(|index| format!("{}/{}/{}", index + 1, index + 1, index + 1))
                .collect::<Vec<_>>()
                .join(" ");
            obj.push_str(&format!("f {face}\n"));
        }
    }
    (obj, mtl)
}

fn fbx_ascii(objects: &[ExportObject]) -> String {
    let mut out = String::from("; FBX 7.4.0 project file\nFBXHeaderExtension:  {\n\tFBXHeaderVersion: 1003\n\tFBXVersion: 7400\n}\nObjects:  {\n");
    let mut model_id = 1;
    for object in objects {
        let geometry_id = model_id;
        let node_id = model_id + 1;
        model_id += 2;
        let vertices: Vec<String> = object
            .mesh
            .positions
            .iter()
            .map(|p| {
                let bpy = render_to_bpy(*p);
                format!("{},{},{}", bpy[0], bpy[1], bpy[2])
            })
            .collect();
        let mut polygon = Vec::new();
        for tri in object.mesh.indices.chunks_exact(3) {
            for (i, index) in tri.iter().enumerate() {
                if i == 2 {
                    polygon.push(format!("-{}", index + 1));
                } else {
                    polygon.push((*index).to_string());
                }
            }
        }
        let normals: Vec<String> = object
            .mesh
            .normals
            .iter()
            .map(|n| {
                let bpy = render_to_bpy(*n);
                format!("{},{},{}", bpy[0], bpy[1], bpy[2])
            })
            .collect();
        let uvs: Vec<String> = object
            .mesh
            .uvs
            .iter()
            .map(|uv| format!("{},{}", uv[0], uv[1]))
            .collect();
        let translation = render_to_bpy(object.transform.position);
        out.push_str(&format!(
            "\tGeometry: {geometry_id}, \"Geometry::{name}\", \"Mesh\" {{\n\
             \t\tVertices: *{vertex_count} {{\n\t\t\ta: {vertices}\n\t\t}}\n\
             \t\tPolygonVertexIndex: *{polygon_count} {{\n\t\t\ta: {polygon}\n\t\t}}\n\
             \t\tLayerElementNormal: 0 {{\n\t\t\tVersion: 101\n\t\t\tName: \"\"\n\
             \t\t\tMappingInformationType: \"ByPolygonVertex\"\n\
             \t\t\tReferenceInformationType: \"Direct\"\n\
             \t\t\tNormals: *{normal_count} {{\n\t\t\t\ta: {normals}\n\t\t\t}}\n\t\t}}\n\
             \t\tLayerElementUV: 0 {{\n\t\t\tVersion: 101\n\t\t\tName: \"UVMap\"\n\
             \t\t\tMappingInformationType: \"ByPolygonVertex\"\n\
             \t\t\tReferenceInformationType: \"Direct\"\n\
             \t\t\tUV: *{uv_count} {{\n\t\t\t\ta: {uvs}\n\t\t\t}}\n\t\t}}\n\t}}\n",
            name = object.name,
            vertex_count = vertices.len(),
            polygon_count = polygon.len(),
            normal_count = normals.len(),
            uv_count = uvs.len(),
            vertices = vertices.join(","),
            polygon = polygon.join(","),
            normals = normals.join(","),
            uvs = uvs.join(","),
        ));
        out.push_str(&format!(
            "\tModel: {node_id}, \"Model::{name}\", \"Mesh\" {{\n\t\tVersion: 232\n\
             \t\tProperties70:  {{\n\
             \t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",{tx},{ty},{tz}\n\
             \t\t}}\n\t}}\n",
            name = object.name,
            tx = translation[0],
            ty = translation[1],
            tz = translation[2],
        ));
    }
    out.push_str("}\nConnections:  {\n");
    let mut model_id = 1;
    for _ in objects {
        out.push_str(&format!("\tC: \"OO\",{},{}\n", model_id, model_id + 1));
        model_id += 2;
    }
    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api;
    use crate::scene::History;
    use serde_json::json;

    fn scene_with_cube() -> Scene {
        let mut scene = Scene::new();
        let mut history = History::default();
        api::dispatch(&mut scene, &mut history, 4096, "object_create", &json!({"primitive": "cube", "name": "Cube"})).unwrap();
        scene
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("forge_export_test_{}_{}", std::process::id(), name));
        path
    }

    #[test]
    fn format_is_inferred_from_extension() {
        assert_eq!(parse_format("", "/tmp/a.glb").unwrap(), Format::Glb);
        assert_eq!(parse_format("OBJ", "/tmp/a").unwrap(), Format::Obj);
        assert!(parse_format("stl", "/tmp/a.stl").is_err());
    }

    #[test]
    fn gltf_and_glb_are_structurally_valid() {
        let scene = scene_with_cube();
        for name in ["a.gltf", "a.glb"] {
            let path = temp_path(name);
            let path = path.to_string_lossy().into_owned();
            let report = export(&scene, &path, "").unwrap();
            assert_eq!(report.objects, 1);
            assert_eq!(report.triangles, 12);
            let bytes = fs::read(&path).unwrap();
            if name.ends_with("gltf") {
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["asset"]["version"], "2.0");
                assert_eq!(value["meshes"].as_array().unwrap().len(), 1);
                assert!(value["buffers"][0]["uri"].as_str().unwrap().contains("base64,"));
            } else {
                assert_eq!(&bytes[0..4], b"glTF");
                let length = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
                assert_eq!(length, bytes.len());
                assert_eq!(&bytes[16..20], b"JSON");
            }
            fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn obj_and_fbx_write_geometry() {
        let scene = scene_with_cube();
        let obj_path = temp_path("a.obj");
        let report = export(&scene, &obj_path.to_string_lossy(), "obj").unwrap();
        let text = fs::read_to_string(&obj_path).unwrap();
        assert!(text.contains("o Cube"));
        assert_eq!(text.lines().filter(|line| line.starts_with("f ")).count(), 12);
        assert!(obj_path.with_extension("mtl").exists());
        assert_eq!(report.triangles, 12);
        fs::remove_file(&obj_path).unwrap();
        fs::remove_file(obj_path.with_extension("mtl")).unwrap();

        let fbx_path = temp_path("a.fbx");
        let report = export(&scene, &fbx_path.to_string_lossy(), "fbx").unwrap();
        let text = fs::read_to_string(&fbx_path).unwrap();
        assert!(text.contains("FBXHeaderExtension"));
        assert!(text.contains("Geometry::Cube"));
        assert!(!report.warnings.is_empty());
        fs::remove_file(&fbx_path).unwrap();
    }

    #[test]
    fn export_reports_missing_mesh() {
        let scene = Scene::new();
        let error = export(&scene, "unused.glb", "glb").unwrap_err();
        assert!(error.contains("no mesh objects"));
    }
}
