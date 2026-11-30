//! Asset discovery and import.
//!
//! `asset_search` queries Poly Haven's public API (no key required) or lists a
//! local directory. `asset_import` reads local `.obj`/`.gltf`/`.glb` files or
//! downloads a Poly Haven model and adds its meshes to the scene. Geometry is
//! converted to Forge's BMesh topology; textures and PBR maps are not imported.

use crate::bmesh::BMesh;
use crate::convention::bpy_to_render;
use crate::scene::{Material, Scene};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

const POLYHAVEN_API: &str = "https://api.polyhaven.com";

fn http_json(url: &str) -> Result<Value, String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .user_agent("Forge/0.1 (+asset tools)")
        .build()
        .map_err(|e| format!("Could not build an HTTP client: {e}"))?;
    let response = client
        .get(url)
        .send()
        .map_err(|e| format!("Could not reach \"{url}\": {e}. Check the network connection."))?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("Asset service returned HTTP {status} for \"{url}\"."));
    }
    response
        .json::<Value>()
        .map_err(|e| format!("Asset service returned invalid JSON: {e}"))
}

fn http_bytes(url: &str) -> Result<Vec<u8>, String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .user_agent("Forge/0.1 (+asset tools)")
        .build()
        .map_err(|e| format!("Could not build an HTTP client: {e}"))?;
    let response = client
        .get(url)
        .send()
        .map_err(|e| format!("Could not download \"{url}\": {e}"))?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("Asset download returned HTTP {status}."));
    }
    Ok(response
        .bytes()
        .map_err(|e| format!("Could not read asset bytes: {e}"))?
        .to_vec())
}

fn string_field(value: &Value, key: &str) -> String {
    value.get(key).and_then(Value::as_str).unwrap_or("").to_string()
}

/// Parse the Poly Haven `/assets` response into a stable, compact result list.
fn parse_polyhaven(
    root: &Value,
    query: &str,
    category: &str,
    limit: usize,
) -> Vec<Value> {
    let needle = query.trim().to_ascii_lowercase();
    let mut items: Vec<(u64, Value)> = Vec::new();
    if let Some(map) = root.as_object() {
        for (id, asset) in map {
            let name = string_field(asset, "name");
            let haystack = format!(
                "{} {} {} {}",
                id,
                name,
                string_field(asset, "description"),
                asset["tags"].as_array().map(|a| format!("{a:?}")).unwrap_or_default()
            )
            .to_ascii_lowercase();
            if !needle.is_empty() && !haystack.contains(&needle) {
                continue;
            }
            if !category.is_empty() {
                let categories = asset["categories"].as_array().map(|a| format!("{a:?}")).unwrap_or_default().to_ascii_lowercase();
                if !categories.contains(&category.to_ascii_lowercase()) {
                    continue;
                }
            }
            let downloads = asset["download_count"].as_u64().unwrap_or(0);
            let item = json!({
                "id": id,
                "name": name,
                "type": match asset["type"].as_u64() {
                    Some(0) => "hdri", Some(1) => "texture", Some(2) => "model", _ => "asset",
                },
                "source": "polyhaven",
                "url": format!("https://polyhaven.com/a/{id}"),
                "thumbnail": string_field(asset, "thumbnail_url"),
                "authors": asset["authors"].as_object().map(|m| m.keys().cloned().collect::<Vec<_>>()).unwrap_or_default(),
                "categories": asset["categories"].clone(),
                "tags": asset["tags"].clone(),
                "description": string_field(asset, "description"),
                "polycount": asset["polycount"],
                "dimensions_mm": asset["dimensions"],
                "downloads": downloads,
                "licence": "CC0",
            });
            items.push((downloads, item));
        }
    }
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1["id"].as_str().cmp(&b.1["id"].as_str())));
    items.into_iter().take(limit).map(|(_, item)| item).collect()
}

fn local_search(path: &str, query: &str, limit: usize) -> Result<Vec<Value>, String> {
    let entries = fs::read_dir(path)
        .map_err(|e| format!("Could not read asset directory \"{path}\": {e}. Pass an existing directory in \"path\"."))?;
    let needle = query.trim().to_ascii_lowercase();
    let mut items = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        if !needle.is_empty() && !name.to_ascii_lowercase().contains(&needle) {
            continue;
        }
        let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let kind = match extension.as_str() {
            "glb" | "gltf" => "model",
            "obj" => "model",
            "png" | "jpg" | "jpeg" => "texture",
            _ => continue,
        };
        let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        items.push(json!({
            "id": path.file_stem().and_then(|s| s.to_str()).unwrap_or(&name),
            "name": name,
            "type": kind,
            "source": "local",
            "path": path.to_string_lossy(),
            "size_bytes": size,
        }));
    }
    items.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    Ok(items.into_iter().take(limit).collect())
}

pub fn search(params: &Value) -> Result<Value, String> {
    let source = params.get("source").and_then(Value::as_str).unwrap_or("polyhaven");
    let query = params.get("query").and_then(Value::as_str).unwrap_or("");
    let limit = params.get("limit").and_then(Value::as_u64).unwrap_or(20).clamp(1, 100) as usize;
    let (assets, note) = match source {
        "local" => {
            let path = params.get("path").and_then(Value::as_str).unwrap_or("assets");
            (local_search(path, query, limit)?, format!("Local directory \"{path}\"."))
        }
        "polyhaven" => {
            let asset_type = params.get("asset_type").and_then(Value::as_str).unwrap_or("models");
            let endpoint = match asset_type {
                "all" => format!("{POLYHAVEN_API}/assets"),
                "models" | "textures" | "hdris" => {
                    format!("{POLYHAVEN_API}/assets?t={asset_type}")
                }
                other => return Err(format!("Unknown asset_type \"{other}\". Use all, models, textures or hdris.")),
            };
            let root = http_json(&endpoint)?;
            let category = params.get("category").and_then(Value::as_str).unwrap_or("");
            (parse_polyhaven(&root, query, category, limit), "Assets from Poly Haven (https://polyhaven.com), CC0, free to use for anything.".to_string())
        }
        other => return Err(format!("Unknown asset source \"{other}\". Use polyhaven or local.")),
    };
    Ok(json!({
        "ok": true,
        "summary": format!("Found {} asset(s) from {source}{}", assets.len(), if query.is_empty() { String::new() } else { format!(" matching \"{query}\"") }),
        "source": source,
        "assets": assets,
        "count": assets.len(),
        "note": note,
        "warnings": [],
        "next_steps": ["asset_import", "scene_get_info"],
    }))
}

#[derive(Clone, Debug)]
pub struct ParsedMesh {
    pub name: String,
    pub mesh: BMesh,
}

fn parse_obj(text: &str) -> Result<Vec<ParsedMesh>, String> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<Vec<usize>> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("v") => {
                let values: Vec<f32> = parts.filter_map(|p| p.parse().ok()).collect();
                if values.len() == 3 {
                    positions.push([values[0], values[1], values[2]]);
                }
            }
            Some("f") => {
                let mut face = Vec::new();
                for part in parts {
                    let index = part.split('/').next().unwrap_or("");
                    if let Ok(value) = index.parse::<i64>() {
                        let index = if value > 0 { value - 1 } else { positions.len() as i64 + value };
                        if index >= 0 {
                            face.push(index as usize);
                        }
                    }
                }
                if face.len() >= 3 {
                    faces.push(face);
                }
            }
            _ => {}
        }
    }
    if positions.is_empty() || faces.is_empty() {
        return Err("The OBJ file has no vertices/faces Forge can read.".into());
    }
    Ok(vec![ParsedMesh {
        name: "ImportedOBJ".into(),
        mesh: BMesh::from_faces(&positions, &faces)?,
    }])
}

fn read_accessor(root: &Value, index: usize, binary: &[u8]) -> Result<Vec<f32>, String> {
    let accessor = root["accessors"]
        .get(index)
        .ok_or_else(|| format!("glTF accessor {index} is missing."))?;
    let view_index = accessor["bufferView"].as_u64().ok_or_else(|| "glTF accessor has no bufferView.".to_string())? as usize;
    let view = root["bufferViews"]
        .get(view_index)
        .ok_or_else(|| format!("glTF bufferView {view_index} is missing."))?;
    let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize + accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let length = accessor["count"].as_u64().unwrap_or(0) as usize;
    let components = match accessor["type"].as_str().unwrap_or("") {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => return Err(format!("Unsupported glTF accessor type \"{other}\".")),
    };
    let stride = view["byteStride"].as_u64().unwrap_or((components * 4) as u64) as usize;
    let mut out = Vec::with_capacity(length * components);
    for item in 0..length {
        for component in 0..components {
            let at = offset + item * stride + component * 4;
            if at + 4 > binary.len() {
                return Err("glTF buffer is shorter than its accessors require.".into());
            }
            out.push(f32::from_le_bytes(binary[at..at + 4].try_into().unwrap()));
        }
    }
    Ok(out)
}

fn read_indices(root: &Value, index: usize, binary: &[u8]) -> Result<Vec<usize>, String> {
    let accessor = root["accessors"]
        .get(index)
        .ok_or_else(|| format!("glTF accessor {index} is missing."))?;
    let view_index = accessor["bufferView"].as_u64().ok_or_else(|| "glTF index accessor has no bufferView.".to_string())? as usize;
    let view = root["bufferViews"]
        .get(view_index)
        .ok_or_else(|| format!("glTF bufferView {view_index} is missing."))?;
    let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize + accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let length = accessor["count"].as_u64().unwrap_or(0) as usize;
    let component_type = accessor["componentType"].as_u64().unwrap_or(5125);
    let component_size = match component_type {
        5121 => 1,
        5123 => 2,
        5125 => 4,
        other => return Err(format!("Unsupported glTF index componentType {other}.")),
    };
    let stride = view["byteStride"].as_u64().unwrap_or(component_size as u64) as usize;
    let mut out = Vec::with_capacity(length);
    for item in 0..length {
        let at = offset + item * stride;
        let value = match component_type {
            5121 => *binary.get(at).ok_or("glTF index buffer is truncated.")? as usize,
            5123 => {
                let bytes: [u8; 2] = binary.get(at..at + 2).ok_or("glTF index buffer is truncated.")?.try_into().unwrap();
                u16::from_le_bytes(bytes) as usize
            }
            5125 => {
                let bytes: [u8; 4] = binary.get(at..at + 4).ok_or("glTF index buffer is truncated.")?.try_into().unwrap();
                u32::from_le_bytes(bytes) as usize
            }
            other => return Err(format!("Unsupported glTF index componentType {other}.")),
        };
        out.push(value);
    }
    Ok(out)
}

fn resolve_buffer(root: &Value, external: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let uri = root["buffers"][0]["uri"].as_str().unwrap_or("");
    if let Some(start) = uri.find("base64,") {
        return STANDARD.decode(&uri[start + 7..]).map_err(|e| format!("Invalid base64 glTF buffer: {e}"));
    }
    if let Some(bytes) = external {
        return Ok(bytes.to_vec());
    }
    Err("This glTF references an external .bin buffer; import a .glb or supply the .bin file first.".into())
}

pub fn parse_gltf(json_bytes: &[u8], external_bin: Option<&[u8]>) -> Result<Vec<ParsedMesh>, String> {
    let root: Value = serde_json::from_slice(json_bytes).map_err(|e| format!("Invalid glTF JSON: {e}"))?;
    let binary = resolve_buffer(&root, external_bin)?;
    let mut meshes = Vec::new();
    for (mesh_index, mesh) in root["meshes"].as_array().unwrap_or(&Vec::new()).iter().enumerate() {
        for (primitive_index, primitive) in mesh["primitives"].as_array().unwrap_or(&Vec::new()).iter().enumerate() {
            let Some(position_index) = primitive["attributes"]["POSITION"].as_u64() else { continue };
            let flat = read_accessor(&root, position_index as usize, &binary)?;
            let positions: Vec<[f32; 3]> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            let indices = if let Some(index) = primitive["indices"].as_u64() {
                read_indices(&root, index as usize, &binary)?
            } else {
                (0..positions.len()).collect()
            };
            let faces: Vec<Vec<usize>> = indices.chunks_exact(3).map(|tri| tri.to_vec()).collect();
            if positions.is_empty() || faces.is_empty() {
                continue;
            }
            let name = string_field(mesh, "name");
            let name = if name.is_empty() {
                format!("GLTF_{mesh_index}_{primitive_index}")
            } else {
                name
            };
            meshes.push(ParsedMesh { name, mesh: BMesh::from_faces(&positions, &faces)? });
        }
    }
    if meshes.is_empty() {
        return Err("The glTF has no triangle meshes Forge can read.".into());
    }
    Ok(meshes)
}

pub fn parse_glb(bytes: &[u8]) -> Result<Vec<ParsedMesh>, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("Not a GLB file (bad magic header).".into());
    }
    let json_length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json_start = 20;
    let json_end = json_start + json_length;
    if json_end > bytes.len() {
        return Err("GLB JSON chunk is truncated.".into());
    }
    let mut bin = None;
    let mut cursor = json_end;
    while cursor + 8 <= bytes.len() {
        let chunk_length = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
        let chunk_type = &bytes[cursor + 4..cursor + 8];
        let start = cursor + 8;
        let end = start + chunk_length;
        if end > bytes.len() {
            return Err("GLB binary chunk is truncated.".into());
        }
        if chunk_type == b"BIN\0" {
            bin = Some(&bytes[start..end]);
            break;
        }
        cursor = end;
    }
    parse_gltf(&bytes[json_start..json_end], bin)
}

fn polyhaven_model_bytes(id: &str, resolution: &str) -> Result<(Vec<u8>, Vec<u8>), String> {
    let files = http_json(&format!("{POLYHAVEN_API}/files/{id}"))?;
    let gltf_group = files["gltf"].as_object().ok_or_else(|| {
        format!("Poly Haven asset \"{id}\" has no glTF download. Use a model asset, or search with asset_type=\"models\".")
    })?;
    let entry = gltf_group
        .get(resolution)
        .or_else(|| gltf_group.values().next())
        .and_then(|v| v.get("gltf"))
        .ok_or_else(|| format!("Poly Haven asset \"{id}\" has no glTF entry."))?;
    let gltf_url = string_field(entry, "url");
    if gltf_url.is_empty() {
        return Err(format!("Poly Haven asset \"{id}\" has no glTF URL."));
    }
    let gltf_bytes = http_bytes(&gltf_url)?;
    let mut bin_bytes = Vec::new();
    if let Some(include) = entry["include"].as_object() {
        for (name, value) in include {
            if name.to_ascii_lowercase().ends_with(".bin") {
                let url = string_field(value, "url");
                if !url.is_empty() {
                    bin_bytes = http_bytes(&url)?;
                    break;
                }
            }
        }
    }
    Ok((gltf_bytes, bin_bytes))
}

fn bounds(mesh: &BMesh) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for vert in &mesh.verts {
        for axis in 0..3 {
            min[axis] = min[axis].min(vert.co[axis]);
            max[axis] = max[axis].max(vert.co[axis]);
        }
    }
    if mesh.verts.is_empty() { ([0.0; 3], [0.0; 3]) } else { (min, max) }
}

/// Import assets and add them to `scene`. Returns a report value (not wrapped
/// in `ok`) so the API layer can own history and response formatting.
pub fn import(scene: &mut Scene, params: &Value) -> Result<Value, String> {
    let source = params.get("source").and_then(Value::as_str).unwrap_or("local");
    let name_override = params.get("name").and_then(Value::as_str).unwrap_or("");
    let target_size = params.get("target_size").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let location = params.get("location").and_then(Value::as_array).and_then(|a| {
        if a.len() == 3 { Some(bpy_to_render([
            a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32,
        ])) } else { None }
    });
    let mut warnings: Vec<String> = Vec::new();
    let parsed: Vec<ParsedMesh> = match source {
        "local" => {
            let path = params.get("path").and_then(Value::as_str)
                .ok_or_else(|| "asset_import needs a local \"path\" to a .obj, .gltf or .glb file.".to_string())?;
            let bytes = fs::read(path).map_err(|e| format!("Could not read asset \"{path}\": {e}"))?;
            let extension = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            let parsed = match extension.as_str() {
                "obj" => parse_obj(&String::from_utf8_lossy(&bytes))?,
                "glb" => parse_glb(&bytes)?,
                "gltf" => {
                    let stem = Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("");
                    let bin_path = Path::new(path).with_extension("bin");
                    let external = fs::read(&bin_path).ok().or_else(|| {
                        let root: Value = serde_json::from_slice(&bytes).ok()?;
                        let uri = root["buffers"][0]["uri"].as_str()?;
                        fs::read(Path::new(path).parent().unwrap_or(Path::new(".")).join(uri)).ok()
                    });
                    let _ = stem;
                    parse_gltf(&bytes, external.as_deref())?
                }
                other => return Err(format!("Unsupported local asset type \"{other}\". Use obj, gltf or glb.")),
            };
            warnings.push(format!("Imported \"{path}\" without its textures or PBR maps."));
            parsed
        }
        "polyhaven" => {
            let id = params.get("id").and_then(Value::as_str)
                .ok_or_else(|| "asset_import with source=\"polyhaven\" needs an \"id\" from asset_search.".to_string())?;
            let resolution = params.get("resolution").and_then(Value::as_str).unwrap_or("1k");
            let (gltf_bytes, bin_bytes) = polyhaven_model_bytes(id, resolution)?;
            let parsed = parse_gltf(&gltf_bytes, if bin_bytes.is_empty() { None } else { Some(&bin_bytes) })?;
            warnings.push(format!("Imported Poly Haven asset \"{id}\" ({resolution}) as geometry only; textures were not downloaded. Assets from Poly Haven (https://polyhaven.com), CC0."));
            parsed
        }
        other => return Err(format!("Unknown asset source \"{other}\". Use polyhaven or local.")),
    };
    if parsed.is_empty() {
        return Err("No meshes could be imported from this asset.".into());
    }
    let mut objects = Vec::new();
    for (index, item) in parsed.into_iter().enumerate() {
        let stats = item.mesh.stats();
        let name = if name_override.is_empty() {
            if index == 0 { item.name.clone() } else { format!("{}_{}", item.name, index) }
        } else if index == 0 {
            name_override.to_string()
        } else {
            format!("{name_override}_{index}")
        };
        let id = crate::api::insert_mesh_node(scene, item.mesh.clone(), name.clone(), Material::default(), None);
        if let Some(location) = location {
            if let Some(node) = scene.node_mut(id) {
                node.transform.position = location;
            }
        }
        if target_size > 0.0 {
            let (min, max) = bounds(&item.mesh);
            let longest = (0..3).map(|axis| max[axis] - min[axis]).fold(0.0f32, f32::max);
            if longest > 1e-6 {
                if let Some(node) = scene.node_mut(id) {
                    node.transform.scale = [target_size / longest; 3];
                }
            }
        }
        objects.push(json!({"id": id, "name": name, "vertices": stats.verts, "faces": stats.faces}));
    }
    scene.revision += 1;
    Ok(json!({
        "objects": objects,
        "warnings": warnings,
        "summary": format!("Imported {} mesh object(s)", objects.len()),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::History;

    #[test]
    fn polyhaven_parsing_filters_and_ranks() {
        let fixture = json!({
            "chair": {"name": "Chair", "type": 2, "tags": ["wood"], "categories": ["furniture"], "download_count": 5, "thumbnail_url": "t", "authors": {"A": "All"}, "description": "wooden"},
            "table": {"name": "Table", "type": 2, "tags": ["wood"], "categories": ["furniture"], "download_count": 9, "thumbnail_url": "t2", "authors": {}, "description": "wooden"},
            "rock": {"name": "Rock", "type": 2, "tags": ["stone"], "categories": ["nature"], "download_count": 99, "thumbnail_url": "t3", "authors": {}, "description": "stone"}
        });
        let all = parse_polyhaven(&fixture, "", "", 10);
        assert_eq!(all.len(), 3);
        assert_eq!(all[0]["id"], "rock");
        let wood = parse_polyhaven(&fixture, "wood", "", 10);
        assert_eq!(wood.len(), 2);
        assert_eq!(wood[0]["id"], "table");
        let furniture = parse_polyhaven(&fixture, "", "furniture", 1);
        assert_eq!(furniture.len(), 1);
        assert_eq!(furniture[0]["id"], "table");
    }

    #[test]
    fn obj_parser_reads_quads() {
        let obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 4/4/4\n";
        let parsed = parse_obj(obj).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].mesh.stats().verts, 4);
        assert_eq!(parsed[0].mesh.stats().faces, 1);
    }

    #[test]
    fn glb_parser_reads_exported_cube() {
        let mut scene = Scene::new();
        let mut history = History::default();
        crate::api::dispatch(&mut scene, &mut history, 4096, "object_create", &json!({"primitive": "cube"})).unwrap();
        let path = std::env::temp_dir().join(format!("forge_asset_glb_{}.glb", std::process::id()));
        crate::exporter::export(&scene, &path.to_string_lossy(), "glb").unwrap();
        let bytes = fs::read(&path).unwrap();
        let parsed = parse_glb(&bytes).unwrap();
        assert_eq!(parsed[0].mesh.stats().faces, 12);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn local_import_adds_a_node() {
        let mut scene = Scene::new();
        let path = std::env::temp_dir().join(format!("forge_asset_obj_{}.obj", std::process::id()));
        fs::write(&path, "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n").unwrap();
        let report = import(&mut scene, &json!({"source": "local", "path": path.to_string_lossy(), "target_size": 2.0})).unwrap();
        assert_eq!(report["objects"].as_array().unwrap().len(), 1);
        assert_eq!(
            scene.nodes.iter().filter(|n| matches!(n.kind, crate::scene::NodeKind::Mesh { .. })).count(),
            1
        );
        let id = report["objects"][0]["id"].as_u64().unwrap() as u32;
        assert!((scene.node(id).unwrap().transform.scale[0] - 2.0).abs() < 1e-5);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn gltf_u16_indices_use_two_byte_stride() {
        let mut binary = Vec::new();
        for value in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        for value in [0u16, 1, 2] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        let root = json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": binary.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 6},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        });
        let parsed = parse_gltf(&serde_json::to_vec(&root).unwrap(), Some(&binary)).unwrap();
        assert_eq!(parsed[0].mesh.stats().faces, 1);
    }

    #[test]
    #[ignore = "requires live network access; not part of CI"]
    fn polyhaven_live_search() {
        let result = search(&json!({"source": "polyhaven", "query": "chair", "asset_type": "models", "limit": 3})).unwrap();
        assert_eq!(result["ok"], true);
        assert!(result["count"].as_u64().unwrap() > 0, "{result}");
        assert!(result["assets"][0]["url"].as_str().unwrap().contains("polyhaven.com"));
    }

    #[test]
    #[ignore = "requires live network access; not part of CI"]
    fn polyhaven_live_import() {
        let mut scene = Scene::new();
        let report = import(
            &mut scene,
            &json!({"source": "polyhaven", "id": "ArmChair_01", "resolution": "1k", "target_size": 1.0}),
        )
        .unwrap();
        assert!(report["objects"].as_array().unwrap().len() > 0, "{report}");
    }

    #[test]
    fn local_search_lists_supported_files() {
        let dir = std::env::temp_dir().join(format!("forge_asset_dir_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        fs::write(dir.join("chair.obj"), "v 0 0 0\n").unwrap();
        let items = local_search(&dir.to_string_lossy(), "", 10).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["name"], "chair.obj");
        fs::remove_dir_all(&dir).unwrap();
    }
}
