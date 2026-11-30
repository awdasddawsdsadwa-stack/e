//! Model Context Protocol server over stdio (JSON-RPC 2.0).
//!
//! Runs on its own tokio runtime in a dedicated thread. stdout is reserved
//! exclusively for newline-delimited JSON-RPC messages.

use crate::ipc::{AppCommand, CommandSender};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::oneshot;

const PROTOCOL_VERSION: &str = "2025-06-18";
const SUPPORTED_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const SERVER_NAME: &str = "forge-mcp";
const SERVER_VERSION: &str = "0.1.0";

static NEXT_COMMAND_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Deserialize)]
struct RpcRequest {
    jsonrpc: String,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Option<Value>,
}

/// Spawn the blocking tokio runtime + stdio loop on a dedicated OS thread.
pub fn spawn(command_tx: CommandSender) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("forge-mcp-stdio".into())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("[forge-mcp] failed to build tokio runtime: {err}");
                    return;
                }
            };
            runtime.block_on(serve(command_tx));
        })
        .expect("failed to spawn MCP thread")
}

async fn serve(command_tx: CommandSender) {
    let stdin = tokio::io::stdin();
    let mut reader = BufReader::new(stdin);
    let mut stdout = tokio::io::stdout();
    let mut line = String::new();

    loop {
        line.clear();
        let read = match reader.read_line(&mut line).await {
            Ok(n) => n,
            Err(err) => {
                eprintln!("[forge-mcp] stdin read error: {err}");
                break;
            }
        };
        if read == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let Some(response) = dispatch(trimmed, &command_tx).await else {
            continue;
        };

        let mut bytes = match serde_json::to_vec(&response) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("[forge-mcp] failed to serialise response: {err}");
                continue;
            }
        };
        bytes.push(b'\n');
        if let Err(err) = stdout.write_all(&bytes).await {
            eprintln!("[forge-mcp] stdout write error: {err}");
            break;
        }
        let _ = stdout.flush().await;
    }
    eprintln!("[forge-mcp] stdio loop ended");
}

async fn dispatch(raw: &str, tx: &CommandSender) -> Option<Value> {
    let request: RpcRequest = match serde_json::from_str(raw) {
        Ok(r) => r,
        Err(err) => {
            return Some(error_response(
                Value::Null,
                -32700,
                format!("Parse error: {err}"),
            ));
        }
    };

    if request.jsonrpc != "2.0" {
        return Some(error_response(
            request.id.clone().unwrap_or(Value::Null),
            -32600,
            "Invalid Request: jsonrpc must be '2.0'".into(),
        ));
    }

    // Notifications (no id) never receive a response.
    if request.id.is_none() {
        // `notifications/initialized` and anything else are intentionally ignored.
        return None;
    }
    let id = request.id.clone().unwrap();

    let params = request.params.clone().unwrap_or_else(|| json!({}));
    let result = match request.method.as_str() {
        "initialize" => {
            let requested = params.get("protocolVersion").and_then(Value::as_str);
            Ok(initialize_result(requested))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "tools/call" => call_tool(params, tx).await,
        "resources/list" => Ok(json!({ "resources": resource_definitions() })),
        "resources/read" => {
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            if uri == "forge://guide/modeling" {
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "text/markdown",
                        "text": crate::api::MODELING_GUIDE,
                    }]
                }))
            } else {
                Err((-32602, format!("Unknown resource \"{uri}\". Call resources/list.")))
            }
        }
        other => Err((-32601, format!("Method not found: {other}"))),
    };

    Some(match result {
        Ok(value) => json!({ "jsonrpc": "2.0", "id": id, "result": value }),
        Err((code, message)) => error_response(id, code, message),
    })
}

fn error_response(id: Value, code: i64, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}

fn initialize_result(requested: Option<&str>) -> Value {
    let negotiated = requested
        .filter(|v| SUPPORTED_VERSIONS.contains(v))
        .unwrap_or(PROTOCOL_VERSION);
    json!({
        "protocolVersion": negotiated,
        "capabilities": {
            "tools": { "listChanged": false },
            "resources": { "listChanged": false }
        },
        "serverInfo": {
            "name": SERVER_NAME,
            "version": SERVER_VERSION
        },
        "instructions": "Forge exposes scene inspection and modeling tools. Call tools/list to discover them."
    })
}

fn number_p(desc: &str, unit: &str, default: f64, min: f64, max: f64, example: f64) -> Value {
    json!({
        "type": "number",
        "description": format!("{desc} Unit: {unit}. Default: {default}. Range: [{min}, {max}]. Example: {example}."),
        "default": default,
        "minimum": min,
        "maximum": max,
        "examples": [example],
    })
}

fn int_p(desc: &str, unit: &str, default: i64, min: i64, max: i64, example: i64) -> Value {
    json!({
        "type": "integer",
        "description": format!("{desc} Unit: {unit}. Default: {default}. Range: [{min}, {max}]. Example: {example}."),
        "default": default,
        "minimum": min,
        "maximum": max,
        "examples": [example],
    })
}

fn bool_p(desc: &str, default: bool, example: bool) -> Value {
    json!({
        "type": "boolean",
        "description": format!("{desc} Default: {default}. Example: {example}."),
        "default": default,
        "examples": [example],
    })
}

fn text_p(desc: &str, default: Option<&str>, example: &str) -> Value {
    let mut value = json!({
        "type": "string",
        "description": format!("{desc} Example: \"{example}\"."),
        "examples": [example],
    });
    if let Some(default) = default {
        value["default"] = json!(default);
        value["description"] = json!(format!(
            "{desc} Default: \"{default}\". Example: \"{example}\"."
        ));
    }
    value
}

fn enum_p(desc: &str, values: &[&str], default: &str, example: &str) -> Value {
    json!({
        "type": "string",
        "enum": values,
        "description": format!("{desc} Enum: {}. Default: \"{default}\". Example: \"{example}\".", values.join(" | ")),
        "default": default,
        "examples": [example],
    })
}

fn vec3_p(desc: &str, unit: &str, default: [f64; 3], min: f64, max: f64, example: [f64; 3]) -> Value {
    json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 3,
        "maxItems": 3,
        "description": format!("{desc} Blender-space [x, y, z], Z-up. Unit: {unit}. Default: {:?}. Range per component: [{min}, {max}]. Example: {:?}.", default, example),
        "default": default,
        "examples": [example],
    })
}

fn vec4_p(desc: &str, unit: &str, default: [f64; 4], min: f64, max: f64, example: [f64; 4]) -> Value {
    json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 4,
        "maxItems": 4,
        "description": format!("{desc} Unit: {unit}. Default: {:?}. Range per component: [{min}, {max}]. Example: {:?}.", default, example),
        "default": default,
        "examples": [example],
    })
}

fn id_p() -> Value {
    int_p("Object id from scene_get_info; alternative to \"name\".", "id", 0, 0, 1_000_000, 1)
}

fn names_p() -> Value {
    text_p("Object name from scene_get_info; alternative to \"id\".", None, "Cube")
}

fn output_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": true,
        "required": ["ok", "summary"],
        "properties": {
            "ok": { "type": "boolean", "description": "True when the call succeeded." },
            "summary": { "type": "string", "description": "One-line human-readable summary of what happened." },
            "mesh": {
                "description": "Mesh statistics, validation, modifiers and selection, or null.",
                "type": ["object", "null"],
                "properties": {
                    "stats": { "type": "object", "description": "verts, edges, faces, triangles and Euler characteristic." },
                    "validation": { "type": "object", "description": "Manifoldness, degenerate faces, boundary edges and issues." },
                    "selection": { "type": "object", "description": "Selected vertex, edge and face indices." },
                    "modifiers": { "type": "array", "items": { "type": "object" } },
                },
            },
            "selection": {
                "type": ["object", "null"],
                "description": "mode plus selected vertices, edges and faces, with counts.",
            },
            "warnings": { "type": "array", "items": { "type": "string" } },
            "next_steps": { "type": "array", "items": { "type": "string" } },
        },
    })
}

fn tool(
    name: &str,
    title: &str,
    description: &str,
    read_only: bool,
    destructive: bool,
    idempotent: bool,
    params: Vec<(&str, Value)>,
    required: &[&str],
    example: Value,
) -> Value {
    let mut properties = serde_json::Map::new();
    for (key, value) in params {
        properties.insert(key.to_string(), value);
    }
    json!({
        "name": name,
        "title": title,
        "description": description,
        "annotations": {
            "title": title,
            "readOnlyHint": read_only,
            "destructiveHint": destructive,
            "idempotentHint": idempotent,
            "openWorldHint": false,
        },
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        },
        "outputSchema": output_schema(),
        "example": example,
    })
}

macro_rules! params {
    ($(($key:expr, $value:expr)),* $(,)?) => { vec![$(($key, $value)),*] };
}

fn tool_definitions() -> Vec<Value> {
    vec![
        tool(
            "scene_get_info", "Inspect the scene",
            "Inspect the Blender scene: objects, ids, selection, units and timeline, with coordinates in Blender Z-up metres. Blender equivalent: bpy.context.scene (read-only). Use it first to discover object names and ids. Returns an object list, convention block, selected id and timeline.",
            true, false, true, params![], &[], json!({}),
        ),
        tool(
            "scene_undo", "Undo the last edit",
            "Undo the last modeling operation, including a whole run_operations batch. Blender equivalent: bpy.ops.ed.undo. Use after a mistake or to compare before and after. Returns the restored mesh and selection.",
            false, false, false, params![], &[], json!({}),
        ),
        tool(
            "scene_clear", "Clear modeled objects",
            "Delete every mesh, empty and armature while keeping the camera and lights. Blender equivalent: selecting all objects then bpy.ops.object.delete. Use to start a clean modeling session. Returns the number of removed objects.",
            false, true, true, params![], &[], json!({}),
        ),
        tool(
            "object_get_info", "Inspect an object",
            "Inspect one object by id or name: transform, dimensions, material and topology. Blender equivalent: bpy.data.objects[name]. Use before editing to confirm object type and Blender-space dimensions. Returns the object, mesh and selection summaries.",
            true, false, true,
            params![("id", id_p()), ("name", names_p())], &[], json!({"name": "Cube"}),
        ),
        tool(
            "object_create", "Create a primitive",
            "Create a Blender-sized primitive (cube size 2, plane, circle, UV sphere 32/16, ico sphere, cylinder 32 with n-gon caps, cone, torus) or a mesh from faces. Blender equivalent: bpy.ops.mesh.primitive_*_add. Use as the starting point for any modeling task. Returns the new object id, object and mesh topology.",
            false, false, false,
            params![
                ("primitive", enum_p("Primitive to create.", &["cube", "plane", "circle", "sphere", "ico_sphere", "cylinder", "cone", "torus"], "cube", "cube")),
                ("type", text_p("Alias of primitive, accepted for Blender MCP compatibility.", None, "cube")),
                ("name", text_p("Name for the new object; Blender-style .001 suffixes are added automatically.", None, "Cube")),
                ("size", number_p("Overall size of a cube or plane.", "metres", 2.0, 0.001, 1000.0, 2.0)),
                ("radius", number_p("Radius of a sphere, cylinder or cone.", "metres", 1.0, 0.001, 1000.0, 1.0)),
                ("radius2", number_p("Top radius of a cone.", "metres", 0.0, 0.0, 1000.0, 0.0)),
                ("depth", number_p("Depth of a cylinder or cone.", "metres", 2.0, 0.001, 1000.0, 2.0)),
                ("vertices", int_p("Radial vertex count for a cylinder, cone or circle.", "vertices", 32, 3, 256, 32)),
                ("rings", int_p("Ring count for a UV sphere.", "rings", 16, 3, 128, 16)),
                ("ring_count", int_p("Alias of rings.", "rings", 16, 3, 128, 16)),
                ("subdivisions", int_p("Ico sphere subdivisions.", "levels", 2, 1, 6, 2)),
                ("major_segments", int_p("Torus major segments.", "segments", 32, 3, 256, 32)),
                ("minor_segments", int_p("Torus minor segments.", "segments", 8, 3, 128, 8)),
                ("major_radius", number_p("Torus major radius.", "metres", 1.0, 0.001, 1000.0, 1.0)),
                ("minor_radius", number_p("Torus minor radius.", "metres", 0.25, 0.001, 1000.0, 0.25)),
                ("location", vec3_p("Blender-space object origin.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [1.0, 2.0, 0.0])),
                ("rotation_euler", vec3_p("XYZ Euler rotation.", "radians", [0.0, 0.0, 0.0], -6.283185, 6.283185, [0.0, 0.0, 0.785])),
                ("scale", vec3_p("Axis scale multiplier.", "factor", [1.0, 1.0, 1.0], 0.001, 1000.0, [1.0, 1.0, 1.0])),
                ("base_color", vec4_p("Linear RGBA base colour.", "linear RGBA", [0.72, 0.74, 0.78, 1.0], 0.0, 1.0, [0.8, 0.2, 0.2, 1.0])),
                ("roughness", number_p("PBR roughness.", "0..1", 0.75, 0.0, 1.0, 0.5)),
                ("metallic", number_p("PBR metallic.", "0..1", 0.0, 0.0, 1.0, 0.0)),
            ],
            &[], json!({"primitive": "cube", "name": "Cube"}),
        ),
        tool(
            "object_modify", "Modify an object transform",
            "Move, rotate, scale, rename or hide an object, or set its dimensions in Blender units. Blender equivalent: object transform properties and bpy.ops.object.transform_apply. Use to place a modeled object in the scene. Returns the updated object and mesh.",
            false, false, true,
            params![
                ("id", id_p()), ("name", names_p()),
                ("location", vec3_p("Object origin position.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [1.0, 2.0, 0.0])),
                ("rotation_euler", vec3_p("XYZ Euler rotation.", "radians", [0.0, 0.0, 0.0], -6.283185, 6.283185, [0.0, 0.0, 0.785])),
                ("rotation_quaternion", vec4_p("Quaternion alternative to rotation_euler.", "unit quaternion", [0.0, 0.0, 0.0, 1.0], -1.0, 1.0, [0.0, 0.0, 0.0, 1.0])),
                ("scale", vec3_p("Axis scale multiplier.", "factor", [1.0, 1.0, 1.0], 0.001, 1000.0, [2.0, 2.0, 2.0])),
                ("dimensions", vec3_p("World-space bounding-box size; converted to scale.", "metres", [2.0, 2.0, 2.0], 0.0, 10000.0, [4.0, 4.0, 4.0])),
                ("visible", bool_p("Object visibility.", true, true)),
                ("new_name", text_p("Replacement object name.", None, "Cube_Renamed")),
            ], &[], json!({"name": "Cube", "location": [1.0, 2.0, 0.0]}),
        ),
        tool(
            "object_delete", "Delete an object",
            "Delete one object by id or name, or all objects when all=true. Blender equivalent: bpy.ops.object.delete. Use to remove finished or unwanted objects. Returns the deleted name or count.",
            false, true, false,
            params![("id", id_p()), ("name", names_p()), ("all", bool_p("Delete every object instead of one.", false, false))],
            &[], json!({"name": "Cube"}),
        ),
        tool(
            "object_select", "Set the active object",
            "Select an object by id or name, or clear selection with none=true. Blender equivalent: setting bpy.context.view_layer.objects.active. Use before a mesh operator when several objects exist. Returns the selected id and mesh.",
            false, false, true,
            params![("id", id_p()), ("name", names_p()), ("none", bool_p("Clear the active object.", false, false))],
            &[], json!({"name": "Cube"}),
        ),
        tool(
            "mesh_create_from_faces", "Create a mesh from faces",
            "Build a mesh directly from Blender-space vertices and polygonal face loops, including quads and n-gons. Blender equivalent: Mesh.from_pydata (from_pydata). Use when importing hand-authored polygon geometry. Returns the new object, topology and selection.",
            false, false, false,
            params![
                ("vertices", json!({"type": "array", "description": "Array of Blender-space [x, y, z] positions. Unit: metres. Range per component: [-10000, 10000]. Example: [[0,0,0],[1,0,0],[1,1,0],[0,1,0]].", "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}, "examples": [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]]})),
                ("faces", json!({"type": "array", "description": "Array of vertex-index loops; three or more indices per face. Unit: indices. Default: required. Range: [0, vertices-1]. Example: [[0,1,2,3]].", "items": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 3}, "examples": [[[0, 1, 2, 3]]]})),
                ("name", text_p("Name for the new mesh object.", None, "Quad")),
                ("base_color", vec4_p("Linear RGBA base colour.", "linear RGBA", [0.72, 0.74, 0.78, 1.0], 0.0, 1.0, [0.8, 0.2, 0.2, 1.0])),
            ],
            &["vertices", "faces"],
            json!({"vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], "faces": [[0, 1, 2, 3]], "name": "Quad"}),
        ),
        tool(
            "mesh_get_topology", "Read real topology",
            "List real vertices, edges, face loops, UVs, corner normals, selection flags and validation, with offset and limit paging. Blender equivalent: Mesh.vertices / edges / polygons. Use before selecting by index or verifying an operator. Returns statistics, validation and paged element arrays.",
            true, false, true,
            params![
                ("id", id_p()), ("name", names_p()),
                ("offset", int_p("First element index to return.", "indices", 0, 0, 1_000_000, 0)),
                ("limit", int_p("Maximum elements per array.", "elements", 200, 1, 5000, 10)),
                ("include_uvs", bool_p("Include per-loop UV coordinates.", true, true)),
            ], &[], json!({"name": "Cube", "offset": 0, "limit": 10, "include_uvs": true}),
        ),
        tool(
            "mesh_select", "Select mesh elements by meaning",
            "Select vertices, edges or faces by all, none, index, linked, loop, material, facing, boundary, sharp, non_manifold or box. Blender equivalent: bpy.ops.mesh.select_all / select_linked / select_similar / select_non_manifold. Use this instead of computing triangle indices by hand. Returns the selection mode and selected index lists.",
            false, false, true,
            params![
                ("id", id_p()), ("name", names_p()),
                ("mode", enum_p("Element domain to select.", &["vertex", "edge", "face"], "face", "face")),
                ("by", enum_p("Selection method.", &["all", "none", "index", "linked", "loop", "material", "facing", "normal_direction", "boundary", "sharp", "non_manifold", "box"], "all", "facing")),
                ("select", bool_p("True selects, false deselects the matched elements.", true, true)),
                ("indices", json!({"type": "array", "description": "Element indices for by=index. Unit: indices. Default: empty. Range: [0, element count-1]. Example: [0,3].", "items": {"type": "integer", "minimum": 0}, "examples": [[0, 3]]})),
                ("seed", int_p("Seed element for by=linked or by=loop.", "indices", 0, 0, 1_000_000, 0)),
                ("material", int_p("Material index for by=material.", "indices", 0, 0, 65535, 0)),
                ("direction", vec3_p("Facing direction for by=facing, in Blender space.", "direction", [0.0, 0.0, 1.0], -1.0, 1.0, [0.0, 0.0, 1.0])),
                ("min_dot", number_p("Minimum normal dot product for by=facing.", "dot product", 0.5, -1.0, 1.0, 0.5)),
                ("min", vec3_p("Box minimum for by=box.", "metres", [-1.0, -1.0, -1.0], -10000.0, 10000.0, [-1.0, -1.0, -1.0])),
                ("max", vec3_p("Box maximum for by=box.", "metres", [1.0, 1.0, 1.0], -10000.0, 10000.0, [1.0, 1.0, 1.0])),
            ], &[], json!({"name": "Cube", "mode": "face", "by": "facing", "direction": [0.0, 0.0, 1.0]}),
        ),
        tool(
            "mesh_extrude_region", "Extrude a selected region",
            "Extrude the selected vertices, edges or faces along their normal or a Blender-space vector. Blender equivalent: bpy.ops.mesh.extrude_region_move. Use to grow a region into new geometry. Returns the new topology and selection.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("translate", vec3_p("Extrusion vector in Blender space.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [0.0, 0.0, 1.0])),
                ("move_along_normal", number_p("Extra distance along the region normal.", "metres", 0.0, -10000.0, 10000.0, 0.0)),
            ], &[], json!({"name": "Cube", "translate": [0.0, 0.0, 1.0]}),
        ),
        tool(
            "mesh_inset", "Inset selected faces",
            "Inset selected faces with a thickness and optional depth. Blender equivalent: bpy.ops.mesh.inset. Use to create a border loop around a face before beveling or detailing. Returns the new topology and selection.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("thickness", number_p("Inset thickness measured inward from the face border.", "metres", 0.05, 0.0, 1000.0, 0.2)),
                ("depth", number_p("Extrude the inset face along its normal.", "metres", 0.0, -1000.0, 1000.0, 0.0)),
                ("use_even_offset", bool_p("Compensate thickness for non-perpendicular edges.", true, false)),
            ], &[], json!({"name": "Cube", "thickness": 0.2}),
        ),
        tool(
            "mesh_bevel", "Bevel selected edges or vertices",
            "Bevel selected edges or vertices with an offset, segment count and affect mode. Blender equivalent: bpy.ops.mesh.bevel. Use to chamfer hard-surface corners. Returns the new topology and any limitation warnings.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("offset", number_p("Distance cut back from each edge.", "metres", 0.1, 0.0, 1000.0, 0.1)),
                ("segments", int_p("Number of bevel segments.", "segments", 1, 1, 64, 1)),
                ("affect", enum_p("What to bevel.", &["EDGES", "VERTICES"], "EDGES", "EDGES")),
                ("profile", number_p("Bevel profile shape; 0.5 is circular.", "0..1", 0.5, 0.0, 1.0, 0.5)),
                ("angle_limit_deg", number_p("Only bevel edges above this angle in Blender.", "degrees", 30.0, 0.0, 180.0, 30.0)),
            ], &[], json!({"name": "Cube", "offset": 0.1, "segments": 1, "affect": "EDGES"}),
        ),
        tool(
            "mesh_loopcut", "Add an edge loop",
            "Add one or more cuts across the quad ring containing an edge. Blender equivalent: bpy.ops.mesh.loopcut_slide. Use to add edge loops for deformation or detail. Returns the new topology and created cross edges.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("edge_index", int_p("Edge that starts the quad ring; omit to use edge 0.", "indices", 0, 0, 1_000_000, 0)),
                ("number_cuts", int_p("Number of parallel cuts.", "cuts", 1, 1, 16, 1)),
            ], &[], json!({"name": "Cube", "edge_index": 0, "number_cuts": 1}),
        ),
        tool(
            "mesh_subdivide", "Subdivide selected faces",
            "Subdivide selected faces and edges with the given number of cuts. Blender equivalent: bpy.ops.mesh.subdivide. Use to add geometry before further modeling. Returns the new topology and selection.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("number_cuts", int_p("Cuts per edge.", "cuts", 1, 1, 16, 1)),
            ], &[], json!({"name": "Cube", "number_cuts": 1}),
        ),
        tool(
            "mesh_remove_doubles", "Weld coincident vertices",
            "Merge vertices closer than a threshold into one. Blender equivalent: bpy.ops.mesh.remove_doubles. Use to clean imported or accidentally duplicated geometry. Returns the new topology and validation.",
            false, false, true,
            params![
                ("id", id_p()), ("name", names_p()),
                ("threshold", number_p("Maximum distance between merged vertices.", "metres", 0.0001, 0.0, 1000.0, 0.0001)),
            ], &[], json!({"name": "Cube", "threshold": 0.0001}),
        ),
        tool(
            "mesh_dissolve", "Dissolve topology",
            "Dissolve selected faces, edges or vertices without moving the surrounding surface. Blender equivalent: bpy.ops.mesh.dissolve_faces / dissolve_edges / dissolve_verts. Use to remove unnecessary topology. Returns the resulting topology and selection.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("mode", enum_p("Element domain to dissolve.", &["faces", "edges", "verts"], "faces", "faces")),
            ], &[], json!({"name": "Cube", "mode": "faces"}),
        ),
        tool(
            "mesh_delete", "Delete mesh elements",
            "Delete selected vertices, edges or faces. Blender equivalent: bpy.ops.mesh.delete. Use to open holes or remove geometry. Returns the resulting topology and validation warnings.",
            false, true, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("mode", enum_p("Element domain to delete.", &["verts", "edges", "faces", "only_faces"], "faces", "faces")),
            ], &[], json!({"name": "Cube", "mode": "faces"}),
        ),
        tool(
            "mesh_bridge_edge_loops", "Bridge two edge loops",
            "Connect exactly two selected closed edge loops with a strip of quads. Blender equivalent: bpy.ops.mesh.bridge_edge_loops. Use to join two open boundaries of equal length. Returns the bridged topology.",
            false, false, false,
            params![("id", id_p()), ("name", names_p())], &[], json!({"name": "Cube"}),
        ),
        tool(
            "mesh_fill", "Fill selected boundary loops",
            "Create faces across each selected closed boundary edge loop. Blender equivalent: bpy.ops.mesh.fill. Use to cap holes in an open mesh. Returns the filled topology.",
            false, false, false,
            params![("id", id_p()), ("name", names_p())], &[], json!({"name": "Cube"}),
        ),
        tool(
            "mesh_normals", "Fix face normals",
            "Flip selected face normals or recalculate normals consistently across the mesh. Blender equivalent: bpy.ops.mesh.flip_normals and bpy.ops.mesh.normals_make_consistent. Use when surfaces shade inside-out. Returns the topology and number of faces flipped.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("action", enum_p("Normal operation to perform.", &["flip", "make_consistent", "recalculate"], "make_consistent", "make_consistent")),
            ], &[], json!({"name": "Cube", "action": "make_consistent"}),
        ),
        tool(
            "mesh_shade", "Shade and mark edges",
            "Set flat or smooth shading with an auto-smooth angle and optionally mark selected edges sharp or seams. Blender equivalent: bpy.ops.mesh.shade_smooth / shade_flat and mark_sharp / mark_seam. Use to control hard-surface shading and UV seams. Returns the topology and applied flags.",
            false, false, true,
            params![
                ("id", id_p()), ("name", names_p()),
                ("smooth", bool_p("Use smooth shading with angle-based auto-smooth.", false, true)),
                ("auto_smooth_angle_deg", number_p("Angle above which shared edges stay sharp.", "degrees", 30.0, 0.0, 180.0, 30.0)),
                ("sharp", bool_p("Mark or clear sharp on selected edges.", false, true)),
                ("seam", bool_p("Mark or clear UV seams on selected edges.", false, true)),
            ], &[], json!({"name": "Cube", "smooth": true, "auto_smooth_angle_deg": 30.0}),
        ),
        tool(
            "mesh_get_modeling_guide", "Read the modeling guide",
            "Return the short modeling guide describing the selection-first modeling loop and every operator's Blender equivalent. No Blender equivalent: this is Forge documentation. Use when unsure how to structure a modeling task. Returns a markdown guide and the current mesh summary.",
            true, false, true,
            params![("id", id_p())], &[], json!({}),
        ),
        tool(
            "modifier_add", "Add a modifier",
            "Add a non-destructive Mirror, Array, Solidify, Bevel or Subdivision Surface modifier. Blender equivalent: bpy.types.Object.modifiers.new. Use for parametric edits you may still want to change. Returns the evaluated mesh and modifier stack.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("type", enum_p("Modifier type to add.", &["mirror", "array", "solidify", "bevel", "subdivision_surface", "subsurf"], "mirror", "mirror")),
                ("modifier", text_p("Alias of type, accepted for Blender MCP compatibility.", None, "mirror")),
                ("modifier_name", text_p("Optional label for the modifier.", None, "Mirror")),
                ("enabled", bool_p("Whether the modifier is active.", true, true)),
                ("axis", enum_p("Mirror axis.", &["X", "Y", "Z", "0", "1", "2"], "X", "X")),
                ("use_clip", bool_p("Mirror modifier clip option.", false, false)),
                ("use_mirror_merge", bool_p("Weld mirrored vertices at the threshold.", true, true)),
                ("merge_threshold", number_p("Mirror merge distance.", "metres", 0.001, 0.0, 1000.0, 0.001)),
                ("count", int_p("Array count.", "copies", 2, 1, 200, 3)),
                ("offset", vec3_p("Array offset vector, or relative offset when use_relative_offset is true.", "metres", [1.0, 0.0, 0.0], -1000.0, 1000.0, [2.0, 0.0, 0.0])),
                ("use_relative_offset", bool_p("Use relative offsets for an Array modifier.", true, false)),
                ("thickness", number_p("Solidify thickness and Bevel offset.", "metres", 0.1, 0.0, 1000.0, 0.2)),
                ("solidify_offset", number_p("Solidify offset (-1 inside, 0 centred, 1 outside).", "factor", -1.0, -1.0, 1.0, -1.0)),
                ("segments", int_p("Bevel segment count.", "segments", 1, 1, 64, 1)),
                ("angle_limit_deg", number_p("Bevel angle limit in Blender.", "degrees", 30.0, 0.0, 180.0, 30.0)),
                ("levels", int_p("Subdivision Surface levels.", "levels", 1, 1, 6, 1)),
            ], &[], json!({"name": "Cube", "type": "mirror", "axis": "X"}),
        ),
        tool(
            "modifier_remove", "Remove a modifier",
            "Remove a modifier by index or name; without either, the last modifier is removed. Blender equivalent: bpy.ops.object.modifier_remove. Use to discard a parametric edit. Returns the remaining stack and topology.",
            false, true, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("index", int_p("Modifier stack index.", "indices", 0, 0, 1000, 0)),
                ("modifier_name", text_p("Modifier name, alternative to index.", None, "Mirror")),
            ], &[], json!({"name": "Cube", "index": 0}),
        ),
        tool(
            "modifier_apply", "Apply a modifier",
            "Permanently apply one modifier to the editable base mesh. Blender equivalent: bpy.ops.object.modifier_apply. Use when the parametric edit is final. Returns the rewritten topology and remaining stack.",
            false, true, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("index", int_p("Modifier stack index to apply.", "indices", 0, 0, 1000, 0)),
            ], &[], json!({"name": "Cube", "index": 0}),
        ),
        tool(
            "material_set", "Set material properties",
            "Set PBR base colour, roughness and metallic on a mesh. Blender equivalent: Principled BSDF material inputs. Use to finish a model visually. Returns the material summary.",
            false, false, true,
            params![
                ("id", id_p()), ("name", names_p()),
                ("base_color", vec4_p("Linear RGBA base colour.", "linear RGBA", [0.72, 0.74, 0.78, 1.0], 0.0, 1.0, [0.8, 0.2, 0.2, 1.0])),
                ("roughness", number_p("PBR roughness.", "0..1", 0.75, 0.0, 1.0, 0.5)),
                ("metallic", number_p("PBR metallic.", "0..1", 0.0, 0.0, 1.0, 0.0)),
                ("texture_path", text_p("Optional PNG/JPEG file to load into a texture slot; images are clamped to the GPU-safe limit.", None, "C:/textures/wood.png")),
                ("texture_slot", enum_p("Slot for texture_path.", &["albedo", "roughness", "normal"], "albedo", "albedo")),
            ], &[], json!({"name": "Cube", "base_color": [0.8, 0.2, 0.2, 1.0], "roughness": 0.5}),
        ),
        tool(
            "material_generate_texture", "Generate a procedural texture",
            "Generate a procedural checkerboard, value noise, wood, brick, gradient or scratches texture into an albedo, roughness or normal slot. Blender equivalent: procedural shader texture nodes. Use to add detail without external images. Returns the texture summary.",
            false, false, false,
            params![
                ("id", id_p()), ("name", names_p()),
                ("pattern", enum_p("Pattern to generate.", &["checkerboard", "value_noise", "wood", "brick", "gradient", "scratches"], "checkerboard", "checkerboard")),
                ("size", int_p("Texture width and height.", "pixels", 256, 2, 4096, 64)),
                ("scale", number_p("Pattern frequency multiplier.", "factor", 8.0, 0.01, 1000.0, 8.0)),
                ("seed", int_p("Random seed for repeatable output.", "seed", 0, 0, 4_294_967_295, 7)),
                ("slot", enum_p("Material slot to write.", &["albedo", "roughness", "normal"], "albedo", "albedo")),
                ("color_a", vec4_p("First pattern colour as RGBA bytes.", "RGBA bytes", [0.0, 0.0, 0.0, 255.0], 0.0, 255.0, [30.0, 30.0, 30.0, 255.0])),
                ("color_b", vec4_p("Second pattern colour as RGBA bytes.", "RGBA bytes", [255.0, 255.0, 255.0, 255.0], 0.0, 255.0, [220.0, 220.0, 220.0, 255.0])),
            ], &[], json!({"name": "Cube", "pattern": "checkerboard", "size": 64, "slot": "albedo"}),
        ),
        tool(
            "view_screenshot", "Capture the viewport",
            "Capture a PNG viewport screenshot from a Blender-style numpad view (front, back, right, left, top, bottom, three_quarter) or the current view. Blender equivalent: a viewport screenshot or bpy.ops.render.opengl. Use to visually verify a model. Returns an image content block plus view metadata.",
            true, false, true,
            params![
                ("view", enum_p("Numpad view name.", &["current", "front", "numpad1", "back", "numpad3", "right", "left", "top", "numpad7", "bottom", "three_quarter", "user"], "current", "numpad1")),
                ("width", int_p("Image width.", "pixels", 512, 64, 2048, 256)),
                ("height", int_p("Image height; defaults to width.", "pixels", 512, 64, 2048, 256)),
                ("camera_target", vec3_p("Look-at point in Blender space.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [0.0, 0.0, 0.0])),
                ("target", vec3_p("Alias of camera_target.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [0.0, 0.0, 0.0])),
                ("camera_position", vec3_p("Camera eye in Blender space.", "metres", [4.0, -6.0, 3.0], -10000.0, 10000.0, [4.0, -6.0, 3.0])),
                ("distance", number_p("Orbit distance when no eye is given.", "metres", 8.0, 0.5, 500.0, 8.0)),
                ("yaw", number_p("Explicit renderer yaw override.", "radians", 0.0, -6.283185, 6.283185, 0.0)),
                ("pitch", number_p("Explicit renderer pitch override.", "radians", 0.0, -1.5, 1.5, 0.0)),
            ], &[], json!({"view": "numpad1", "width": 256, "height": 256}),
        ),
        tool(
            "rig_create", "Create an armature",
            "Create an empty armature object for skinning. Blender equivalent: bpy.ops.object.armature_add. Use before adding bones and binding a mesh. Returns the new armature id and bone list.",
            false, false, false,
            params![
                ("name", text_p("Name for the new armature.", None, "Armature")),
                ("location", vec3_p("Armature origin in Blender space.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [0.0, 0.0, 0.0])),
            ], &[], json!({"name": "Armature"}),
        ),
        tool(
            "rig_add_bone", "Add a bone",
            "Add a bone with a Blender-space head and tail, optionally parented to an existing bone. Blender equivalent: edit-bone creation via bpy.ops.armature.bone_primitive_add. Use to build a skeleton. Returns the bone index and armature summary.",
            false, false, false,
            params![
                ("armature_id", id_p()),
                ("armature", text_p("Armature name, alternative to armature_id.", None, "Armature")),
                ("id", id_p()),
                ("bone", text_p("Name for the new bone.", None, "Spine")),
                ("bone_name", text_p("Alias of bone.", None, "Spine")),
                ("parent", text_p("Parent bone name, if any.", None, "Root")),
                ("parent_index", int_p("Parent bone index, alternative to parent.", "indices", 0, 0, 1000, 0)),
                ("head", vec3_p("Bone head in Blender space.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [0.0, 0.0, 0.0])),
                ("tail", vec3_p("Bone tail in Blender space.", "metres", [0.0, 0.0, 1.0], -10000.0, 10000.0, [0.0, 0.0, 1.0])),
            ], &[], json!({"armature": "Armature", "bone": "Spine", "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.0, 1.0]}),
        ),
        tool(
            "rig_bind", "Bind a mesh to an armature",
            "Bind a mesh to an armature using distance-envelope automatic weights with at most four bones per vertex. Blender equivalent: bpy.ops.object.parent_set(type='ARMATURE_AUTO'). Use after creating the skeleton. Returns the number of bound vertices.",
            false, false, false,
            params![
                ("mesh_id", id_p()),
                ("mesh", text_p("Mesh name, alternative to mesh_id.", None, "Cube")),
                ("armature_id", id_p()),
                ("armature", text_p("Armature name.", None, "Armature")),
                ("max_weights", int_p("Maximum bones influencing each vertex.", "bones", 4, 1, 4, 4)),
            ], &[], json!({"mesh": "Cube", "armature": "Armature", "max_weights": 4}),
        ),
        tool(
            "rig_pose", "Pose or reset bones",
            "Rotate or move a bone by name or index, or reset every bone to its rest pose. Blender equivalent: bone transforms in Pose Mode and bpy.ops.pose.armature_apply. Use to animate or inspect deformation. Returns the armature bone summary.",
            false, false, false,
            params![
                ("armature_id", id_p()),
                ("armature", text_p("Armature name, alternative to armature_id.", None, "Armature")),
                ("id", id_p()),
                ("bone", text_p("Bone name to pose.", None, "Spine")),
                ("bone_index", int_p("Bone index, alternative to bone.", "indices", 0, 0, 1000, 0)),
                ("rotation_euler", vec3_p("XYZ Euler rotation in Blender space.", "radians", [0.0, 0.0, 0.0], -6.283185, 6.283185, [0.0, 0.0, 0.3])),
                ("rotation_quaternion", vec4_p("Quaternion alternative to rotation_euler.", "unit quaternion", [0.0, 0.0, 0.0, 1.0], -1.0, 1.0, [0.0, 0.0, 0.0, 1.0])),
                ("location", vec3_p("Bone-local translation.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [0.0, 0.0, 0.0])),
                ("reset", bool_p("Reset all bones instead of posing one.", false, false)),
            ], &[], json!({"armature": "Armature", "bone": "Spine", "rotation_euler": [0.0, 0.0, 0.3]}),
        ),
        tool(
            "scene_get_polycount", "Read polygon counts",
            "Report vertex, edge, face and triangle totals for every mesh object. Blender equivalent: counting bpy.data.meshes polygons and loops. Use before export or to check modeling progress. Returns aggregate totals and a per-object breakdown.",
            true, false, true, params![], &[], json!({}),
        ),
        tool(
            "scene_get_materials", "List materials",
            "List each mesh object's PBR material values and texture slots. Blender equivalent: bpy.data.materials and Principled BSDF inputs. Use to verify material assignments before rendering or export. Returns one summary per mesh object.",
            true, false, true, params![], &[], json!({}),
        ),
        tool(
            "scene_export", "Export the scene",
            "Write the evaluated scene to glTF 2.0 (.gltf/.glb), OBJ+MTL or ASCII FBX on disk. Blender equivalent: bpy.ops.export_scene.gltf / export_scene.obj / export_scene.fbx. Use to hand a finished model to another application. Returns the path, format, byte count and object/triangle totals.",
            false, false, true,
            params![
                ("path", text_p("Destination file path; the extension selects the format when format is omitted.", None, "C:/models/forge_scene.glb")),
                ("format", enum_p("Export format; an empty value uses the file extension.", &["", "gltf", "glb", "obj", "fbx"], "", "glb")),
            ], &["path"], json!({"path": "forge_export_example.glb", "format": "glb"}),
        ),
        tool(
            "asset_search", "Search assets",
            "Search Poly Haven's public CC0 library (models, textures, HDRIs) or a local directory of models/textures. Blender equivalent: the asset-browser search used by third-party Blender MCP servers. Use to find props, materials or environments before importing. Returns ranked results with ids, URLs, thumbnails and licence, or local file paths.",
            true, false, true,
            params![
                ("source", enum_p("Asset library to search.", &["polyhaven", "local"], "polyhaven", "local")),
                ("query", text_p("Case-insensitive text match on name, id, tags and description.", None, "chair")),
                ("asset_type", enum_p("Poly Haven asset type.", &["all", "models", "textures", "hdris"], "models", "models")),
                ("category", text_p("Poly Haven category filter.", None, "furniture")),
                ("path", text_p("Directory to scan when source=\"local\".", Some("assets"), "assets")),
                ("limit", int_p("Maximum number of results.", "assets", 20, 1, 100, 5)),
            ], &[], json!({"source": "local", "path": "assets", "limit": 5}),
        ),
        tool(
            "asset_import", "Import an asset",
            "Import a local .obj/.gltf/.glb file or a Poly Haven model into the scene as editable BMesh objects. Blender equivalent: bpy.ops.import_scene.obj / gltf and an asset-library import. Use after asset_search to add geometry you did not model yourself. Returns new object ids, vertex/face counts and attribution warnings.",
            false, false, false,
            params![
                ("source", enum_p("Where the asset comes from.", &["local", "polyhaven"], "local", "local")),
                ("path", text_p("Local asset file path.", None, "assets/example_quad.obj")),
                ("id", text_p("Poly Haven asset id from asset_search.", None, "ArmChair_01")),
                ("resolution", enum_p("Poly Haven texture/LOD resolution.", &["1k", "2k", "4k"], "1k", "1k")),
                ("name", text_p("Optional name for the imported object.", None, "Prop")),
                ("location", vec3_p("Blender-space position for the imported object.", "metres", [0.0, 0.0, 0.0], -10000.0, 10000.0, [0.0, 0.0, 0.0])),
                ("target_size", number_p("Scale the largest bounding-box dimension to this size; 0 keeps original scale.", "metres", 0.0, 0.0, 10000.0, 2.0)),
            ], &[], json!({"source": "local", "path": "assets/example_quad.obj"}),
        ),
        tool(
            "execute_forge_code", "Run a Forge script",
            "Run a small typed script: one Forge tool call per line, with optional `let name = tool({...})` bindings and `$name.field` references. Blender equivalent: execute_blender_code in third-party Blender MCP servers, but Forge has no Python runtime. Use when a task needs more control than run_operations. Returns each step's summary, bound variables and the final mesh.",
            false, false, false,
            params![
                ("code", json!({"type": "string", "description": "Script text. Unit: tool calls. Default: required. Range: 1..100 lines. Example: object_create({\"primitive\":\"cube\"}).", "examples": ["let made = object_create({\"primitive\":\"cube\"})\nmesh_get_topology({\"name\":\"$made.object.name\"})"]})),
            ], &["code"],
            json!({"code": "object_create({\"primitive\":\"cube\",\"name\":\"Cube\"})\nmesh_get_topology({\"name\":\"Cube\"})"}),
        ),
        tool(
            "run_operations", "Run an atomic batch",
            "Run several tools in order as a single atomic operation and one undo step. Blender equivalent: a Python bpy script wrapped in one undo push. Use for repeatable multi-step modeling. Returns each step's summary and the final mesh.",
            false, false, false,
            params![
                ("operations", json!({"type": "array", "description": "Array of {tool, arguments} objects; tool must not be run_operations. Unit: tool calls. Default: required. Range: 1..100. Example: [{\"tool\":\"object_get_info\",\"arguments\":{\"name\":\"Cube\"}}].", "items": {"type": "object", "properties": {"tool": {"type": "string"}, "arguments": {"type": "object"}}, "required": ["tool"], "additionalProperties": false}, "minItems": 1, "maxItems": 100, "examples": [[{"tool": "object_get_info", "arguments": {"name": "Cube"}}]]})),
            ], &["operations"],
            json!({"operations": [{"tool": "object_get_info", "arguments": {"name": "Cube"}}]}),
        ),
    ]
}

fn resource_definitions() -> Vec<Value> {
    vec![json!({
        "uri": "forge://guide/modeling",
        "name": "Forge modeling guide",
        "description": "Short Blender-style modeling loop, selection methods and operator equivalents.",
        "mimeType": "text/markdown",
    })]
}

async fn call_tool(params: Value, tx: &CommandSender) -> Result<Value, (i64, String)> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| (-32602, "tools/call requires a 'name' field".to_string()))?
        .to_string();

    let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
    if !arguments.is_object() {
        return Err((-32602, "tool arguments must be an object".into()));
    }

    let definitions = tool_definitions();
    let known: Vec<&str> = definitions
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    let legacy = ["view_screenshot", "get_viewport_screenshot", "render_viewport_snapshot"];
    if !known.contains(&name.as_str())
        && !crate::api::ALIASES.contains(&name.as_str())
        && !legacy.contains(&name.as_str())
    {
        return Ok(tool_error(&format!(
            "Unknown tool \"{name}\". Call tools/list for the advertised tools, or check docs/DEVIATIONS.md for Blender MCP compatibility aliases."
        )));
    }

    let cmd_id = NEXT_COMMAND_ID.fetch_add(1, Ordering::Relaxed);
    let (reply_tx, reply_rx) = oneshot::channel();
    let command = AppCommand {
        id: cmd_id,
        method: name.clone(),
        params: arguments,
        reply: reply_tx,
    };

    if tx.send(command).is_err() {
        return Ok(tool_error("Render thread is not available (application closed?); restart Forge and call scene_get_info."));
    }

    match reply_rx.await {
        Ok(Ok(value)) => {
            if value.get("content").is_some() {
                Ok(value)
            } else {
                let summary = value
                    .get("summary")
                    .and_then(Value::as_str)
                    .unwrap_or("Tool completed.");
                Ok(json!({
                    "content": [{ "type": "text", "text": format!("{summary}\n{}", serialize_text(&value)) }],
                    "structuredContent": value,
                    "isError": false
                }))
            }
        }
        Ok(Err(message)) => Ok(tool_error(&message)),
        Err(_) => Ok(tool_error("Render thread dropped the request; call scene_get_info to check the connection.")),
    }
}

fn tool_error(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true
    })
}

fn serialize_text(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc::channel;
    use crate::scene::{History, Scene};

    fn tx() -> CommandSender {
        channel().0
    }

    #[tokio::test]
    async fn initialize_negotiates_supported_version() {
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#;
        let response = dispatch(raw, &tx()).await.unwrap();
        assert_eq!(response["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(response["result"]["serverInfo"]["name"], "forge-mcp");
        assert_eq!(response["result"]["capabilities"]["tools"]["listChanged"], false);
        assert_eq!(response["result"]["capabilities"]["resources"]["listChanged"], false);
    }

    #[tokio::test]
    async fn tools_list_advertises_grouped_tools() {
        let response = dispatch(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, &tx())
            .await
            .unwrap();
        let tools = response["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names.len(), 41, "expected 41 tools, got {names:?}");
        let mut unique = names.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), names.len(), "duplicate tools: {names:?}");
        for name in [
            "scene_get_info", "object_create", "mesh_extrude_region", "modifier_add",
            "material_set", "view_screenshot", "rig_create", "run_operations",
        ] {
            assert!(names.contains(&name), "missing tool {name}");
        }
        for tool in tools {
            let name = tool["name"].as_str().unwrap();
            let description = tool["description"].as_str().unwrap();
            let sentences: Vec<&str> = description.split(". ").filter(|s| !s.is_empty()).collect();
            assert!(sentences.len() <= 4, "{name} has {} sentences", sentences.len());
            assert!(description.contains("Blender equivalent"), "{name} lacks a Blender equivalent");
            assert!(tool["title"].is_string(), "{name} lacks a title");
            assert!(tool["annotations"]["readOnlyHint"].is_boolean(), "{name} lacks annotations");
            assert!(tool["outputSchema"]["properties"]["summary"].is_object(), "{name} lacks outputSchema");
            let schema = &tool["inputSchema"];
            assert_eq!(schema["type"], "object", "{name} schema");
            let properties = schema["properties"].as_object().unwrap();
            for required in schema["required"].as_array().unwrap() {
                assert!(properties.contains_key(required.as_str().unwrap()), "{name} required missing from properties");
            }
            for (key, prop) in properties {
                let text = prop["description"].as_str().unwrap_or_default();
                assert!(text.contains("Example:"), "{name}.{key} lacks an example");
                assert!(prop["type"].is_string(), "{name}.{key} lacks a type");
            }
            assert!(tool["example"].is_object(), "{name} lacks an example input");
        }
    }

    #[tokio::test]
    async fn resources_list_includes_modeling_guide() {
        let response = dispatch(r#"{"jsonrpc":"2.0","id":4,"method":"resources/list"}"#, &tx())
            .await
            .unwrap();
        let resources = response["result"]["resources"].as_array().unwrap();
        assert_eq!(resources[0]["uri"], "forge://guide/modeling");
        let response = dispatch(
            r#"{"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"forge://guide/modeling"}}"#,
            &tx(),
        )
        .await
        .unwrap();
        let text = response["result"]["contents"][0]["text"].as_str().unwrap();
        assert!(text.lines().count() < 40);
    }

    #[tokio::test]
    async fn notifications_get_no_response() {
        let response = dispatch(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            &tx(),
        )
        .await;
        assert!(response.is_none());
    }

    #[tokio::test]
    async fn unknown_method_returns_standard_error() {
        let response = dispatch(r#"{"jsonrpc":"2.0","id":3,"method":"nope"}"#, &tx())
            .await
            .unwrap();
        assert_eq!(response["error"]["code"], -32601);
    }

    fn setup(tool: &str, scene: &mut Scene, history: &mut History) {
        let texture_limit = 4096;
        let _ = crate::api::dispatch(scene, history, texture_limit, "object_create", &json!({"primitive": "cube", "name": "Cube"}));
        let select_faces = |scene: &mut Scene, history: &mut History| {
            let _ = crate::api::dispatch(scene, history, texture_limit, "mesh_select", &json!({"name": "Cube", "mode": "face", "by": "all"}));
        };
        match tool {
            "mesh_extrude_region" | "mesh_inset" => {
                let _ = crate::api::dispatch(scene, history, texture_limit, "mesh_select", &json!({"name": "Cube", "mode": "face", "by": "none"}));
                let _ = crate::api::dispatch(scene, history, texture_limit, "mesh_select", &json!({"name": "Cube", "mode": "face", "by": "index", "indices": [0]}));
            }
            "mesh_dissolve" | "mesh_delete" | "mesh_subdivide" | "mesh_normals" | "mesh_shade" => select_faces(scene, history),
            "mesh_bevel" => {
                let _ = crate::api::dispatch(scene, history, texture_limit, "mesh_select", &json!({"name": "Cube", "mode": "edge", "by": "all"}));
            }
            "mesh_bridge_edge_loops" | "mesh_fill" => {
                let _ = crate::api::dispatch(scene, history, texture_limit, "mesh_select", &json!({"name": "Cube", "mode": "face", "by": "none"}));
                let _ = crate::api::dispatch(scene, history, texture_limit, "mesh_select", &json!({"name": "Cube", "mode": "face", "by": "index", "indices": [0, 1]}));
                let _ = crate::api::dispatch(scene, history, texture_limit, "mesh_delete", &json!({"name": "Cube", "mode": "faces"}));
                let _ = crate::api::dispatch(scene, history, texture_limit, "mesh_select", &json!({"name": "Cube", "mode": "edge", "by": "boundary"}));
            }
            "modifier_remove" | "modifier_apply" => {
                let _ = crate::api::dispatch(scene, history, texture_limit, "modifier_add", &json!({"name": "Cube", "type": "mirror"}));
            }
            "rig_add_bone" | "rig_bind" | "rig_pose" => {
                let _ = crate::api::dispatch(scene, history, texture_limit, "rig_create", &json!({"name": "Armature"}));
                let _ = crate::api::dispatch(scene, history, texture_limit, "rig_add_bone", &json!({"armature": "Armature", "bone": "Spine", "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.0, 1.0]}));
                select_faces(scene, history);
            }
            _ => {}
        }
    }

    #[test]
    fn every_tool_example_runs() {
        for tool in tool_definitions() {
            let name = tool["name"].as_str().unwrap();
            if name == "view_screenshot" {
                continue; // Needs a GPU frame; exercised by the app, not unit tests.
            }
            let mut scene = Scene::new();
            let mut history = History::default();
            setup(name, &mut scene, &mut history);
            let arguments = tool["example"].clone();
            let result = crate::api::dispatch(
                &mut scene,
                &mut history,
                4096,
                name,
                &arguments,
            );
            assert!(result.is_ok(), "{name} example failed: {:?}", result.err());
            let value = result.unwrap();
            assert_eq!(value["ok"], true, "{name} example did not return ok: {value}");
            if name == "scene_export" {
                let _ = std::fs::remove_file("forge_export_example.glb");
            }
        }
    }

    #[test]
    fn forge_code_script_runs_and_rolls_back() {
        let mut scene = Scene::new();
        let mut history = History::default();
        let before = scene.nodes.len();
        let code = "let made = object_create({\"primitive\":\"cube\",\"name\":\"Cube\"})\nmesh_select({\"name\":\"$made.object.name\",\"mode\":\"face\",\"by\":\"all\"})\nmesh_get_topology({\"name\":\"$made.object.name\"})";
        let result = crate::api::dispatch(&mut scene, &mut history, 4096, "execute_forge_code", &json!({"code": code})).unwrap();
        assert_eq!(result["ok"], true, "{result}");
        assert_eq!(result["results"].as_array().unwrap().len(), 3);
        assert!(result["variables"]["made"]["object"]["name"].is_string());

        let mut scene = Scene::new();
        let mut history = History::default();
        let bad = "object_create({\"primitive\":\"cube\"})\nobject_get_info({\"name\":\"DoesNotExist\"})";
        let error = crate::api::dispatch(&mut scene, &mut history, 4096, "execute_forge_code", &json!({"code": bad}));
        assert!(error.is_err());
        assert_eq!(scene.nodes.len(), before);
    }

    #[test]
    fn blender_mcp_compatibility_aliases_work() {
        let mut scene = Scene::new();
        let mut history = History::default();
        let cases: Vec<(&str, Value)> = vec![
            ("get_scene_info", json!({})),
            ("create_object", json!({"type": "cube", "object_name": "Cube"})),
            ("get_object_info", json!({"object_name": "Cube"})),
            ("get_polycount", json!({})),
            ("get_materials", json!({})),
            ("set_material", json!({"object_name": "Cube", "color": [0.9, 0.1, 0.1, 1.0]})),
            ("get_modeling_guide", json!({})),
        ];
        for (tool, arguments) in cases {
            let result = crate::api::dispatch(&mut scene, &mut history, 4096, tool, &arguments);
            assert!(result.is_ok(), "{tool} alias failed: {:?}", result.err());
            assert_eq!(result.unwrap()["ok"], true, "{tool} alias did not return ok");
        }
        let error = crate::api::dispatch(&mut scene, &mut history, 4096, "save_blend_file", &json!({}));
        assert!(error.unwrap_err().contains("scene_export"));
    }
}
