# Forge

A lightweight, ultra-fast, Blender-inspired 3D modeling, texturing, rigging and animation
desktop application written in Rust, with a built-in Model Context Protocol (MCP) server
so AI clients can inspect and edit the scene in real time.

## Driver constraints

This project deliberately targets **OpenGL 3.3 / OpenGL ES 3.0** compatibility:

- Rendering uses the [`three-d`](https://crates.io/crates/three-d) crate (which wraps `glow`).
- UI uses `egui`.
- No Vulkan, no DirectX 12, no WebGPU, no compute shaders.
- Textures are downscaled to a maximum of 1024x1024 before GPU upload.

## Architecture

| Thread | Responsibility |
| --- | --- |
| Main | `three-d` + `egui` event loop, viewport rendering, camera, gizmos, UI panels, animation playback |
| Background (tokio) | MCP server over stdio (JSON-RPC 2.0), dispatching commands to the main thread over channels |

## Building

Every push to every branch (and every pull request) is built and tested by GitHub Actions:
`cargo test --locked` followed by `cargo build --release --locked` on Windows and Linux.
Release binaries are uploaded as downloadable artifacts (see the `Actions` tab). No compile
is considered valid until that workflow passes.

Locally:

```powershell
cargo build --release
```

## Running

```powershell
cargo run --release
```

The GUI opens normally. The MCP server reads JSON-RPC 2.0 messages from **stdin** and writes
responses to **stdout** (one JSON object per line). Therefore stdout is reserved for the
protocol — GUI logs go to stderr.

Example MCP handshake:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"example","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"object_create","arguments":{"primitive":"cube","name":"Cube"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mesh_select","arguments":{"name":"Cube","mode":"face","by":"facing","direction":[0,0,1]}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mesh_extrude_region","arguments":{"name":"Cube","translate":[0,0,1]}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"scene_get_polycount","arguments":{}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"scene_export","arguments":{"path":"forge_scene.glb","format":"glb"}}}
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"asset_search","arguments":{"source":"polyhaven","query":"chair","limit":5}}}
{"jsonrpc":"2.0","id":9,"method":"resources/read","params":{"uri":"forge://guide/modeling"}}
```

### Conventions

At the MCP boundary Forge uses Blender's conventions: **Z up, right-handed, metres,
radians, XYZ Euler**, with face selection by meaning (`mesh_select` with `by:"facing"`,
`by:"linked"`, etc.). The renderer remains Y-up internally; `src/convention.rs` is the
single conversion point. Camera views use numpad names such as `numpad1` (front),
`numpad3` (right) and `numpad7` (top).

### Tool groups (41 tools)

- **Scene (6)**: `scene_get_info`, `scene_undo`, `scene_clear`, `scene_get_polycount`, `scene_get_materials`, `scene_export`
- **Object (5)**: `object_get_info`, `object_create`, `object_modify`, `object_delete`, `object_select`
- **Mesh (16)**: `mesh_create_from_faces`, `mesh_get_topology`, `mesh_select`, `mesh_extrude_region`, `mesh_inset`, `mesh_bevel`, `mesh_loopcut`, `mesh_subdivide`, `mesh_remove_doubles`, `mesh_dissolve`, `mesh_delete`, `mesh_bridge_edge_loops`, `mesh_fill`, `mesh_normals`, `mesh_shade`, `mesh_get_modeling_guide`
- **Modifier (3)**: `modifier_add`, `modifier_remove`, `modifier_apply`
- **Material (2)**: `material_set` (including PNG/JPEG loading via `texture_path`), `material_generate_texture`
- **View (1)**: `view_screenshot`
- **Rig (4)**: `rig_create`, `rig_add_bone`, `rig_bind`, `rig_pose`
- **Batch (1)**: `run_operations`
- **Scripts (1)**: `execute_forge_code`
- **Assets (2)**: `asset_search`, `asset_import`

`asset_search` queries the public Poly Haven CC0 API (no key) or a local directory;
`asset_import` brings local `.obj`/`.gltf`/`.glb` files or a Poly Haven model into the scene
as editable BMesh geometry. `execute_forge_code` runs a small typed script — one tool call per
line, `let name = tool({...})` bindings and `$name.field` references — as one atomic undo step.
It is not Python; `run_operations` remains the simpler batch form.

Older Blender-MCP names (`get_scene_info`, `create_object`, `set_material`, `get_polycount`,
`get_viewport_screenshot`, …) are accepted as compatibility aliases over `tools/call` but are
not advertised, so there are no duplicate tools. See `docs/DEVIATIONS.md`.

Wait — that list is 3+5+16+3+2+1+4+1 = 35? Mesh list count: create_from_faces(1), get_topology(2), select(3), extrude(4), inset(5), bevel(6), loopcut(7), subdivide(8), remove_doubles(9), dissolve(10), delete(11), bridge(12), fill(13), normals(14), shade(15), guide(16). So 16 mesh tools. Total 3+5+16+3+2+1+4+1 = 35. Correct. But header says Mesh (17) — fix to 16.

Every tool exposes a title, annotations, a typed `inputSchema` with units/defaults/ranges/examples,
an `outputSchema`, and a one-line summary in `structuredContent`. Mutating tools return
`{ok, summary, mesh, selection, warnings, next_steps}` with real vertex/edge/face counts.
`run_operations` applies a list of tools as one atomic undo step.

### Export

`scene_export` writes the evaluated mesh (modifiers applied) to `gltf`, `glb`, `obj`+`mtl`
or ASCII `fbx`; the format is inferred from the file extension unless `format` is given.
glTF/GLB and OBJ use the glTF/Blender Y-up convention, FBX uses Blender's Z-up.
glTF/GLB/OBJ output is structurally tested; ASCII FBX import in Blender has not been
verified, and textures are not embedded in OBJ/FBX. `.blend` files cannot be written.

Agents should call `mesh_get_modeling_guide` (or read the `forge://guide/modeling`
resource) first. It documents the selection-first workflow:
`object_create` → `mesh_select` → `mesh_extrude_region` / `mesh_inset` / `mesh_bevel` →
`mesh_get_topology` → `modifier_add` → `view_screenshot`.
Known differences from Blender are listed in `docs/DEVIATIONS.md`.
Each line of stdout is one compact JSON-RPC response; logs go to stderr.

## Releases

Prebuilt Windows and Linux binaries are published at
https://github.com/awdasddawsdsadwa-stack/e/releases (latest: `v0.2.0`).

## Dynamic GPU adaptation

At startup Forge scans the OpenGL version, renderer string and maximum texture size
through glow. It never requests features beyond OpenGL 3.3, but it clamps every texture
upload to the smaller of 1024px and the driver's reported limit, and reports the detected
profile in the top bar. This keeps the UI on the maintained `egui` backend for legacy
drivers rather than switching to an unmaintained WGPU-based GUI crate.

## Roadmap

- **Phase 1** ✅: OpenGL 3.3 window, orbit/pan/zoom camera, grid floor, egui shell, undo/redo, stdio MCP server.
- **Phase 2** ✅: Custom meshes, auto-UV box projection, image/procedural textures, shading modes,
  world bounds + ground readback, Blender-style tools, multi-angle screenshots. Released as `v0.2.0`.
- **Phase A** ✅: BMesh-style polygon topology with quads/n-gons, edges, loops, per-face
  smooth/material flags, per-edge sharp/seam, per-loop UV, validation, glTF conversion and
  Blender-sized primitives.
- **Phase B/C/D** ✅: Blender operators and modifiers, a 35-tool grouped MCP surface with
  structured output, and Blender Z-up/metre/radian conventions at the tool boundary.
- **Current**: Documentation of verified deviations (`docs/DEVIATIONS.md`) and CI-gated
  maintenance. Known limitations are listed there rather than claimed as Blender parity.
- **Future**: UV unwrapping, boolean modifiers, shape keys, heat-weight skinning, glTF MCP
  tools and a one-directional undo/redo pair.
