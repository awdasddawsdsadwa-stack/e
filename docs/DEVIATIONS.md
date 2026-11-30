# Deviations from Blender

Forge follows Blender's data model and operator names at the MCP boundary, but it is not a
complete Blender port. This file lists every known, tested difference. Unlisted Blender
behaviour has not been verified and should not be assumed to match.

## Data model

- Mesh topology is stored as vertices, edges, loop corners and n-gon faces. The triangle
  buffer (`MeshData`) is a derived render cache, not the editable mesh.
- `to_render_mesh()` fans convex faces and ear-clips concave faces. Non-planar n-gons are
  triangulated in loop order; Blender's own triangulation heuristics are not reproduced.
- Per-face smooth and material index, per-edge sharp and seam, and per-loop UV are stored.
  There are no vertex groups or custom split normals beyond corner normals derived from the
  smooth/sharp flags.
- Flat shading is the default; enabling smooth shading uses corner normals with a 30-degree
  auto-smooth angle. There is no Blender-style "weighted normal" modifier.
- `validate()` reports manifoldness, degenerate faces, boundary edges and Euler
  characteristic for closed orientable surfaces. It does not detect every Blender
  non-manifold case (e.g. self-intersections).

## Operators

- **Bevel** supports all selected edges (full-mesh edge bevel) and all selected vertices.
  Partial edge selections are rejected with an actionable error instead of beveling a
  subset. `segments > 1` and `profile != 0.5` are accepted and reported as warnings but
  produce a single circular chamfer segment. `angle_limit_deg` is recorded but not applied.
- **Inset** insets the boundary of the selected region as a whole. Per-face `use_boundary`
  control and interpolation of concave corners are not implemented; `use_even_offset` is
  approximated for quads.
- **Loop cut** walks a closed ring of quads and inserts a specified number of cuts. It does
  not support slide, multiple independent rings in one call, or rings through n-gons.
- **Subdivide** splits selected faces with `number_cuts`; Blender's fractal, smooth and
  grid-fill options are not exposed.
- **Dissolve** faces requires at least two adjacent selected faces; boundary-only
  dissolves may leave loose vertices that can be removed with `mesh_remove_doubles` or
  `mesh_delete`.
- **Normals**: `make_consistent` orients each connected component by adjacency and makes
  closed components positive-volume. There is no selection-limited recalc outside/inside
  distinction, and no normals transfer.
- **Bridge/fill** require closed selected edge loops of equal length (bridge) and at least
  three edges per loop (fill). Loop direction is chosen automatically by minimal distance;
  there is no twist or slide control.
- **Mark sharp/seam** is available through `mesh_shade` with `sharp`/`seam` parameters
  rather than a separate tool, to keep the advertised tool surface at 35.

## Modifiers and skinning

- The modifier stack (Mirror, Array, Solidify, Bevel, Subdivision Surface) is evaluated for
  display, bounds and export only. Modeling tools always edit the base mesh;
  `mesh_get_topology` reports base topology unless you call `modifier_apply`.
- Subdivision Surface is Catmull-Clark and works on quads and n-gons; vertex/edge creases
  are not stored, and `levels` is clamped to 1..6.
- Mirror's `use_clip` is accepted for schema compatibility but has no visible effect.
  Array's `use_relative_offset` is approximated with the supplied offset vector.
- Skinning is applied only when the evaluated vertex count matches the count recorded at
  bind time. Changing topology after binding (including applying modifiers) invalidates
  the binding and leaves the mesh unskinned.
- Auto weights are distance-envelope weights with at most four bones per vertex; Blender's
  heat-weight solver is not used.

## Tools and conventions

- All tool arguments and outputs use Blender conventions: Z-up, right-handed, metres,
  radians and XYZ Euler. The renderer stays Y-up internally; `src/convention.rs` is the
  only conversion point. Camera views use numpad names and are mapped to renderer orbit
  angles.
- `scene_clear` removes meshes, empties and armatures but keeps camera and lights.
  `object_delete` with `all: true` removes everything.
- The 35 advertised tools use `scene_`, `object_`, `mesh_`, `modifier_`, `material_`,
  `view_` and `rig_` prefixes. Older in-process command names still exist for internal
  compatibility but are not advertised by `tools/list`.
- `run_operations` is atomic: any failing step restores the whole scene snapshot and
  produces a single undo step.
- `view_screenshot` is served on the render thread because it needs a GPU frame capture.
  It returns an image content block and cannot be nested inside `run_operations`.
- Procedural textures are clamped to 1024x1024 or the driver's reported maximum before
  GPU upload, as required by the OpenGL 3.3 target.
- glTF conversion lives in `bmesh.rs` for import/export in code; no MCP tool exposes it.

## Export

- `scene_export` writes glTF 2.0 (`.gltf` with an embedded base64 buffer, or binary `.glb`),
  OBJ+MTL and ASCII FBX. The evaluated mesh (modifier stack applied) is exported as
  triangles, with node translation/rotation/scale.
- glTF and OBJ use Y-up (the glTF and Blender-OBJ default); FBX uses Blender's Z-up.
- glTF exports PBR factors only — material textures are not written as image files. OBJ
  writes a companion `.mtl` with colours and shininess; texture maps are not referenced.
- ASCII FBX is structurally written (geometry, normals, UVs, model transforms, connections)
  but **Blender import has not been verified** in this build. Use glTF/GLB when fidelity
  matters.
- Forge cannot write `.blend` files; `save_blend_file` returns an actionable error pointing
  at `scene_export`.

## Blender MCP compatibility

- Older Blender-MCP names are accepted over `tools/call` as aliases and translated to the
  canonical tools: `get_scene_info`, `get_object_info`, `create_object`, `modify_object`,
  `delete_object`, `select_object`, `set_material`, `apply_material`,
  `generate_procedural_texture`, `get_modeling_guide`, `get_polycount`, `get_materials`,
  `get_mesh_topology`, `transform_object`, `set_dimensions`, `undo`, plus the screenshot
  aliases `get_viewport_screenshot` and `render_viewport_snapshot`. Aliases are not
  advertised by `tools/list`, so no duplicate tools exist.
- Current Blender-MCP's `execute_blender_code` is partially covered by `execute_forge_code`.
  Forge has no Python/bpy runtime: the tool runs a small typed language of Forge tool calls
  (`tool({...})` per line, `let` bindings and `$var.path` references) as one atomic undo step.
  It cannot run arbitrary Python, import Blender modules or define functions/loops.
- `search_assets` and `import_asset` are covered by `asset_search` (`polyhaven` — public CC0
  API, no key — or `local`) and `asset_import` (`.obj`, `.gltf`, `.glb`, Poly Haven models).
  Live Poly Haven calls require network access and are not exercised by CI; parsing,
  local search and local import are unit-tested. Imported assets are geometry only: textures
  and PBR maps are not downloaded or wired into materials, and node transforms in glTF are
  ignored. `Sketchfab` and `Poly Pizza` sources require API keys and are not implemented.
- `look` is partially covered by `view_screenshot`: one numpad/current view per call, with
  Lit/Unlit/Wireframe shading controlled in the UI. There is no auto-framed multi-view
  sheet, X-ray mode, animation strip, or image-file viewer tool.
- Cloud-backed generators (Meshy, Tripo, Hyper3D, Hunyuan3D, World Labs, Nano Banana,
  MiniMax H3), `generate_3d`, `generate_image`, `generate_video`, Sketchfab/Poly Pizza asset
  sources, `get_addon_status`, telemetry toggles and trajectory feedback are **not
  implemented** — they require external accounts, network services or Blender internals that
  do not apply to Forge. Poly Haven search/import is the one public, key-free library wired up.
- `redo` is not supported; undo is one-directional.

## Not implemented

- UV unwrapping, painting, sculpting, boolean modifiers, shape keys, constraints,
  simulation, Grease Pencil, node materials and Blender's Python API.
- No object duplication, light creation, or scene collection management is advertised.
