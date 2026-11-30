# Forge modeling guide

Blender conventions at the tool boundary: Z up, metres, radians, XYZ Euler.
Meshes store vertices, edges, loop corners and n-gon faces; triangles are a render cache.
All positions in tool arguments and `mesh_get_topology` are Blender `[x, y, z]`.

## Modeling loop
1. `scene_get_info` — ids, selection, units.
2. `object_create` or `mesh_create_from_faces` — start from a Blender-sized primitive.
3. `mesh_select` — choose elements **by meaning**.
4. `mesh_extrude_region` / `mesh_inset` / `mesh_bevel` / `mesh_loopcut` — edit topology.
5. `mesh_get_topology` — verify faces, edges, Euler characteristic.
6. `modifier_add` — non-destructive Mirror, Array, Solidify, Bevel or Subsurf.
7. `view_screenshot` — verify visually; `scene_undo` steps back one operation.
8. `scene_export` — write glTF/GLB, OBJ+MTL or FBX; `scene_get_polycount` verifies the counts.

## Selection
`mesh_select` takes `mode` = vertex|edge|face and `by` = all|none|index|linked|loop|material|facing|boundary|sharp|non_manifold|box.
Examples: `by:"facing", direction:[0,0,1]` selects upward faces; `by:"index", indices:[0,3]` selects exact elements; `by:"linked", seed:0` selects an island.

## Blender equivalents
`mesh_extrude_region` → extrude_region_move; `mesh_inset` → inset; `mesh_bevel` → bevel; `mesh_loopcut` → loopcut_slide; `mesh_subdivide` → subdivide.
`mesh_remove_doubles` → remove_doubles; `mesh_dissolve` → dissolve_*; `mesh_delete` → delete; `mesh_bridge_edge_loops` / `mesh_fill` → bridge_edge_loops / fill.
`mesh_normals` → flip_normals / normals_make_consistent; `mesh_shade` → shade_smooth / shade_flat / mark_sharp / mark_seam; modifiers → object modifier stack.

## Rules
- Operators act on the selection; select first. Bevel all edges for a full chamfer (partial selection is a documented deviation).
- Loop cuts need a closed quad ring. A quad stays one face through extrude and inset.
- Modifiers affect display/export only; operators edit the base mesh.
- `run_operations` makes a multi-step edit one undo step and rolls back on failure. Flat shading is the default; `mesh_shade` with `smooth:true` enables 30-degree auto-smooth.
