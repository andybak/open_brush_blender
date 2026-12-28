# Architecture

```text
Blender depsgraph (main thread)
   | scene_graph.py     capture meshes, curves, GP, camera, settings -> NumPy
   v
plain SimpleNamespace snapshots (no bpy past this point)
   | strokes.py         extract contours/edges, orient polylines, triangulate GP fills
   |   openbrush/       vendored open-brush-stroke-gen-py + data/
   v
depth_only_items + draw_items (Open Brush DrawItem + MeshData)
   | renderer.py        thread-safe wgpu offscreen renderer (rgba8unorm + depth32float)
   |   png_loader.py    pure-Python/NumPy PNG decoder for Blender without Pillow
   v
scene-linear premultiplied RGBA + optional Depth (meters) -> engine.py
```

| File | Role |
| --- | --- |
| `__init__.py` | Add-on metadata, reload support, `register()` / `unregister()` |
| `engine.py` | `OpenBrushRenderEngine`: `render`, `update_render_passes`, debounced background `view_draw` |
| `scene_graph.py` | Depsgraph capture for meshes, curves, GP (`GPENCIL` & `GREASEPENCIL`), cameras |
| `strokes.py` | Blender→Open Brush conversion, contour/edge chaining, stroke chunking, GP fill ear-clipping, bake helper |
| `renderer.py` | `BlenderRenderer` extending `openbrush.render.Renderer` with resize, depth readback, depth-only occlusion, premultiplied alpha |
| `png_loader.py` | PNG decoder using stdlib `struct`/`zlib` + NumPy (uses Pillow if installed) |
| `properties.py` | Static `BRUSH_ITEMS` / `SHADER_ITEMS` enums, `scene.openbrush`, `material.openbrush` |
| `ui.py` | Preferences, `install_gpu`, `standard_view`, `bake_strokes`, property panels |
| `openbrush/` | Vendored `open-brush-stroke-gen-py` package and `openbrush/data/` assets |
| `tools/sync_upstream.py` | Refreshes `openbrush/` and `openbrush/data/` from upstream checkout |

## Coordinate & Camera Convention

- Blender is right-handed **Z-up, meters**; Open Brush is right-handed **Y-up,
  decimeters** (`scene_scale = 10.0`).
- Pure rotation `R_B2OB = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]` (`det = +1`) maps
  `(x, y, z)_b -> (-x, z, y)_ob` without inverting triangle winding, aligning
  Blender's front camera (`-Y`) with Open Brush's `-Z` shader light direction.
- `view_ob[:3, :3]` stays strictly orthonormal (`R_v @ R_B2OB.T`) while
  `scene_scale` is applied to `view_ob[:3, 3]` and absorbed into `proj_ob`
  (`proj_ob[:, 3] *= s` for perspective, `proj_ob[:, :3] /= s` for ortho).
  This ensures `_common.wgsl`'s `camera_pos_ws()` (which uses `-r3.w` directly)
  reconstructs the exact camera position in Open Brush world space.
- OpenGL clip depth `[-1, 1]` is remapped to WebGPU `[0, 1]` via
  `D_GL2WGPU`. `Depth` pass unprojects WebGPU NDC back to linear Blender meters
  using `proj_wgpu`, with background set to `1e10`.

## Thread Safety & Viewport

- All `bpy` access happens in `scene_graph.py` on the main thread.
- `renderer._lock` serializes all `wgpu` calls across final and viewport
  threads, reusing a single cached `BlenderRenderer` (resized only on size
  changes) so compiled shader modules, textures, pipelines, and draw slots stay
  resident.
- When only the camera moves, `view_draw` renders the existing capture straight
  away on the main thread (`_render_live`). This needs an earlier background
  render of the same capture, which builds the camera-independent strokes. If a
  frame takes longer than `LIVE_FRAME_LIMIT` (0.1 s), camera moves go back to the
  steps below until a background render is quick enough or the scene changes.
- Otherwise `view_draw` debounces changes (`VIEWPORT_DELAY = 0.2`), dispatches
  `_ViewportJob` on a background daemon thread, and polls from a main-thread
  timer so background threads never touch a freed `RenderEngine`. Per-viewport
  state lives in a module-level `_viewports` dict keyed by viewport pointer.
- Optional `viewport_material_preview` drops `'RENDERED'` viewports to
  `'MATERIAL'` on scene edits, timeline frame changes, or slow camera moves
  (deferred via `bpy.app.timers`), uses `depsgraph_update_post`,
  `frame_change_post`, and a monitor timer to debounce and render in the
  background, and restores `'RENDERED'` once the new frame is ready. When
  `gp_blender_rendering` is off, Blender's Grease Pencil preview appears while
  dropped to `'MATERIAL'`, while Open Brush still renders Grease Pencil
  strokes in the background without triggering a redundant re-render on
  restore.
- The viewport keeps its scene capture across camera-only changes.
  `view_update` folds `depsgraph.updates` into a dirty set
  (`scene_graph.collect_updates`), and `capture_scene(cache=, dirty=)` then
  recaptures only instances whose object, data or instancer changed. Material
  and node-tree edits, frame changes, and `use_curves`/Grease Pencil toggles
  recapture everything.
- Camera-independent results (surface meshes, EDGES-mode chains, contour
  adjacency, GP fills) are memoised on the capture records, so they live
  exactly as long as the record they came from.
- `render_scene` caches `resolve_material` results (it re-reads the catalogue
  JSON on every call) and merges items with the same material and transform
  into one buffer and draw. Opaque items merge across the whole frame; blended
  items merge only with identical neighbours, so compositing order is kept. A
  draw slot remembers the meshes it was filled from, and a group with the same
  meshes reuses it without rebuilding or uploading vertices.
- Readback reuses staging buffers and copies color and depth in the same
  submit as the draw; sRGB→linear decoding uses lookup tables.
- Per-viewport Grease Pencil mode (`View3DShading.openbrush.gp_blender_rendering`)
  suppresses Blender's `show_object_viewport_grease_pencil` only while a
  viewport is in `RENDERED` mode under Open Brush (via `msgbus` plus a
  read-only `SpaceView3D` draw-handler fallback), keeping Blender's Grease
  Pencil preview active in Wireframe, Solid, and Material Preview and restoring
  it on mode/engine switches, save (`save_pre`/`save_post`), and add-on
  unregister.
- Grease Pencil vertex groups whose names match an Open Brush stroke brush
  override the brush for vertices in that group (highest weight wins, ties
  broken by earlier vertex-group index). Mixed strokes are split into
  contiguous runs joined at midpoints; unassigned vertices keep the
  material/scene brush. Legacy `GPENCIL` reads weights via
  `stroke.points.weight_get`, while `GREASEPENCIL` v3 uses a transient
  pinned-to-last Geometry Nodes modifier (`.OpenBrush_VG`) that writes the
  winning group index to `__openbrush_vg_brush` and is stripped on `save_pre`,
  engine switch, and add-on unregister.
- `GREASEPENCIL` v3 and `CURVES` points may carry a `stroke_normal` vector
  attribute (and optionally `stroke_up`) giving the direction the ribbon faces.
  A stroke uses it only if every point has a non-zero normal; otherwise it faces
  the camera. Normals are transformed by the inverse transpose, tilt is applied
  on top, and a missing up vector is derived from the stroke direction.

## Color Management

- Blender material colors are scene-linear; `strokes.py` converts them to sRGB
  for `Stroke.m_Color` and mesh vertex colors.
- Open Brush renders in sRGB into `rgba8unorm`. `renderer.py` converts output
  back to scene-linear premultiplied RGBA (un-premultiplying before transfer
  when `film_transparent` is enabled).

## Limits

- `QuadStripBrush` uses a fixed 1000-quad `MasterBrush` scratch buffer, so
  polylines longer than `MAX_CHUNK_PTS = 250` are split into overlapping chunks.
  Upstream copies its lists from a prebuilt template, and tracks vertex
  writes so UV/tangent passes skip unchanged quads (see the upstream
  ARCHITECTURE.md); fixes to `openbrush/` belong upstream, then
  `tools/sync_upstream.py`.
- `Brush/Special/Intersection` (Unity geometry shader) resolves to
  `Fallback.wgsl`.
- No cast shadows, volumes, or motion blur.
