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
- `view_draw` debounces camera changes (`VIEWPORT_DELAY = 0.2`), dispatches
  `_ViewportJob` on a background daemon thread, and polls from a main-thread
  timer so background threads never touch a freed `RenderEngine`.

## Color Management

- Blender material colors are scene-linear; `strokes.py` converts them to sRGB
  for `Stroke.m_Color` and mesh vertex colors.
- Open Brush renders in sRGB into `rgba8unorm`. `renderer.py` converts output
  back to scene-linear premultiplied RGBA (un-premultiplying before transfer
  when `film_transparent` is enabled).

## Limits

- `QuadStripBrush` uses a fixed 1000-quad `MasterBrush` scratch buffer, so
  polylines longer than `MAX_CHUNK_PTS = 250` are split into overlapping chunks.
- `Brush/Special/Intersection` (Unity geometry shader) resolves to
  `Fallback.wgsl`.
- No cast shadows, volumes, or motion blur.
