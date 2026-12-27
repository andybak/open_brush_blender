# Open Brush Render Engine for Blender

A Blender render engine that renders meshes, curves, and Grease Pencil objects
using the deterministic stroke geometry generator and WGSL shader library from
[open-brush-stroke-gen-py](https://github.com/n1ckfg/open-brush-stroke-gen-py)
via headless `wgpu`.

Tested with Blender 5.3 (targets 4.2+).

## Install

Put this folder (or a symlink to it) in Blender's `scripts/addons` directory as
`open_brush_blender`, and enable **Open Brush Render Engine** in
*Preferences > Add-ons*.

In the add-on's preferences, click **Install GPU Support (wgpu)** to install
`wgpu` into Blender's user `scripts/modules` folder using `--no-deps` (so
Blender's bundled NumPy is not shadowed). Or install manually:

```bash
/Applications/blender-5.3/Blender.app/Contents/Resources/5.3/python/bin/python3.13 \
  -m pip install --no-deps \
  --target "$HOME/Library/Application Support/Blender/5.3/scripts/modules" \
  wgpu cffi pycparser rubicon-objc
```

Then choose **Open Brush** as the Render Engine. Click **Use Standard View
Transform** in the Open Brush panel so AgX/Filmic do not alter brush colors.

## Features

- **Imported .tilt sketches** use the same brush generator for Mesh and
  Grease Pencil with the [Open Brush importer](https://github.com/icosa-foundation/blender-tilt-importer).
  Choose **Open Brush** in the importer's Render Engine menu. Tagged brush
  meshes use their indexed geometry and shader attributes directly, bypassing
  generic mesh contours. Grease Pencil replays recorded pointer data and
  caches view-independent stroke meshes between camera moves.
- **100 vendored stroke-generating brushes** across QuadStrip, Flat, Thick,
  Tube, Spray, MidpointPlusLifetimeSpray, GeniusParticles, Hull, Slice, Square,
  and Tetra families, plus **74 WGSL shaders** (including multi-pass `Toon`,
  `TubeToonInverted`, and `Electricity`).
- **Meshes**: Shade faces with any Open Brush WGSL shader (`Shader`), write
  depth-only occlusion (`Occlude`), or skip (`None`). Generate Open Brush
  strokes along silhouette/boundary/crease/sharp edges (`Contours`), all
  polygon edges (`Edges`), or `None`.
- **Curves & Hair**: Renders Poly, Bezier, and NURBS `CURVE` splines (with
  radius and tilt) and `CURVES` objects as Open Brush strokes.
- **Grease Pencil**: Supports legacy `GPENCIL` (<=4.2) and `GREASEPENCIL` v3
  (4.3+), including strokes, cyclic loops, opacity, and triangulated fills.
- **Stroke direction**: Ribbons face the camera by default. To set the direction
  yourself, give Grease Pencil v3 or `CURVES` points a `stroke_normal` vector
  attribute, for example with *Store Named Attribute* in Geometry Nodes. Useful for
  strokes that lie on a surface, hair, and imported strokes with a recorded
  orientation. An optional `stroke_up` vector sets roll for brushes that use it.
- **Particle spacing**: Grease Pencil imports can store the original canvas scale
  in the per-curve float attribute `open_brush_scale`. This keeps Dots and other
  distance-based brushes spaced correctly even when strokes have the same width.
  Older drawings without the attribute use a scale of one.
- **Baking**: **Bake Open Brush Strokes to Mesh** converts selected Curve and
  Grease Pencil objects to Blender meshes with `Col` color attributes and
  `UVMap`.
- **Passes & Camera**: Supports `Film > Transparent`, render borders,
  `Depth`/`Z` pass (exact linear distance in meters), perspective/orthographic
  cameras, camera shift, supersampling, animated shader time, and the
  rendered 3D viewport.
- **Zero Pillow dependency**: Includes a pure-Python/NumPy PNG decoder
  (`png_loader.py`) so all 86 vendored brush textures load inside Blender.

## Sync Upstream

To refresh the vendored `openbrush/` package and `openbrush/data/`:

```bash
python3 tools/sync_upstream.py --source /path/to/open-brush-stroke-gen-py
```

## Tests

```bash
PYTHONPATH="$HOME/.local/lib/python3.13/site-packages" \
  /Applications/blender-5.3/Blender.app/Contents/MacOS/Blender \
  -b --factory-startup --python-use-system-env --python-exit-code 1 \
  -P tests/test_render.py
```

## License

GPL v3 or later. See [LICENSE.txt](LICENSE.txt).
