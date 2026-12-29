# Open Brush Render Engine for Blender

A Blender render engine that renders meshes, curves, and Grease Pencil objects
using the deterministic stroke geometry generator and WGSL shader library from
[open-brush-stroke-gen-py](https://github.com/n1ckfg/open-brush-stroke-gen-py)
via headless `wgpu`.

Tested with Blender 5.2 on macOS and Blender 5.3 (targets 4.2+).

## Install

To use this with Open Brush sketches, follow the
[Open Brush for Blender guide](https://github.com/icosa-foundation/blender-open-brush#install). It installs this
add-on with everything it needs, including GPU support.

Then choose **Open Brush** as the Render Engine. Click **Use Standard View
Transform** in the Open Brush panel so AgX/Filmic do not alter brush colors.

## Live drawing from Open Brush

For Blender 4.5 or later, enable the [Open Brush add-on](https://github.com/icosa-foundation/blender-open-brush).
It creates live strokes the same way as strokes from `.tilt` files. Enable this add-on too for
**Mesh** geometry or **Open Brush** rendering.

1. Open the 3D Viewport sidebar with **N** and select **Open Brush**.
2. Choose **Geometry** and **Render Engine** independently. **Keep Current**
   respects the scene setting. An explicit choice changes the entire scene
   when the next batch arrives.
3. Choose **Start Listener**, then **Register with Open Brush** while Open Brush
   is running. Finish a stroke and switch to **Rendered** viewport shading.

| Geometry | Open Brush renderer | EEVEE or Cycles |
| --- | --- | --- |
| Grease Pencil | Replays editable strokes with brush shaders | Native Grease Pencil strokes |
| Mesh | Reads indexed brush geometry and shader attributes directly | Uses Blender node materials and motion modifiers |
| Curves | Applies brush shaders along editable paths | Uses beveled poly splines |

For a flat brush that follows the controller's orientation, use Grease Pencil
or Mesh. Curves use Blender's path orientation. Streaming keeps the scene's
lighting and world. Import a sketch first if you want its saved environment.

The **Auto** format requests binary from compatible Open Brush builds
and falls back to legacy text. Binary and full JSON strokes carry the original
seed, pointer size, scale and point times. With legacy text, randomized brushes
and particle spacing can differ from a saved sketch. See the
[format and receiver examples](https://github.com/icosa-foundation/blender-open-brush/blob/main/live_painting/README.md#stroke-format).

## Features

- **Imported .tilt sketches** use the same brush generator for Mesh and
  Grease Pencil with the [Open Brush add-on](https://github.com/icosa-foundation/blender-open-brush).
  Choose **Open Brush** in its Render Engine menu. Tagged brush
  meshes use their indexed geometry and shader attributes directly, bypassing
  generic mesh contours. Grease Pencil replays recorded pointer data and
  caches view-independent stroke meshes between camera moves.
- **105 vendored stroke-generating brushes** across QuadStrip, Flat, Thick,
  Tube, Spray, MidpointPlusLifetimeSpray, GeniusParticles, Hull, Membrane, Slice, Square,
  and Tetra families, plus **75 WGSL shaders** (including multi-pass `Toon`,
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

## Install from source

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

To build packages that include wgpu, run
`python tools/build_extension.py --blender /path/to/blender`. The versions are listed in
[tools/wheels.txt](tools/wheels.txt).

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
