"""Comprehensive headless Blender tests for Open Brush Render Engine.

    PYTHONPATH=/Users/nick/.local/lib/python3.13/site-packages \\
      /Applications/blender-5.3/Blender.app/Contents/MacOS/Blender \\
      -b --factory-startup --python-use-system-env --python-exit-code 1 \\
      -P tests/test_render.py
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as T  # noqa: E402

addon = T.load_addon()
TMP = tempfile.mkdtemp(prefix="openbrush_blender_")
GPU = addon.renderer.has_wgpu()
print("wgpu available:", GPU, "| brushes:", len(addon.properties.BRUSH_ITEMS), "| shaders:", len(addon.properties.SHADER_ITEMS))


def small(**settings):
    sc = T.build(320, 180)
    st = sc.openbrush
    for k, v in settings.items():
        setattr(st, k, v)
    return sc


def render(name="out", fmt='OPEN_EXR', depth='32', **kw):
    sc = bpy.context.scene
    s = sc.render.image_settings
    s.file_format = fmt
    s.color_mode = 'RGBA'
    s.color_depth = depth
    sc.render.filepath = os.path.join(TMP, name)
    bpy.ops.render.render(write_still=True, **kw)
    path = sc.render.filepath + sc.render.file_extension
    return load(path)


def load(path: str) -> np.ndarray:
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)


def bg_color() -> np.ndarray:
    return np.array(bpy.context.scene.openbrush.background_color, dtype=np.float32)


def empty_scene(width=256, height=160, location=(0.0, -5.0, 0.0), rotation=(math.pi / 2, 0.0, 0.0)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, "openbrush"):
        T.load_addon()
    sc = bpy.context.scene
    bpy.ops.object.camera_add(location=location, rotation=rotation)
    sc.camera = bpy.context.active_object
    sc.camera.data.lens = 35
    sc.render.engine = 'OPENBRUSH'
    sc.render.resolution_x = width
    sc.render.resolution_y = height
    sc.render.resolution_percentage = 100
    sc.openbrush.background_color = (0.0, 0.0, 0.0)
    bpy.ops.openbrush.standard_view()
    return sc


@unittest.skipUnless(GPU, "requires wgpu")
class RenderEngineTest(unittest.TestCase):
    def test_brush_mipmaps_are_uploaded_once(self):
        tex_dir = Path(T.ROOT) / "openbrush" / "data" / "textures"
        fire = tex_dir / "7fd085260938914449a4cdca9398e8d1.png"
        plasma = tex_dir / "164c6b5add812494f8f5395410e84ac8.png"
        renderer = addon.renderer._get_renderer(64, 64)
        texture, view = renderer._load_texture(fire)
        self.assertEqual(texture.mip_level_count, 9)
        renderer.resize(128, 128)
        self.assertIs(renderer._load_texture(fire)[1], view)
        self.assertEqual(renderer._load_texture(plasma)[0].mip_level_count, 1)

    def assertBg(self, px, tol=0.02, msg=None):
        self.assertLess(float(np.abs(np.asarray(px)[..., :3] - bg_color()).max()), tol, msg)

    def test_basic(self):
        small()
        a = render()
        self.assertEqual(a.shape, (180, 320, 4))
        self.assertTrue(np.isfinite(a).all())
        self.assertBg(a[-3, 3])  # top-left sky
        self.assertGreater(float(np.abs(a[15, 160, :3] - bg_color()).max()), 0.03)  # ground bottom
        self.assertTrue((a[..., 3] > 0.999).all())

    def test_deterministic_and_seed(self):
        sc = small(curve_brush="Splatter", mesh_surface='NONE', mesh_strokes='NONE', use_gpencil=False)
        for ob in list(sc.objects):
            if ob.type == 'MESH':
                bpy.data.objects.remove(ob)
        for m in bpy.data.materials:
            m.openbrush.brush = 'SCENE'
        sc.openbrush.curve_default_radius = 0.08
        sc.openbrush.seed = 1
        a = render("det_a")
        b = render("det_b")
        np.testing.assert_array_equal(a, b)
        sc.openbrush.seed = 42
        c = render("det_c")
        self.assertGreater(float(np.abs(c - a).mean()), 1e-4)

    def test_resolution_percentage_and_odd_sizes(self):
        sc = small()
        sc.render.resolution_percentage = 50
        self.assertEqual(render("half").shape, (90, 160, 4))
        sc.render.resolution_percentage = 100
        sc.render.resolution_x, sc.render.resolution_y = 211, 97
        self.assertEqual(render("odd").shape, (97, 211, 4))
        sc.render.pixel_aspect_x = 2.0
        self.assertEqual(render("aspect").shape, (97, 211, 4))

    def test_border(self):
        sc = small()
        sc.render.use_border = True
        sc.render.border_min_x, sc.render.border_max_x = 0.25, 0.75
        sc.render.border_min_y, sc.render.border_max_y = 0.2, 0.8
        sc.render.use_crop_to_border = True
        a = render("border_crop")
        self.assertEqual(a.shape, (108, 160, 4))
        self.assertTrue(np.isfinite(a).all())
        sc.render.use_crop_to_border = False
        b = render("border_full")
        self.assertEqual(b.shape, (180, 320, 4))
        self.assertTrue(np.isfinite(b).all())

    def test_only_main_sun_casts_shadows(self):
        sc = empty_scene(location=(0, 0, 6), rotation=(0, 0, 0))
        sc.camera.data.type = 'ORTHO'
        sc.camera.data.ortho_scale = 4
        sc.openbrush.mesh_strokes = 'NONE'
        sc.openbrush.surface_shader = 'DiffuseOpaqueSingleSided'
        sc["open_brush_lighting"] = True
        bpy.ops.mesh.primitive_plane_add(size=4)
        bpy.ops.mesh.primitive_plane_add(size=0.6, location=(1, 0, 1))

        def sun(color):
            bpy.ops.object.light_add(type='SUN', rotation=(0, math.pi / 4, 0))
            obj = bpy.context.object
            obj.data.color = color
            obj.data.energy = math.pi
            obj.data.use_shadow = True
            return obj

        main = sun((1, 0, 0))
        sc["open_brush_sun_Shadow"] = main
        sc["open_brush_sun_NoShadow"] = sun((0, 1, 0))
        a = render("two_suns")
        center = a[80, 128]
        self.assertLess(center[0], 0.01)
        self.assertGreater(center[1], 0.15)
        self.assertGreater(a[80, 80, 0], 0.15)
        sun((0, 0, 1))
        bpy.ops.object.light_add(type='POINT', location=(0, 0, 2))
        bpy.context.object.data.energy = 10000
        np.testing.assert_array_equal(a, render("unassigned_lights"))
        main.data.use_shadow = False
        b = render("no_shadow")
        self.assertGreater(b[80, 128, 0], 0.15)
        np.testing.assert_array_equal(a[:, :, 1:], b[:, :, 1:])
        main.rotation_euler.y = math.pi
        self.assertLess(render("rotated_main")[80, 128, 0], 0.01)

    def test_imported_sky(self):
        sc = empty_scene()
        sc.world = bpy.data.worlds.new("Gradient")
        if bpy.app.version < (5, 0, 0):
            sc.world.use_nodes = True
        nodes = sc.world.node_tree.nodes
        axis = nodes.new("ShaderNodeVectorMath")
        axis["open_brush_sky_axis"] = True
        axis.inputs[1].default_value = (0, 0, 1)
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp["open_brush_sky_ramp"] = True
        sky = render("perspective_sky")
        self.assertGreater(sky[-1, 128, 0], sky[0, 128, 0] + 0.2)
        sc.camera.data.type = 'ORTHO'
        np.testing.assert_allclose(render("horizon")[:, :, :3], 0.5, atol=0.01)
        axis.inputs[1].default_value = (0, 1, 0)
        np.testing.assert_allclose(render("tilted_sky")[:, :, :3], 1.0, atol=0.01)
        sc.openbrush.use_imported_sky = False
        self.assertBg(render("flat"))
        sc.openbrush.use_imported_sky = True
        sc.render.film_transparent = True
        np.testing.assert_allclose(render("no_sky"), 0.0, atol=0.01)

    def test_transparent(self):
        sc = small()
        sc.render.film_transparent = True
        a = render("trans")
        self.assertLess(float(a[-3, 3, 3]), 0.01)
        self.assertLess(float(a[-3, 3, :3].max()), 0.01)
        self.assertGreater(float(a[15, 160, 3]), 0.9)
        self.assertTrue((a[..., :3] <= a[..., 3:4] + 1e-3).all())
        self.assertTrue((a >= -1e-4).all())

    def test_depth_pass(self):
        sc = empty_scene(width=160, height=120, location=(0.0, -5.0, 0.0))
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0), rotation=(math.pi / 2, 0.0, 0.0))
        sc.view_layers[0].use_pass_z = True
        sc.openbrush.mesh_surface = 'SHADER'
        sc.openbrush.mesh_strokes = 'NONE'

        dg = bpy.context.evaluated_depsgraph_get()
        st = addon.engine.frame_settings(sc)
        cap = addon.scene_graph.capture_scene(dg, st)
        cam = addon.scene_graph.render_camera(sc, dg, sc.camera, 160, 120, st.scene_scale)
        rgba, depth = addon.renderer.render_frame(cap, cam, st, 160, 120, want_depth=True)
        self.assertIsNotNone(depth)
        self.assertEqual(depth.shape, (120, 160, 1))
        # Center hits plane at distance 5.0m; top-left corner is background (1e10)
        self.assertAlmostEqual(float(depth[60, 80, 0]), 5.0, delta=0.05)
        self.assertGreater(float(depth[-2, 2, 0]), 1e9)
        self.assertTrue(np.isfinite(rgba).all())

        # Also verify render operator registers Depth pass cleanly
        res = render("depth_op")
        self.assertEqual(res.shape, (120, 160, 4))

    def test_ortho_and_camera_shift(self):
        sc = small()
        sc.camera.data.type = 'ORTHO'
        sc.camera.data.ortho_scale = 8.0
        a = render("ortho")
        self.assertEqual(a.shape, (180, 320, 4))
        self.assertGreater(float(np.abs(a[..., :3] - bg_color()).max()), 0.05)

        sc.camera.data.type = 'PERSP'
        sc.camera.data.shift_x = 0.25
        sc.camera.data.shift_y = -0.1
        b = render("shift")
        self.assertEqual(b.shape, (180, 320, 4))
        self.assertTrue(np.isfinite(b).all())

    def test_ortho_view_direction(self):
        """A flat surface is seen from the same direction all over, so rim effects don't change across it."""
        sc = empty_scene(width=160, height=120, location=(0.0, -6.0, 0.0))
        sc.camera.data.type = 'ORTHO'
        sc.camera.data.ortho_scale = 4.0
        sc.openbrush.mesh_strokes = 'NONE'
        sc.openbrush.mesh_surface = 'SHADER'
        sc.openbrush.surface_shader = "DiamondHull"
        bpy.ops.mesh.primitive_plane_add(size=20.0, rotation=(math.pi / 2 - 1.0, 0.0, 0.0))
        img = render("ortho_rim")[..., :3]
        self.assertGreater(float(img.max()), 0.02)
        self.assertLess(float(np.ptp(img, axis=(0, 1)).max()), 0.02)

    def test_mesh_occlude_hides_stroke_behind(self):
        sc = empty_scene(width=160, height=120, location=(0.0, -6.0, 0.0))
        # Stroke running horizontally behind the occluder at y = +1.0
        cmat = T.material("BrightRed", (1.0, 0.0, 0.0))
        T.add_curve(
            "BackLine",
            [(-3.0, 1.0, 0.0), (0.0, 1.0, 0.0), (3.0, 1.0, 0.0)],
            mat=cmat,
        )
        sc.openbrush.curve_default_radius = 0.12
        sc.openbrush.mesh_strokes = 'NONE'
        sc.openbrush.mesh_surface = 'OCCLUDE'

        # Occluder plane in center at y = -1.0
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, -1.0, 0.0), rotation=(math.pi / 2, 0.0, 0.0))
        img = render("occlude")
        # Center is occluded -> matches black background
        self.assertLess(float(img[60, 80, 0]), 0.02)
        # Left side (x=-2.5) is unoccluded -> red stroke visible
        self.assertGreater(float(img[60, 10:50, 0].max()), 0.4)

    def test_mesh_stroke_modes(self):
        sc = empty_scene(width=160, height=120, location=(3.5, -3.5, 2.5), rotation=(1.05, 0.0, 0.78))
        bpy.ops.mesh.primitive_cube_add(size=1.8, location=(0.0, 0.0, 0.0))
        mat = T.material("CubeMat", (0.2, 0.5, 0.8))
        bpy.context.active_object.data.materials.append(mat)
        sc.openbrush.mesh_surface = 'NONE'
        sc.openbrush.mesh_stroke_size = 0.08

        sc.openbrush.mesh_strokes = 'CONTOURS'
        a = render("contours")
        sc.openbrush.mesh_strokes = 'EDGES'
        b = render("edges")
        sc.openbrush.mesh_strokes = 'NONE'
        c = render("no_strokes")

        self.assertGreater(float(a[..., :3].max()), 0.3)
        self.assertGreater(float(b[..., :3].max()), 0.3)
        self.assertGreater(float(a[..., :3].mean()), 0.003)
        self.assertGreater(float(b[..., :3].mean()), 0.003)
        self.assertLess(float(c[..., :3].max()), 0.01)

    def test_curve_types_and_tilt(self):
        sc = empty_scene(width=180, height=120, location=(0.0, -6.0, 0.0))
        mat = T.material("Green", (0.1, 0.9, 0.3))
        T.add_curve("Poly", [(-2.0, 0.0, 1.0, 0.5, 0.0), (0.0, 0.0, 1.2, 1.5, 0.5), (2.0, 0.0, 1.0, 0.8, 1.0)], mat, 'POLY')
        T.add_curve("Bezier", [(-2.0, 0.0, 0.0, 1.0, 0.0), (0.0, 0.5, 0.3, 1.8, 0.3), (2.0, 0.0, 0.0, 1.0, 0.0)], mat, 'BEZIER')
        T.add_curve("Nurbs", [(-2.0, 0.0, -1.0, 1.0, 0.0), (-0.6, 0.4, -1.2, 1.5, 0.0), (0.6, -0.4, -1.0, 1.5, 0.0), (2.0, 0.0, -1.0, 1.0, 0.0)], mat, 'NURBS', cyclic=False)
        sc.openbrush.curve_default_radius = 0.07
        img = render("curves")
        self.assertGreater(float((img[..., 1] > 0.2).mean()), 0.02)

    @unittest.skipUnless(hasattr(bpy.data, "grease_pencils") and bpy.app.version >= (4, 3, 0), "requires GREASEPENCIL v3")
    def test_marker_crossing_follows_depth(self):
        sc = empty_scene(width=160, height=120)
        sc.openbrush.gp_brush = "Marker"
        T.add_gpencil_v3("Vertical", [(0, 0, z) for z in (-1, 0, 1)],
                         color=(1, 0, 0, 1), radius=0.2)
        wave = T.add_gpencil_v3("Horizontal", [(x, 0, 0) for x in (-1, 0, 1)],
                                color=(0, 0, 1, 1), radius=0.2)
        # Keep draw order constant while moving the horizontal stroke through the other.
        for y, visible, hidden in ((0.5, 0, 2), (-0.5, 2, 0)):
            wave.location.y = y
            center = render("marker_crossing")[60, 80]
            self.assertGreater(float(center[visible]), 0.5)
            self.assertLess(float(center[hidden]), 0.05)

    def test_grease_pencil_v3_and_fill(self):
        sc = empty_scene(width=180, height=120, location=(0.0, -6.0, 0.0))
        pts = [(-1.5, 0.0, -1.0), (1.5, 0.0, -1.0), (1.5, 0.0, 1.0), (-1.5, 0.0, 1.0)]
        gp = T.add_gpencil_v3("GPSq", pts, color=(0.0, 0.8, 1.0, 1.0), fill_color=(1.0, 0.6, 0.0, 1.0), cyclic=True, radius=0.06)
        sc.openbrush.gp_fills = True
        img = render("gp_fill")
        # Interior should show fill color
        self.assertGreater(float(img[60, 90, 0]), 0.3)
        # Layer opacity should remain intact after suppress() on original
        self.assertGreater(gp.data.layers[0].opacity, 0.9)

    def test_brush_diversity_sweep(self):
        brushes = [
            "Ink",
            "Flat",
            "DoubleTaperedFlat",
            "ThickPaint",
            "Toon",
            "Splatter",
            "Embers",
            "Electricity",
            "Rainbow",
            "Fire",
        ]
        available = {k for k, _, _ in addon.properties.BRUSH_ITEMS}
        sc = empty_scene(width=160, height=120, location=(0.0, -5.0, 0.0))
        mat = T.material("StrokeCol", (0.3, 0.6, 1.0))
        pts = [
            (math.cos(i * 2.0 * math.pi / 24) * 1.3, 0.0, math.sin(i * 2.0 * math.pi / 24) * 1.3)
            for i in range(24)
        ]
        T.add_curve("Circle", pts, mat=mat, curve_type='POLY', cyclic=True)
        sc.openbrush.curve_default_radius = 0.09
        tested = 0
        for name in brushes:
            if name not in available:
                continue
            sc.openbrush.curve_brush = name
            img = render(f"brush_{name}")
            self.assertTrue(np.isfinite(img).all(), name)
            self.assertGreater(float(img[..., :3].max()), 0.05, f"Blank render for brush {name}")
            tested += 1
        self.assertGreaterEqual(tested, 6)

    def test_animation_time(self):
        sc = empty_scene(width=160, height=120, location=(0.0, -5.0, 0.0))
        available = {k for k, _, _ in addon.properties.BRUSH_ITEMS}
        brush = "Fire" if "Fire" in available else "Rainbow"
        mat = T.material("AnimMat", (1.0, 0.5, 0.1))
        T.add_curve("Line", [(-1.8, 0.0, 0.0), (0.0, 0.2, 0.2), (1.8, 0.0, 0.0)], mat=mat)
        sc.openbrush.curve_brush = brush
        sc.openbrush.curve_default_radius = 0.18
        # Fire has _Scroll1=20.0 (wraps on integer 1/20s multiples), so sample frame 8
        sc.frame_set(1)
        a = render("anim_1")
        sc.frame_set(8)
        b = render("anim_8")
        self.assertGreater(float(np.abs(b - a).mean()), 1e-4)

    def test_material_overrides(self):
        sc = empty_scene(width=160, height=120, location=(0.0, -5.0, 0.0))
        mat = T.material("BaseGreen", (0.0, 1.0, 0.0))
        mat.openbrush.use_color = True
        mat.openbrush.color = (1.0, 0.0, 0.0)
        mat.openbrush.brush = "Flat"
        mat.openbrush.size_scale = 2.0
        T.add_curve("Overridden", [(-1.5, 0.0, 0.0), (1.5, 0.0, 0.0)], mat=mat)
        sc.openbrush.curve_default_radius = 0.08
        img = render("mat_override")
        self.assertGreater(float(img[..., 0].max()), 0.5)
        self.assertLess(float(img[60, 80, 1]), 0.15)

    def test_supersampling(self):
        sc = small(supersample=2)
        img = render("ss2")
        self.assertEqual(img.shape, (180, 320, 4))
        self.assertTrue(np.isfinite(img).all())

    def test_visibility_and_instances(self):
        sc = small()
        meshes = [o for o in sc.objects if o.type == 'MESH']
        for ob in sc.objects:
            ob.hide_render = True
        self.assertBg(render("all_hidden").mean(axis=(0, 1)), tol=0.02)
        for ob in meshes:
            ob.hide_render = False
            ob.hide_viewport = True  # must still render
        self.assertGreater(float(np.abs(render("vp_hidden")[15, 160, :3] - bg_color()).max()), 0.03)
        for ob in meshes:
            ob.hide_viewport = False
            ob.visible_camera = False
        self.assertBg(render("no_cam_vis").mean(axis=(0, 1)), tol=0.02)

        # Collection instance test
        for ob in meshes:
            ob.visible_camera = True
        col = bpy.data.collections.new("Src")
        for ob in meshes:
            col.objects.link(ob)
            sc.collection.objects.unlink(ob)
        empty = bpy.data.objects.new("Inst", None)
        empty.instance_type = 'COLLECTION'
        empty.instance_collection = col
        sc.collection.objects.link(empty)
        self.assertGreater(float(np.abs(render("inst")[15, 160, :3] - bg_color()).max()), 0.03)

    def test_thread_safety(self):
        sc = small()
        dg = bpy.context.evaluated_depsgraph_get()
        st = addon.engine.frame_settings(sc)
        cap = addon.scene_graph.capture_scene(dg, st)
        cam = addon.scene_graph.render_camera(sc, dg, sc.camera, 160, 90, st.scene_scale)
        results, errors = [], []

        def worker():
            try:
                rgba, _ = addon.renderer.render_frame(cap, cam, st, 160, 90)
                results.append(rgba)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 4)
        for arr in results[1:]:
            np.testing.assert_array_equal(arr, results[0])

    def test_bake_strokes_operator(self):
        sc = empty_scene()
        mat = T.material("BakeMat", (0.2, 0.8, 0.4))
        curve = T.add_curve("ToBake", [(-1.0, 0.0, 0.0), (0.0, 0.5, 0.5), (1.0, 0.0, 0.0)], mat=mat)
        bpy.ops.object.select_all(action='DESELECT')
        curve.select_set(True)
        bpy.context.view_layer.objects.active = curve
        res = bpy.ops.openbrush.bake_strokes()
        self.assertEqual(res, {'FINISHED'})
        baked = bpy.context.active_object
        self.assertEqual(baked.type, 'MESH')
        self.assertGreater(len(baked.data.vertices), 0)
        self.assertGreater(len(baked.data.polygons), 0)
        self.assertIn("Col", baked.data.color_attributes)
        self.assertIn("UVMap", baked.data.uv_layers)


class PNGAndPreferencesTest(unittest.TestCase):
    def test_replay_rounds_stroke_color_to_nearest_byte(self):
        from types import SimpleNamespace
        replay = addon.openbrush.replay
        with mock.patch.object(replay.Pointer, "RecreateLineFromMemory", return_value=None) as draw:
            replay.replay_stroke(SimpleNamespace(brush_guid="test"), [], [], [], [],
                                 size=1, scale=1, color=(0.099999999, 0.5, 0.75, 1), seed=0)
        self.assertEqual(tuple(draw.call_args.args[0].m_Color), (26, 128, 191, 255))

    def test_packed_texture_mips(self):
        # RGB and alpha can carry unrelated data. Don't premultiply either.
        pixels = np.array([[[255, 0, 255, 0], [0, 0, 255, 255]],
                           [[255, 0, 255, 0], [0, 1, 255, 255]]], dtype=np.uint8)
        half = addon.renderer._half_texture
        np.testing.assert_array_equal(half(pixels), [[[128, 0, 255, 128]]])
        np.testing.assert_array_equal(half(pixels[:1]), [[[128, 0, 255, 128]]])
        np.testing.assert_array_equal(half(pixels[:, :1]), [[[255, 0, 255, 0]]])
        self.assertEqual(addon.renderer._mip_count(Path("wide.png"), 512, 64), 10)
        self.assertEqual(addon.renderer._mip_count(Path("odd.png"), 15, 32), 1)

    def test_png_loader_all_vendored_textures(self):
        tex_dir = Path(T.ROOT) / "openbrush" / "data" / "textures"
        pngs = sorted(tex_dir.glob("*.png"))
        self.assertGreater(len(pngs), 80)
        for p in pngs:
            arr = addon.png_loader.load_png_rgba(p)
            self.assertEqual(arr.ndim, 3, p.name)
            self.assertEqual(arr.shape[2], 4, p.name)
            self.assertEqual(arr.dtype, np.uint8, p.name)
            self.assertGreater(arr.shape[0], 0, p.name)
            self.assertGreater(arr.shape[1], 0, p.name)

    def test_preferences_and_install_gpu_operator(self):
        self.assertEqual(addon.ui.OpenBrushPreferences.bl_idname, addon.__name__)
        self.assertTrue(addon.ui.OpenBrushPreferences.is_registered)
        self.assertTrue(hasattr(bpy.ops.openbrush, "install_gpu"))
        target = os.path.join(TMP, "fake_gpu_modules")
        os.makedirs(target, exist_ok=True)
        fake = subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr="")
        with mock.patch.object(addon.ui, "_modules_dir", return_value=target), \
             mock.patch.object(addon.ui.subprocess, "run", return_value=fake) as mrun:
            res = bpy.ops.openbrush.install_gpu()
        self.assertEqual(res, {'FINISHED'})
        cmd = mrun.call_args.args[0]
        self.assertIn("--no-deps", cmd)
        self.assertEqual(cmd[cmd.index("--target") + 1], target)
        for pkg in addon.ui.GPU_PACKAGES:
            self.assertIn(pkg, cmd)
        if target in sys.path:
            sys.path.remove(target)

    def test_gpencil_panel_viewport_toggle(self):
        from types import SimpleNamespace

        def make_view(shading, ptr, has_attr=True):
            ns = SimpleNamespace(
                shading=SimpleNamespace(
                    type=shading,
                    openbrush=SimpleNamespace(gp_blender_rendering=True, gp_suppressed=False),
                ),
                as_pointer=lambda p=ptr: p,
            )
            if has_attr:
                ns.show_object_viewport_grease_pencil = True
            return SimpleNamespace(type='VIEW_3D', spaces=SimpleNamespace(active=ns)), ns

        solid_area, solid_space = make_view('SOLID', 1)
        rendered_area, rendered_space = make_view('RENDERED', 2)
        dup_area, _ = make_view('SOLID', 1)
        props_area = SimpleNamespace(type='PROPERTIES', spaces=SimpleNamespace(active=SimpleNamespace()))

        # Returns both SOLID and RENDERED viewports, skips non-VIEW_3D, deduplicates by pointer
        ctx = SimpleNamespace(
            screen=SimpleNamespace(areas=[props_area, solid_area, rendered_area, dup_area]),
            window_manager=SimpleNamespace(windows=[]),
        )
        self.assertEqual(addon.ui._viewport_spaces(ctx), [solid_space, rendered_space])

        # Falls back to other windows when active screen has no VIEW_3D
        other_area, other_space = make_view('WIREFRAME', 3)
        ctx_no_view = SimpleNamespace(
            screen=SimpleNamespace(areas=[props_area]),
            window_manager=SimpleNamespace(windows=[SimpleNamespace(screen=SimpleNamespace(areas=[other_area]))]),
        )
        self.assertEqual(addon.ui._viewport_spaces(ctx_no_view), [other_space])

        # Draw keeps viewport toggle active even when use_gpencil is False
        class FakeWidget:
            def __init__(self, calls, heading=None):
                self.calls = calls
                self.heading = heading
                self.active = True

            def prop(self, data, prop_name, **kw):
                self.calls.append((data, prop_name, self.active, self.heading, kw))

        class FakeLayout:
            def __init__(self):
                self.use_property_split = False
                self.use_property_decorate = False
                self.active = True
                self.col_calls = []
                self.row_calls = []
                self.cols = []
                self.rows = []
                self.separators = 0

            def column(self):
                w = FakeWidget(self.col_calls)
                self.cols.append(w)
                return w

            def separator(self):
                self.separators += 1

            def row(self, heading=None):
                w = FakeWidget(self.row_calls, heading=heading)
                self.rows.append(w)
                return w

        st = SimpleNamespace(use_gpencil=False, gp_brush='Ink', gp_size_scale=1.0, gp_fills=True)
        draw_ctx = SimpleNamespace(
            scene=SimpleNamespace(openbrush=st),
            screen=SimpleNamespace(areas=[solid_area]),
            window_manager=SimpleNamespace(windows=[]),
        )
        layout = FakeLayout()
        panel = SimpleNamespace(
            layout=layout,
            props=addon.ui.OPENBRUSH_PT_gpencil.props,
            _layout=lambda: addon.ui.OPENBRUSH_PT_gpencil._layout(panel),
        )
        addon.ui.OPENBRUSH_PT_gpencil.draw(panel, draw_ctx)
        self.assertTrue(layout.active)
        self.assertEqual(len(layout.cols), 1)
        self.assertFalse(layout.cols[0].active)
        self.assertEqual([c[1] for c in layout.col_calls], ["gp_brush", "gp_size_scale", "gp_fills"])
        self.assertEqual(layout.separators, 1)
        self.assertEqual(len(layout.row_calls), 1)
        data, prop_name, is_active, heading, _kw = layout.row_calls[0]
        self.assertIs(data, solid_space.shading.openbrush)
        self.assertEqual(prop_name, "gp_blender_rendering")
        self.assertTrue(is_active)
        self.assertEqual(heading, "Viewport")

    def test_viewport_gp_sync_modes_and_engines(self):
        sc = bpy.context.scene
        sc.render.engine = 'OPENBRUSH'
        sc.openbrush.use_gpencil = True
        space = next(a.spaces.active for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        ob_vp = space.shading.openbrush
        space.show_object_viewport_grease_pencil = True
        ob_vp.gp_suppressed = False
        ob_vp.gp_blender_rendering = True
        space.shading.type = 'RENDERED'
        addon.engine.sync_viewport_gp_all()

        # Turning off Blender Rendering suppresses Blender's GP in Rendered mode
        ob_vp.gp_blender_rendering = False
        self.assertFalse(space.show_object_viewport_grease_pencil)
        self.assertTrue(ob_vp.gp_suppressed)

        # Preview modes keep Blender's GP visible
        for mode in ('SOLID', 'WIREFRAME', 'MATERIAL'):
            space.shading.type = mode
            addon.engine.sync_viewport_gp_all()
            self.assertTrue(space.show_object_viewport_grease_pencil, mode)
            self.assertFalse(ob_vp.gp_suppressed, mode)

        # Returning to Rendered mode suppresses Blender's GP again
        space.shading.type = 'RENDERED'
        addon.engine.sync_viewport_gp_all()
        self.assertFalse(space.show_object_viewport_grease_pencil)
        self.assertTrue(ob_vp.gp_suppressed)

        # Switching away from Open Brush restores Blender's GP
        sc.render.engine = 'BLENDER_WORKBENCH'
        addon.engine.sync_viewport_gp_all()
        self.assertTrue(space.show_object_viewport_grease_pencil)
        self.assertFalse(ob_vp.gp_suppressed)

        # Switching back to Open Brush suppresses again; disabling use_gpencil restores
        sc.render.engine = 'OPENBRUSH'
        addon.engine.sync_viewport_gp_all()
        self.assertFalse(space.show_object_viewport_grease_pencil)
        self.assertTrue(ob_vp.gp_suppressed)
        sc.openbrush.use_gpencil = False
        self.assertTrue(space.show_object_viewport_grease_pencil)
        self.assertFalse(ob_vp.gp_suppressed)

        # Re-enabling use_gpencil suppresses again; manually re-enabling eye icon flips toggle
        sc.openbrush.use_gpencil = True
        self.assertFalse(space.show_object_viewport_grease_pencil)
        self.assertTrue(ob_vp.gp_suppressed)
        space.show_object_viewport_grease_pencil = True
        addon.engine.sync_viewport_gp_all()
        self.assertFalse(ob_vp.gp_suppressed)
        self.assertTrue(ob_vp.gp_blender_rendering)

        # Manual hide in Solid mode is respected and never overwritten
        ob_vp.gp_blender_rendering = False
        space.shading.type = 'SOLID'
        addon.engine.sync_viewport_gp_all()
        space.show_object_viewport_grease_pencil = False
        space.shading.type = 'RENDERED'
        addon.engine.sync_viewport_gp_all()
        self.assertFalse(ob_vp.gp_suppressed)
        space.shading.type = 'SOLID'
        addon.engine.sync_viewport_gp_all()
        self.assertFalse(space.show_object_viewport_grease_pencil)

        # Clean up
        space.show_object_viewport_grease_pencil = True
        ob_vp.gp_blender_rendering = True
        ob_vp.gp_suppressed = False

    def test_viewport_gp_save_and_reload_clean(self):
        sc = bpy.context.scene
        sc.render.engine = 'OPENBRUSH'
        sc.openbrush.use_gpencil = True
        space = next(a.spaces.active for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        ob_vp = space.shading.openbrush
        space.shading.type = 'RENDERED'
        space.show_object_viewport_grease_pencil = True
        ob_vp.gp_suppressed = False
        ob_vp.gp_blender_rendering = False

        self.assertFalse(space.show_object_viewport_grease_pencil)
        self.assertTrue(ob_vp.gp_suppressed)

        blend_path = os.path.join(TMP, "gp_viewport_clean.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)

        # After save_post, live viewport remains suppressed
        self.assertFalse(space.show_object_viewport_grease_pencil)
        self.assertTrue(ob_vp.gp_suppressed)

        # Unregistering restores Blender's GP cleanly
        addon.unregister()
        try:
            space_unreg = next(a.spaces.active for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
            self.assertTrue(space_unreg.show_object_viewport_grease_pencil)
        finally:
            addon.register()

        # Re-open saved file: gp_blender_rendering persists, SOLID mode keeps GP visible
        bpy.ops.wm.open_mainfile(filepath=blend_path)
        space2 = next(a.spaces.active for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        ob_vp2 = space2.shading.openbrush
        self.assertFalse(ob_vp2.gp_blender_rendering)
        space2.shading.type = 'SOLID'
        addon.engine.sync_viewport_gp_all()
        self.assertTrue(space2.show_object_viewport_grease_pencil)
        self.assertFalse(ob_vp2.gp_suppressed)

        # Clean up
        ob_vp2.gp_blender_rendering = True
        space2.show_object_viewport_grease_pencil = True

    def test_gpencil_vertex_group_brushes(self):
        sc = empty_scene()
        sc.openbrush.gp_brush = "Ink"
        sc.openbrush.use_gpencil = True
        bpy.ops.object.grease_pencil_add(type='EMPTY')
        ob = bpy.context.active_object
        ob.name = "GP_VG_Test"
        layer = ob.data.layers[0]
        frame = layer.current_frame()
        drawing = frame.drawing
        drawing.add_strokes([6])
        s = drawing.strokes[0]
        for i in range(6):
            s.points[i].position = (i * 0.25 - 0.6, 0.0, 0.0)
            s.points[i].radius = 0.05
        # Keep as POLY so point mapping is 1:1
        if "curve_type" in drawing.attributes:
            drawing.attributes["curve_type"].data[0].value = 1

        ob.vertex_groups.new(name="OilPaint")
        ob.vertex_groups.new(name="Plasma")
        ob.vertex_groups.new(name="NotABrush")
        # Overlapping vertex 2: Plasma (0.8) beats OilPaint (0.3)
        drawing.set_vertex_weights("OilPaint", [0, 1, 2], [1.0, 0.7, 0.3])
        drawing.set_vertex_weights("Plasma", [2, 3], [0.8, 0.9])
        drawing.set_vertex_weights("NotABrush", [4, 5], [1.0, 1.0])

        addon.engine.sync_gp_vg_bridges()
        bpy.context.view_layer.update()
        self.assertIn(addon.engine.VG_BRIDGE_MOD_NAME, [m.name for m in ob.modifiers])

        depsgraph = bpy.context.evaluated_depsgraph_get()
        st = addon.engine.frame_settings(sc)
        cap = addon.scene_graph.capture_scene(depsgraph, st, use_gpencil=True)
        self.assertEqual(len(cap.gpencil), 1)
        gp_stroke = cap.gpencil[0].layers[0][0]
        self.assertEqual(
            gp_stroke.point_brushes,
            ("OilPaint", "OilPaint", "Plasma", "Plasma", None, None),
        )

        cam = addon.scene_graph.render_camera(
            sc, depsgraph, sc.camera.evaluated_get(depsgraph), 256, 160, st.scene_scale
        )
        _depth, draw_items = addon.strokes.build_draw_items(cap, cam, st)
        self.assertEqual(
            [it.descriptor.durable_name for it in draw_items if it.descriptor is not None],
            ["OilPaint", "Plasma", "Ink"],
        )

        # Save strips the transient modifier and node group; save_post restores it
        blend_path = os.path.join(TMP, "gp_vg_clean.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        self.assertIn(addon.engine.VG_BRIDGE_MOD_NAME, [m.name for m in ob.modifiers])

        addon.unregister()
        try:
            self.assertNotIn(addon.engine.VG_BRIDGE_MOD_NAME, [m.name for m in ob.modifiers])
            self.assertFalse(any(ng.get(addon.engine.VG_BRIDGE_SIG_PROP) is not None for ng in bpy.data.node_groups))
        finally:
            addon.register()

        # load_post normally rebuilds the modifier before open_mainfile returns.
        # Observe the file contents first, then exercise the real rebuild.
        with mock.patch.object(addon.engine, "sync_gp_vg_bridges") as rebuild:
            bpy.ops.wm.open_mainfile(filepath=blend_path)
            rebuild.assert_called()
        ob2 = bpy.data.objects["GP_VG_Test"]
        self.assertNotIn(addon.engine.VG_BRIDGE_MOD_NAME, [m.name for m in ob2.modifiers])
        self.assertFalse(any(ng.get(addon.engine.VG_BRIDGE_SIG_PROP) is not None for ng in bpy.data.node_groups))
        addon.engine.sync_gp_vg_bridges()
        self.assertIn(addon.engine.VG_BRIDGE_MOD_NAME, [m.name for m in ob2.modifiers])


class StrokeNormalTest(unittest.TestCase):
    """``stroke_normal`` stored by Geometry Nodes orients ribbons. The camera looks along +Y."""

    def _store_normal(self, ob, value):
        ng = bpy.data.node_groups.new("StoreNormal", 'GeometryNodeTree')
        ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
        ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        store = ng.nodes.new('GeometryNodeStoreNamedAttribute')
        store.data_type = 'FLOAT_VECTOR'
        store.domain = 'POINT'
        store.inputs["Name"].default_value = "stroke_normal"
        next(s for s in store.inputs if s.name == "Value" and s.enabled).default_value = value
        ng.links.new(ng.nodes.new('NodeGroupInput').outputs[0], store.inputs["Geometry"])
        ng.links.new(store.outputs[0], ng.nodes.new('NodeGroupOutput').inputs[0])
        ob.modifiers.new("StoreNormal", 'NODES').node_group = ng

    def _extent(self, ob):
        for other in bpy.context.selected_objects:
            other.select_set(False)
        ob.select_set(True)
        self.assertEqual(bpy.ops.openbrush.bake_strokes(), {'FINISHED'})
        baked = bpy.context.active_object
        co = np.array([baked.matrix_world @ v.co for v in baked.data.vertices])
        bpy.data.objects.remove(baked)
        return np.ptp(co, axis=0)

    def _check(self, ob):
        facing_camera = self._extent(ob)
        self.assertGreater(facing_camera[2], 0.05)
        self.assertLess(facing_camera[1], 0.02)
        self._store_normal(ob, (0.0, 0.0, 1.0))
        facing_up = self._extent(ob)
        self.assertGreater(facing_up[1], 0.05)
        self.assertLess(facing_up[2], 1e-3)

    @unittest.skipUnless(bpy.app.version >= (4, 3, 0), "requires Grease Pencil v3")
    def test_grease_pencil(self):
        sc = empty_scene()
        sc.openbrush.gp_brush = "Ink"
        self._check(T.add_gpencil_v3("GP", [(x * 0.2 - 1.0, 0.0, 0.0) for x in range(11)]))

    def test_curves(self):
        sc = empty_scene()
        sc.openbrush.curve_brush = "Ink"
        sc.openbrush.curve_default_radius = 0.05
        data = bpy.data.hair_curves.new("Hair")
        if not hasattr(data, "add_curves"):
            self.skipTest("requires Curves.add_curves")
        data.add_curves([11])
        data.position_data.foreach_set("vector", [c for x in range(11) for c in (x * 0.2 - 1.0, 0.0, 0.0)])
        radius = data.attributes.get("radius") or data.attributes.new("radius", 'FLOAT', 'POINT')
        radius.data.foreach_set("value", [1.0] * 11)
        ob = bpy.data.objects.new("Hair", data)
        sc.collection.objects.link(ob)
        self._check(ob)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    result = unittest.main(argv=["test_render"] + argv, exit=False, verbosity=2).result
    addon.renderer.shutdown()
    if not result.wasSuccessful():
        raise SystemExit(1)
