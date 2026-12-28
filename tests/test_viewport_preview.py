"""Pure-Python unit tests for viewport Material Preview suspend/restore logic."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_NAME = "open_brush_blender"


class _FakeTimerRegistry:
    def __init__(self) -> None:
        self.pending: list[tuple[float, object]] = []

    def register(self, fn, first_interval: float = 0.0) -> None:
        self.pending.append((float(first_interval), fn))

    def is_registered(self, fn) -> bool:
        return any(f is fn for _interval, f in self.pending)

    def unregister(self, fn) -> None:
        self.pending = [(interval, f) for interval, f in self.pending if f is not fn]

    def run_due(self, count: int = 1) -> int:
        ran = 0
        for _ in range(count):
            if not self.pending:
                break
            idx = min(range(len(self.pending)), key=lambda i: self.pending[i][0])
            _interval, fn = self.pending.pop(idx)
            res = fn()
            ran += 1
            if res is not None:
                self.pending.append((float(res), fn))
        return ran

    def run_all_once(self) -> int:
        batch = list(self.pending)
        self.pending.clear()
        for _interval, fn in batch:
            res = fn()
            if res is not None:
                self.pending.append((float(res), fn))
        return len(batch)


class _FakePanel:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)


class _FakeSpaceView3D:
    handlers = []

    @classmethod
    def draw_handler_add(cls, fn, args, region_type, draw_type):
        handle = (fn, args, region_type, draw_type)
        cls.handlers.append(handle)
        return handle

    @classmethod
    def draw_handler_remove(cls, handle, region_type):
        if handle in cls.handlers:
            cls.handlers.remove(handle)


def _install_bpy_stubs():
    timers = _FakeTimerRegistry()
    handlers = SimpleNamespace(
        depsgraph_update_post=[],
        frame_change_post=[],
        load_pre=[],
        load_post=[],
        save_pre=[],
        save_post=[],
        persistent=lambda fn: fn,
    )
    msgbus = SimpleNamespace(
        clear_by_owner=lambda owner: None,
        subscribe_rna=lambda **kw: None,
    )
    registered_classes = []

    bpy_props_mod = types.ModuleType("bpy.props")
    bpy_props_mod.BoolProperty = lambda **kw: ("BoolProperty", kw)
    bpy_props_mod.EnumProperty = lambda **kw: ("EnumProperty", kw)
    bpy_props_mod.FloatProperty = lambda **kw: ("FloatProperty", kw)
    bpy_props_mod.FloatVectorProperty = lambda **kw: ("FloatVectorProperty", kw)
    bpy_props_mod.IntProperty = lambda **kw: ("IntProperty", kw)
    bpy_props_mod.PointerProperty = lambda **kw: ("PointerProperty", kw)

    bpy_types_mod = types.ModuleType("bpy.types")
    bpy_types_mod.RenderEngine = type("RenderEngine", (), {})
    bpy_types_mod.Panel = _FakePanel
    bpy_types_mod.AddonPreferences = type("AddonPreferences", (), {})
    bpy_types_mod.Operator = type("Operator", (), {})
    bpy_types_mod.PropertyGroup = type("PropertyGroup", (), {})
    bpy_types_mod.Scene = type("Scene", (), {})
    bpy_types_mod.Screen = type("Screen", (), {})
    bpy_types_mod.WorkSpace = type("WorkSpace", (), {})
    bpy_types_mod.WindowManager = type("WindowManager", (), {})
    bpy_types_mod.Material = type("Material", (), {})
    bpy_types_mod.NodeTree = type("NodeTree", (), {})
    bpy_types_mod.Library = type("Library", (), {})
    bpy_types_mod.View3DShading = type("View3DShading", (), {})
    bpy_types_mod.RenderSettings = type("RenderSettings", (), {})
    bpy_types_mod.SpaceView3D = _FakeSpaceView3D
    bpy_types_mod.Window = type("Window", (), {})
    bpy_types_mod.MaterialGPencilStyle = SimpleNamespace(bl_rna=SimpleNamespace(properties={}))

    bpy_app_mod = types.ModuleType("bpy.app")
    bpy_app_mod.timers = timers
    bpy_app_mod.handlers = handlers
    bpy_app_mod.version = (4, 5, 0)

    bpy_app_handlers_mod = types.ModuleType("bpy.app.handlers")
    bpy_app_handlers_mod.persistent = handlers.persistent

    bpy_mod = types.ModuleType("bpy")
    bpy_mod.app = bpy_app_mod
    bpy_mod.msgbus = msgbus
    bpy_mod.types = bpy_types_mod
    bpy_mod.props = bpy_props_mod
    bpy_mod.utils = SimpleNamespace(
        register_class=lambda c: registered_classes.append(c),
        unregister_class=lambda c: registered_classes.remove(c) if c in registered_classes else None,
        user_resource=lambda *a, **kw: "/tmp",
    )
    bpy_mod.data = SimpleNamespace(screens=[])
    bpy_mod.context = SimpleNamespace(
        window_manager=SimpleNamespace(windows=[]),
        evaluated_depsgraph_get=lambda: None,
        temp_override=lambda **kw: contextlib.nullcontext(),
    )

    gpu_mod = types.ModuleType("gpu")
    gpu_mod.state = SimpleNamespace(blend_set=lambda mode: None)
    gpu_mod.types = SimpleNamespace(
        GPUTexture=lambda size, format, data: SimpleNamespace(size=size, format=format, data=data),
        Buffer=lambda kind, length, data: data,
    )
    gpu_extras_mod = types.ModuleType("gpu_extras")
    gpu_presets_mod = types.ModuleType("gpu_extras.presets")
    gpu_presets_mod.draw_texture_2d = lambda tex, pos, w, h: None

    saved = {}
    for name, mod in (
        ("bpy", bpy_mod),
        ("bpy.app", bpy_app_mod),
        ("bpy.app.handlers", bpy_app_handlers_mod),
        ("bpy.props", bpy_props_mod),
        ("bpy.types", bpy_types_mod),
        ("gpu", gpu_mod),
        ("gpu_extras", gpu_extras_mod),
        ("gpu_extras.presets", gpu_presets_mod),
    ):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    return bpy_mod, timers, handlers, saved


def _make_prop(identifier: str, prop_type: str = "FLOAT", is_array: bool = False):
    return SimpleNamespace(identifier=identifier, type=prop_type, is_array=is_array)


def _make_openbrush_settings(**overrides):
    defaults = dict(
        scene_scale=10.0,
        supersample=1,
        viewport_scale=0.75,
        viewport_material_preview=True,
        use_imported_sky=True,
        seed=0,
        background_color=(0.05, 0.05, 0.06),
        mesh_surface='SHADER',
        surface_shader='DiffuseOpaqueSingleSided',
        mesh_strokes='CONTOURS',
        mesh_brush='Ink',
        mesh_stroke_size=0.04,
        crease_angle=35.0,
        mesh_surface_offset=0.25,
        use_curves=True,
        curve_brush='Ink',
        curve_size_scale=1.0,
        curve_default_radius=0.025,
        use_gpencil=True,
        gp_brush='OilPaint',
        gp_size_scale=1.0,
        gp_fills=True,
        time_scale=1.0,
        time_offset=0.0,
        boil=False,
        boil_step=3,
    )
    defaults.update(overrides)
    props = [_make_prop(k, is_array=isinstance(v, tuple)) for k, v in defaults.items()]
    defaults["bl_rna"] = SimpleNamespace(properties=props)
    return SimpleNamespace(**defaults)


class _FakeJob:
    instances: list["_FakeJob"] = []

    def __init__(self, capture, cam, st, width, height):
        self.capture = capture
        self.duration = 0.0
        self.cam = cam
        self.st = st
        self.width = width
        self.height = height
        self.transparent = bool(st.transparent)
        self.image = None
        self.done = False
        self.cancelled = False
        _FakeJob.instances.append(self)

    def cancel(self) -> None:
        self.cancelled = True


class _FakeEngine:
    def __init__(self, ptr: int, alive: bool = True) -> None:
        self._ptr = ptr
        self.alive = alive
        self.redraws = 0

    def tag_redraw(self) -> None:
        if not self.alive:
            raise ReferenceError("engine freed")
        self.redraws += 1

    def as_pointer(self) -> int:
        if not self.alive:
            raise ReferenceError("engine freed")
        return self._ptr


def _bind_engine_methods(engine_cls, fake: _FakeEngine):
    for name in ("_engine_token", "_viewport", "view_update", "view_draw", "_poll"):
        setattr(fake, name, getattr(engine_cls, name).__get__(fake, fake.__class__))
    return fake


def _make_rig(
    bpy_mod,
    *,
    ptr_base: int = 1000,
    engine_id: str = "OPENBRUSH",
    preview: bool = True,
    gp_blender_rendering: bool = True,
):
    st = _make_openbrush_settings(viewport_material_preview=preview)
    scene = SimpleNamespace(
        openbrush=st,
        render=SimpleNamespace(film_transparent=False, engine=engine_id, fps=24, fps_base=1.0),
        frame_current=1,
        frame_start=1,
        as_pointer=lambda: ptr_base + 1,
    )
    view_layer = SimpleNamespace(name="ViewLayer", use_grease_pencil=True)
    rv3d = SimpleNamespace(
        view_matrix=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        window_matrix=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        as_pointer=lambda: ptr_base + 2,
    )
    region = SimpleNamespace(type='WINDOW', width=640, height=360, data=rv3d)
    ob_vp = SimpleNamespace(gp_blender_rendering=gp_blender_rendering, gp_suppressed=False)
    shading = SimpleNamespace(type='RENDERED', openbrush=ob_vp)
    space = SimpleNamespace(
        type='VIEW_3D',
        shading=shading,
        show_object_viewport_grease_pencil=True,
        region_quadviews=[],
        region_3d=rv3d,
        as_pointer=lambda: ptr_base + 3,
    )
    area = SimpleNamespace(
        type='VIEW_3D',
        spaces=SimpleNamespace(active=space),
        regions=[region],
        redraws=0,
    )
    area.spaces = _SpaceList(space)
    area.tag_redraw = lambda: setattr(area, "redraws", area.redraws + 1)
    screen = SimpleNamespace(areas=[area], as_pointer=lambda: ptr_base + 4)
    window = SimpleNamespace(scene=scene, view_layer=view_layer, screen=screen)
    bpy_mod.context.window_manager.windows = [window]
    bpy_mod.data.screens = [screen]
    context = SimpleNamespace(region=region, region_data=rv3d, space_data=space, screen=screen)
    depsgraph = SimpleNamespace(scene=scene, view_layer=view_layer, updates=[])
    bpy_mod.context.evaluated_depsgraph_get = lambda: depsgraph
    return SimpleNamespace(
        scene=scene,
        st=st,
        view_layer=view_layer,
        rv3d=rv3d,
        region=region,
        ob_vp=ob_vp,
        shading=shading,
        space=space,
        area=area,
        screen=screen,
        window=window,
        context=context,
        depsgraph=depsgraph,
    )


class _SpaceList(list):
    def __init__(self, active):
        super().__init__([active])
        self.active = active


def _scene_update():
    return SimpleNamespace(id=SimpleNamespace(id_type='SCENE'))


def _screen_update():
    return SimpleNamespace(id=SimpleNamespace(id_type='SCREEN'))


def _mesh_update(name="Cube"):
    orig = SimpleNamespace(name_full=name)
    return SimpleNamespace(id=SimpleNamespace(id_type='MESH', original=orig, name_full=name))


def _orbit(rv3d, dx: float):
    rv3d.view_matrix = [[1, 0, 0, dx], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def _px(val: float = 0.5) -> np.ndarray:
    return np.full((2, 2, 4), val, dtype=np.float32)


class TestViewportMaterialPreview(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bpy, cls.timers, cls.handlers, cls._saved_mods = _install_bpy_stubs()
        spec = importlib.util.spec_from_file_location(
            PKG_NAME,
            os.path.join(ROOT, "__init__.py"),
            submodule_search_locations=[ROOT],
        )
        cls.pkg = importlib.util.module_from_spec(spec)
        sys.modules[PKG_NAME] = cls.pkg
        spec.loader.exec_module(cls.pkg)
        cls.engine = cls.pkg.engine

    @classmethod
    def tearDownClass(cls) -> None:
        for name, mod in cls._saved_mods.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod

    def setUp(self) -> None:
        self.engine._clear_viewports()
        self.timers.pending.clear()
        for lst in (
            self.handlers.depsgraph_update_post,
            self.handlers.frame_change_post,
            self.handlers.load_pre,
            self.handlers.load_post,
            self.handlers.save_pre,
            self.handlers.save_post,
        ):
            lst.clear()
        _FakeSpaceView3D.handlers.clear()
        self.engine._draw_handler = None
        _FakeJob.instances.clear()
        self.engine.register()
        self.timers.pending.clear()  # skip deferred _startup_sync

        self.clock = [10.0]
        self.capture_calls = []

        def fake_capture(dg, st, use_gpencil=True, cache=None, dirty=None):
            self.capture_calls.append((int(st.frame), bool(use_gpencil), None if dirty is None else set(dirty)))
            return SimpleNamespace(tag=f"cap_{len(self.capture_calls)}")

        # How long a live frame takes, and what was drawn live
        self.live_time = 1.0
        self.live_frames = []

        def fake_render(capture, cam, st, width, height, *, want_depth, check):
            check()
            self.clock[0] += self.live_time
            check()
            self.live_frames.append(capture)
            return _px(0.1 * len(self.live_frames)), None

        self.patches = [
            mock.patch.object(self.engine.renderer_mod, "has_wgpu", return_value=True),
            mock.patch.object(self.engine.renderer_mod, "render_frame", side_effect=fake_render),
            mock.patch.object(self.engine.renderer_mod, "shutdown"),
            mock.patch.object(self.engine, "_ViewportJob", _FakeJob),
            mock.patch.object(self.engine.scene_graph, "capture_scene", side_effect=fake_capture),
            mock.patch.object(
                self.engine.scene_graph,
                "viewport_camera",
                side_effect=lambda *args: SimpleNamespace(name="cam"),
            ),
            mock.patch.object(self.engine.time, "perf_counter", side_effect=lambda: self.clock[0]),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.engine._clear_viewports()
        self.engine.unregister()

    def _new_engine(self, ptr: int = 5000):
        return _bind_engine_methods(self.engine.OpenBrushRenderEngine, _FakeEngine(ptr))

    def _initial_render(self, rig, eng):
        rig.depsgraph.updates = []
        eng.view_update(rig.context, rig.depsgraph)
        eng.view_draw(rig.context, rig.depsgraph)
        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        eng.view_draw(rig.context, rig.depsgraph)
        self.assertEqual(rig.shading.type, 'RENDERED')
        self.assertEqual(len(_FakeJob.instances), 1)
        job = _FakeJob.instances[-1]
        job.image = _px(0.2)
        job.done = True
        eng.view_draw(rig.context, rig.depsgraph)
        return self.engine._viewports[rig.rv3d.as_pointer()]

    def test_initial_entry_does_not_drop_to_material(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        self._initial_render(rig, eng)
        self.timers.run_all_once()
        self.assertEqual(rig.shading.type, 'RENDERED')
        self.assertFalse(self.engine.is_viewport_suspended(rig.space))

    def test_sun_edits_reuse_strokes_without_dropping_to_material(self):
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)
        old = view.capture
        old.gpencil = [object()]
        rig.depsgraph.updates = [SimpleNamespace(id=SimpleNamespace(id_type="OBJECT", type="LIGHT"))]
        with mock.patch.object(self.engine.scene_graph, "brush_lighting", return_value="edited"):
            eng.view_update(rig.context, rig.depsgraph)
            self.clock[0] += 0.001
            eng.view_draw(rig.context, rig.depsgraph)
        self.assertFalse(view.pending_drop)
        self.assertEqual(len(self.capture_calls), 1)
        self.assertIs(view.job.capture.gpencil, old.gpencil)
        self.assertEqual(view.job.capture.lighting, "edited")
        self.assertFalse(hasattr(old, "lighting"))

    def test_scene_edit_drops_debounces_folds_dirty_and_restores(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)
        self.assertEqual(len(self.capture_calls), 1)

        rig.depsgraph.updates = [_mesh_update("Cube")]
        eng.view_update(rig.context, rig.depsgraph)
        self.assertTrue(view.pending_drop)
        self.assertIsNone(view.capture)
        self.assertIn("Cube", view.capture_dirty)
        self.assertEqual(rig.shading.type, 'RENDERED')

        self.timers.run_due(1)
        self.assertEqual(rig.shading.type, 'MATERIAL')
        self.assertTrue(view.suspended)
        self.assertFalse(view.pending_drop)
        eng.alive = False

        self.timers.run_all_once()
        self.assertFalse(view.polling)
        self.assertTrue(view.suspended)

        self.clock[0] += 0.1
        rig.depsgraph.updates = [_mesh_update("Sphere")]
        self.engine._on_depsgraph_update(rig.scene, rig.depsgraph)
        self.assertIn("Cube", view.capture_dirty)
        self.assertIn("Sphere", view.capture_dirty)
        self.assertIsNone(view.capture)
        self.timers.run_due(1)
        self.assertEqual(rig.shading.type, 'MATERIAL')
        self.assertEqual(len(_FakeJob.instances), 1)

        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        self.assertEqual(len(self.capture_calls), 2)
        self.assertEqual(self.capture_calls[-1][2], {"Cube", "Sphere"})
        job2 = _FakeJob.instances[-1]

        job2.image = _px(0.6)
        job2.done = False
        self.engine._monitor_suspended()
        self.assertEqual(rig.shading.type, 'RENDERED')
        self.assertFalse(view.suspended)
        self.assertTrue(view.restoring)
        self.assertIs(view.image, job2.image)

        eng2 = self._new_engine(5001)
        rig.depsgraph.updates = []
        eng2.view_update(rig.context, rig.depsgraph)
        self.assertFalse(view.restoring)
        self.assertFalse(view.pending_drop)
        eng2.view_draw(rig.context, rig.depsgraph)
        self.assertFalse(job2.cancelled)
        self.assertTrue(view.polling)
        self.assertEqual(len(self.capture_calls), 2)

    def test_camera_orbit_drops_reuses_capture_and_restores(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)
        cached_cap = view.capture
        self.assertEqual(len(self.capture_calls), 1)

        _orbit(rig.rv3d, 1.5)
        eng.view_draw(rig.context, rig.depsgraph)
        self.assertTrue(view.pending_drop)
        self.assertIs(view.capture, cached_cap)
        self.timers.run_due(1)
        self.assertEqual(rig.shading.type, 'MATERIAL')
        self.assertTrue(view.suspended)
        eng.alive = False

        self.clock[0] += 0.1
        _orbit(rig.rv3d, 3.0)
        self.engine._monitor_suspended()
        self.assertEqual(len(_FakeJob.instances), 1)

        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        self.assertEqual(len(self.capture_calls), 1)  # reused cached capture
        job2 = _FakeJob.instances[-1]
        self.assertIs(job2.capture, cached_cap)

        job2.image = _px(0.4)
        job2.done = False
        self.engine._monitor_suspended()
        self.assertEqual(rig.shading.type, 'RENDERED')
        self.assertFalse(view.suspended)
        self.assertEqual(len(self.capture_calls), 1)

    def test_quick_camera_moves_are_drawn_live(self) -> None:
        for preview in (True, False):
            with self.subTest(preview=preview):
                self.engine._clear_viewports()
                _FakeJob.instances.clear()
                self.live_frames.clear()
                rig = _make_rig(self.bpy, preview=preview)
                eng = self._new_engine()
                view = self._initial_render(rig, eng)
                self.live_time = 0.02
                for i in range(1, 4):
                    _orbit(rig.rv3d, i)
                    eng.view_draw(rig.context, rig.depsgraph)
                    self.assertEqual(len(self.live_frames), i)
                    self.assertAlmostEqual(float(view.image[0, 0, 0]), 0.1 * i, places=5)
                    self.assertFalse(view.dirty)
                    self.timers.run_all_once()
                    self.assertEqual(rig.shading.type, 'RENDERED')
                self.assertTrue(all(c is view.capture for c in self.live_frames))
                self.assertEqual(len(_FakeJob.instances), 1)

                # A scene edit isn't drawn live, even with the camera moving
                rig.depsgraph.updates = [_mesh_update()]
                eng.view_update(rig.context, rig.depsgraph)
                _orbit(rig.rv3d, 9)
                eng.view_draw(rig.context, rig.depsgraph)
                self.assertEqual(len(self.live_frames), 3)
                self.timers.run_all_once()
                self.assertEqual(rig.shading.type, 'MATERIAL' if preview else 'RENDERED')

    def test_slow_camera_moves_stop_being_live(self) -> None:
        rig = _make_rig(self.bpy, preview=False)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)
        for duration, live in ((0.5, False), (0.02, True)):
            _orbit(rig.rv3d, duration)
            eng.view_draw(rig.context, rig.depsgraph)  # Too slow, so waits for the camera to stop
            self.assertTrue(view.dirty)
            self.assertFalse(view.live)
            self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
            eng.view_draw(rig.context, rig.depsgraph)
            job = _FakeJob.instances[-1]
            job.image, job.duration, job.done = _px(), duration, True
            eng.view_draw(rig.context, rig.depsgraph)
            self.assertEqual(view.live, live)
        self.assertEqual(self.live_frames, [])

    def test_settings_edit_stays_in_rendered(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.depsgraph.updates = [_scene_update()]
        rig.st.scene_scale = 5.0
        eng.view_update(rig.context, rig.depsgraph)
        eng.view_draw(rig.context, rig.depsgraph)
        self.assertFalse(view.pending_drop)
        self.assertFalse(view.suspended)
        self.timers.run_all_once()
        self.assertEqual(rig.shading.type, 'RENDERED')

    def test_frame_change_drops_and_handler_resets_debounce(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.scene.frame_current = 2
        eng.view_draw(rig.context, rig.depsgraph)
        self.assertTrue(view.pending_drop)
        self.timers.run_due(1)
        self.assertEqual(rig.shading.type, 'MATERIAL')
        self.assertTrue(view.suspended)

        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._on_frame_change(rig.scene, rig.depsgraph)
        self.assertIsNone(view.capture)
        self.assertIsNone(view.capture_dirty)
        self.engine._monitor_suspended()
        self.assertEqual(len(_FakeJob.instances), 1)

        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        self.assertEqual(len(_FakeJob.instances), 2)
        self.assertEqual(len(self.capture_calls), 2)

    def test_manual_shading_override_while_suspended_cancels_without_restoring(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.depsgraph.updates = [_mesh_update()]
        eng.view_update(rig.context, rig.depsgraph)
        self.timers.run_due(1)
        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        job2 = _FakeJob.instances[-1]

        rig.shading.type = 'SOLID'
        res = self.engine._monitor_suspended()
        self.assertIsNone(res)
        self.assertTrue(job2.cancelled)
        self.assertFalse(view.suspended)
        self.assertEqual(rig.shading.type, 'SOLID')

    def test_manual_solid_to_rendered_reentry_does_not_spuriously_drop(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.shading.type = 'SOLID'
        view.suspended = False
        view.restoring = False
        eng.alive = False

        rig.shading.type = 'RENDERED'
        eng2 = self._new_engine(5002)
        rig.depsgraph.updates = []
        eng2.view_update(rig.context, rig.depsgraph)
        eng2.view_draw(rig.context, rig.depsgraph)
        self.assertFalse(view.pending_drop)
        self.assertFalse(view.suspended)
        self.assertEqual(rig.shading.type, 'RENDERED')

    def test_disabling_toggle_while_suspended_restores_rendered(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.depsgraph.updates = [_mesh_update()]
        eng.view_update(rig.context, rig.depsgraph)
        self.timers.run_due(1)
        self.assertEqual(rig.shading.type, 'MATERIAL')

        rig.st.viewport_material_preview = False
        res = self.engine._monitor_suspended()
        self.assertIsNone(res)
        self.assertFalse(view.suspended)
        self.assertEqual(rig.shading.type, 'RENDERED')

    def test_switching_engine_while_suspended_cancels_and_leaves_shading(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.depsgraph.updates = [_mesh_update()]
        eng.view_update(rig.context, rig.depsgraph)
        self.timers.run_due(1)
        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        job2 = _FakeJob.instances[-1]

        rig.scene.render.engine = 'CYCLES'
        res = self.engine._monitor_suspended()
        self.assertIsNone(res)
        self.assertTrue(job2.cancelled)
        self.assertFalse(view.suspended)
        self.assertEqual(rig.shading.type, 'MATERIAL')

    def test_quad_view_does_not_auto_drop(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        rig.space.region_quadviews = [object(), object(), object(), object()]
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.depsgraph.updates = [_mesh_update()]
        eng.view_update(rig.context, rig.depsgraph)
        self.assertFalse(view.pending_drop)
        self.assertEqual(rig.shading.type, 'RENDERED')

        _orbit(rig.rv3d, 2.0)
        eng.view_draw(rig.context, rig.depsgraph)
        self.assertFalse(view.pending_drop)
        self.assertEqual(rig.shading.type, 'RENDERED')

    def test_gp_blender_rendering_off_coordinates_with_material_preview(self) -> None:
        rig = _make_rig(self.bpy, preview=True, gp_blender_rendering=False)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)
        self.assertTrue(self.capture_calls[-1][1])  # use_gp=True even before first sync

        # Suppress Blender's GP overlay while in RENDERED
        self.engine.sync_viewport_gp_all()
        self.timers.unregister(self.engine._deferred_viewport_gp_sync)
        self.assertFalse(rig.space.show_object_viewport_grease_pencil)
        self.assertTrue(rig.ob_vp.gp_suppressed)

        # Orbit drops to MATERIAL; _drop() synchronously restores Blender's GP preview
        _orbit(rig.rv3d, 1.0)
        eng.view_draw(rig.context, rig.depsgraph)
        self.timers.run_due(1)
        self.assertEqual(rig.shading.type, 'MATERIAL')
        self.assertTrue(rig.space.show_object_viewport_grease_pencil)
        self.assertFalse(rig.ob_vp.gp_suppressed)

        # Background job while suspended still captures Open Brush GP strokes (use_gp=True)
        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        self.assertEqual(len(_FakeJob.instances), 2)
        self.assertEqual(len(self.capture_calls), 1)  # reused cached capture with use_gp=True
        job2 = _FakeJob.instances[-1]
        job2.image = _px(0.5)
        job2.done = True
        self.engine._monitor_suspended()
        self.assertEqual(rig.shading.type, 'RENDERED')
        # _monitor_suspended() synchronously re-suppresses Blender's GP overlay on restore
        self.assertFalse(rig.space.show_object_viewport_grease_pencil)
        self.assertTrue(rig.ob_vp.gp_suppressed)
        self.assertFalse(self.engine._needs_viewport_gp_sync(rig.space, rig.scene, rig.view_layer))

        # Returning to RENDERED must NOT trigger a redundant job or re-drop on empty/SCREEN updates
        eng2 = self._new_engine(5004)
        eng2.view_update(rig.context, rig.depsgraph)
        eng2.view_draw(rig.context, rig.depsgraph)
        self.assertFalse(view.dirty)
        self.assertFalse(view.pending_drop)
        self.assertEqual(len(_FakeJob.instances), 2)

        rig.depsgraph.updates = []
        eng2.view_update(rig.context, rig.depsgraph)
        self.assertFalse(view.dirty)
        self.assertFalse(view.pending_drop)
        rig.depsgraph.updates = [_screen_update()]
        eng2.view_update(rig.context, rig.depsgraph)
        self.assertFalse(view.pending_drop)
        self.assertEqual(rig.shading.type, 'RENDERED')
        self.assertEqual(len(_FakeJob.instances), 2)

    def test_empty_and_screen_updates_do_not_drop_or_cancel_suspended(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)
        cached_cap = view.capture

        # Live engine ignores empty updates completely
        rig.depsgraph.updates = []
        eng.view_update(rig.context, rig.depsgraph)
        self.assertFalse(view.dirty)
        self.assertFalse(view.pending_drop)
        self.assertIs(view.capture, cached_cap)

        # SCREEN update does not drop to MATERIAL or clear capture
        rig.depsgraph.updates = [_screen_update()]
        eng.view_update(rig.context, rig.depsgraph)
        self.assertFalse(view.pending_drop)
        self.assertIs(view.capture, cached_cap)
        self.assertEqual(rig.shading.type, 'RENDERED')

        # Orbit to suspend and launch a job
        _orbit(rig.rv3d, 1.5)
        eng.view_draw(rig.context, rig.depsgraph)
        self.timers.run_due(1)
        self.assertTrue(view.suspended)
        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        job2 = _FakeJob.instances[-1]
        self.assertFalse(job2.cancelled)

        # Empty and SCREEN depsgraph updates while suspended must not cancel job2 or clear capture
        for updates in ([], [_screen_update()]):
            rig.depsgraph.updates = updates
            self.engine._on_depsgraph_update(rig.scene, rig.depsgraph)
            self.assertFalse(job2.cancelled)
            self.assertIs(view.capture, cached_cap)

    def test_view_draw_before_empty_view_update_on_restore_does_not_flicker(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.depsgraph.updates = [_mesh_update("Cube")]
        eng.view_update(rig.context, rig.depsgraph)
        self.timers.run_due(1)
        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        job2 = _FakeJob.instances[-1]
        job2.image = _px(0.6)
        job2.done = True
        self.engine._monitor_suspended()
        self.assertEqual(rig.shading.type, 'RENDERED')
        self.assertTrue(view.restoring)

        # Blender calls view_draw BEFORE an empty view_update on the new engine
        eng2 = self._new_engine(5005)
        eng2.view_draw(rig.context, rig.depsgraph)
        self.assertFalse(view.restoring)
        rig.depsgraph.updates = []
        eng2.view_update(rig.context, rig.depsgraph)
        self.assertFalse(view.pending_drop)
        self.assertFalse(view.dirty)
        self.assertEqual(rig.shading.type, 'RENDERED')

    def test_transparent_change_while_suspended_preserves_restored_image(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)
        self.assertFalse(view.transparent)

        rig.depsgraph.updates = [_mesh_update()]
        eng.view_update(rig.context, rig.depsgraph)
        self.timers.run_due(1)
        self.assertTrue(view.suspended)

        rig.scene.render.film_transparent = True
        self.engine._monitor_suspended()
        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        job2 = _FakeJob.instances[-1]
        self.assertTrue(job2.transparent)

        preview_px = _px(0.7)
        job2.image = preview_px
        job2.done = False
        self.engine._monitor_suspended()
        self.assertTrue(view.transparent)
        self.assertIs(view.image, preview_px)

        eng2 = self._new_engine(5003)
        eng2.view_update(rig.context, rig.depsgraph)
        eng2.view_draw(rig.context, rig.depsgraph)
        self.assertIs(view.image, preview_px)
        self.assertTrue(view.transparent)

    def test_cleanup_and_unregister(self) -> None:
        rig = _make_rig(self.bpy, preview=True)
        eng = self._new_engine()
        view = self._initial_render(rig, eng)

        rig.depsgraph.updates = [_mesh_update()]
        eng.view_update(rig.context, rig.depsgraph)
        self.timers.run_due(1)
        self.clock[0] += self.engine.VIEWPORT_DELAY + 0.05
        self.engine._monitor_suspended()
        job2 = _FakeJob.instances[-1]

        self.engine._on_load_pre()
        self.assertTrue(job2.cancelled)
        self.assertEqual(len(self.engine._viewports), 0)
        self.assertFalse(self.engine._monitor_active)

        self.engine.unregister()
        self.assertNotIn(self.engine._on_depsgraph_update, self.handlers.depsgraph_update_post)
        self.assertNotIn(self.engine._on_frame_change, self.handlers.frame_change_post)
        self.assertNotIn(self.engine._on_load_pre, self.handlers.load_pre)
        self.assertFalse(view.suspended)


if __name__ == "__main__":
    unittest.main()
