"""The render engine: final renders and the rendered 3D viewport."""

from __future__ import annotations

import itertools
import json
import threading
import time
import traceback
from copy import copy
from types import SimpleNamespace

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from gpu_extras.presets import draw_texture_2d

from . import renderer as renderer_mod
from . import scene_graph

VIEWPORT_DELAY = 0.2  # seconds the viewport must hold still before rendering
LIVE_FRAME_LIMIT = 0.1  # seconds a frame can take and still be drawn while the camera moves
SUSPENDED_POLL_INTERVAL = 0.05  # seconds between checks while dropped to Material Preview

_MSGBUS_OWNER = object()
_draw_handler = None
_syncing_gp = False
_syncing_vg_bridge = False
_viewports: dict[int, "_Viewport"] = {}

VG_BRIDGE_MOD_NAME = ".OpenBrush_VG"
VG_BRIDGE_TREE_NAME = ".OpenBrush_VG_Tree"
VG_BRIDGE_SIG_PROP = "openbrush_vg_sig"
_engine_tokens = itertools.count(1)
_monitor_active = False


_NON_SCENE_ID_TYPES = frozenset({'SCENE', 'SCREEN', 'WORKSPACE', 'WINDOWMANAGER'})


def _is_scene_content_update(update) -> bool:
    id_ = getattr(update, "id", None)
    if id_ is None:
        return False
    id_type = getattr(id_, "id_type", None)
    if id_type is not None:
        return id_type not in _NON_SCENE_ID_TYPES
    for cls_name in ("Scene", "Screen", "WorkSpace", "WindowManager"):
        cls = getattr(bpy.types, cls_name, None)
        if cls is not None and isinstance(id_, cls):
            return False
    return True


def _lighting_only(updates, scene):
    """Light edits need new uniforms, not new captured strokes or a preview switch."""
    world = getattr(scene, "world", None)
    tree = getattr(world, "node_tree", None)
    for update in updates:
        if not _is_scene_content_update(update):
            continue
        obj = update.id
        if getattr(obj, "id_type", None) in {"LIGHT", "WORLD"} or getattr(obj, "type", None) == "LIGHT":
            continue
        if tree and getattr(obj, "original", obj) == tree.original:
            continue
        return False
    return True


def _sync_viewport_gp_one(space, scene, view_layer=None) -> None:
    global _syncing_gp
    if _syncing_gp:
        return
    _syncing_gp = True
    try:
        sync_viewport_gp(space, scene, view_layer)
    finally:
        _syncing_gp = False


def _viewport_id(context) -> int | None:
    if context is None:
        return None
    rv3d = getattr(context, "region_data", None)
    if rv3d is not None:
        return rv3d.as_pointer()
    space = getattr(context, "space_data", None)
    if space is not None:
        r3d = getattr(space, "region_3d", None)
        if r3d is not None:
            return r3d.as_pointer()
        return space.as_pointer()
    return None


def is_viewport_suspended(space) -> bool:
    """True when the given SpaceView3D is temporarily dropped to Material Preview."""
    if space is None:
        return False
    space_ptr = space.as_pointer()
    return any((v.suspended or v.pending_drop) and v.space_ptr == space_ptr for v in _viewports.values())


def _can_use_material_preview(space, scene) -> bool:
    return bool(
        space is not None
        and not getattr(space, "region_quadviews", None)
        and scene.openbrush.viewport_material_preview
        and renderer_mod.has_wgpu()
    )


def _viewport_use_gp(view_layer, space, st, *, suspended: bool = False) -> bool:
    if not (st.use_gpencil and getattr(view_layer, "use_grease_pencil", True)):
        return False
    if _gp_blender_rendering(space):
        return False
    if suspended:
        return True
    ob_vp = _viewport_settings(space)
    if ob_vp is not None and not ob_vp.gp_suppressed:
        return True
    return not getattr(space, "show_object_viewport_grease_pencil", True)


def _viewport_keys(scene, view_layer, space, region, rv3d, st, *, suspended: bool = False):
    use_gp = _viewport_use_gp(view_layer, space, st, suspended=suspended)
    settings_key = (
        tuple(sorted((k, v) for k, v in vars(st).items() if k != "viewport_material_preview")),
        use_gp,
        _gp_blender_rendering(space),
    )
    camera_key = (
        region.width,
        region.height,
        tuple(map(tuple, rv3d.view_matrix)),
        tuple(map(tuple, rv3d.window_matrix)),
    )
    return settings_key, camera_key, use_gp


def _find_viewport_target(space_ptr: int, rv3d_ptr: int):
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return None
    for window in wm.windows:
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            space = area.spaces.active
            if space is None or space.as_pointer() != space_ptr:
                continue
            for region in area.regions:
                if region.type != 'WINDOW':
                    continue
                rv3d = getattr(region, "data", None)
                if rv3d is not None and rv3d.as_pointer() == rv3d_ptr:
                    return window, area, space, region, rv3d
            if not getattr(space, "region_quadviews", None):
                r3d = getattr(space, "region_3d", None)
                if r3d is not None:
                    for region in area.regions:
                        if region.type == 'WINDOW':
                            return window, area, space, region, r3d
    return None


def _restore_detached_space(space_ptr: int) -> None:
    if space_ptr is None:
        return
    for screen in getattr(bpy.data, "screens", ()):
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            space = area.spaces.active
            if space is not None and space.as_pointer() == space_ptr:
                if space.shading.type == 'MATERIAL':
                    space.shading.type = 'RENDERED'
                return


def _clear_viewports() -> None:
    global _monitor_active
    for view in list(_viewports.values()):
        view.cancel()
        view.suspended = False
        view.pending_drop = False
        view.restoring = False
    _viewports.clear()
    _monitor_active = False


def _ensure_monitor() -> None:
    global _monitor_active
    if _monitor_active:
        return
    _monitor_active = True
    if not bpy.app.timers.is_registered(_monitor_suspended):
        bpy.app.timers.register(_monitor_suspended, first_interval=SUSPENDED_POLL_INTERVAL)


def _schedule_drop_to_material(view: "_Viewport", space, scene) -> None:
    if view.pending_drop or view.suspended:
        return
    view.pending_drop = True
    view.space_ptr = space.as_pointer()
    view.scene_ptr = scene.as_pointer()

    def _drop():
        view.pending_drop = False
        if view not in _viewports.values():
            return None
        target = _find_viewport_target(view.space_ptr, view.rv3d_ptr)
        if target is None:
            return None
        window, area, sp, _region, _rv3d = target
        sc = window.scene
        if (
            sc.render.engine != OpenBrushRenderEngine.bl_idname
            or not _can_use_material_preview(sp, sc)
            or sp.shading.type != 'RENDERED'
        ):
            return None
        view.suspended = True
        view.engine_token = None
        view.scene_ptr = sc.as_pointer()
        sp.shading.type = 'MATERIAL'
        _sync_viewport_gp_one(sp, sc, window.view_layer)
        area.tag_redraw()
        _ensure_monitor()
        return None

    bpy.app.timers.register(_drop, first_interval=0.0)


def _monitor_suspended():
    global _monitor_active
    try:
        for _key, view in list(_viewports.items()):
            if not view.suspended:
                continue
            target = _find_viewport_target(view.space_ptr, view.rv3d_ptr)
            if target is None:
                view.cancel()
                view.suspended = False
                _restore_detached_space(view.space_ptr)
                continue
            window, area, space, region, rv3d = target
            scene = window.scene
            view.scene_ptr = scene.as_pointer()

            if scene.render.engine != OpenBrushRenderEngine.bl_idname or not renderer_mod.has_wgpu():
                view.cancel()
                view.suspended = False
                continue
            if space.shading.type != 'MATERIAL':
                view.cancel()
                view.suspended = False
                continue
            if not scene.openbrush.viewport_material_preview or getattr(space, "region_quadviews", None):
                view.suspended = False
                view.restoring = False
                space.shading.type = 'RENDERED'
                _sync_viewport_gp_one(space, scene, window.view_layer)
                area.tag_redraw()
                continue

            st = frame_settings(scene)
            settings_key, camera_key, _use_gp = _viewport_keys(
                scene, window.view_layer, space, region, rv3d, st, suspended=True
            )
            now = time.perf_counter()
            if settings_key != view.settings_key or camera_key != view.camera_key:
                view.settings_key = settings_key
                view.camera_key = camera_key
                view.frame = int(st.frame)
                view.dirty = True
                view.changed = now
                view.cancel()

            if view.dirty:
                view.cancel()
                if now - view.changed >= VIEWPORT_DELAY:
                    with bpy.context.temp_override(
                        window=window, scene=scene, view_layer=window.view_layer
                    ):
                        depsgraph = bpy.context.evaluated_depsgraph_get()
                    view.dirty = False
                    view.job = _viewport_job(depsgraph, region, rv3d, space, view, suspended=True)

            if not view.dirty and view.job is not None and (view.job.image is not None or view.job.done):
                view.use_job_image()
                view.suspended = False
                view.restoring = True
                space.shading.type = 'RENDERED'
                _sync_viewport_gp_one(space, scene, window.view_layer)
                area.tag_redraw()
    except Exception:
        traceback.print_exc()

    if any(v.suspended for v in _viewports.values()):
        return SUSPENDED_POLL_INTERVAL
    _monitor_active = False
    return None


@persistent
def _on_depsgraph_update(scene, depsgraph):
    if _syncing_gp or _syncing_vg_bridge:
        return
    if _needs_gp_vg_sync():
        _schedule_gp_vg_sync()
    scene_ptr = scene.as_pointer()
    updates = getattr(depsgraph, "updates", ())
    if not updates or not any(_is_scene_content_update(u) for u in updates):
        return
    now = time.perf_counter()
    for view in _viewports.values():
        if view.suspended and view.scene_ptr == scene_ptr:
            view.capture_dirty = scene_graph.collect_updates(depsgraph, view.capture_dirty)
            view.capture = None
            view.dirty = True
            view.changed = now
            view.cancel()


@persistent
def _on_frame_change(scene, depsgraph=None):
    scene_ptr = scene.as_pointer()
    now = time.perf_counter()
    for view in _viewports.values():
        if view.suspended and view.scene_ptr == scene_ptr:
            view.capture = None
            view.capture_dirty = None
            view.dirty = True
            view.changed = now
            view.cancel()


@persistent
def _on_load_pre(_dummy=None):
    _clear_viewports()


class Cancelled(Exception):
    pass


def imported_sky(scene):
    """Snapshot the importer's World nodes before handing the frame to wgpu."""
    world = getattr(scene, "world", None)
    if not world or not world.node_tree:
        return None
    nodes = world.node_tree.nodes
    axis = next((n for n in nodes if n.type == 'VECT_MATH' and n.get("open_brush_sky_axis")), None)
    ramp = next((n for n in nodes if n.type == 'VALTORGB' and n.get("open_brush_sky_ramp")), None)
    if axis is None or ramp is None:
        return None
    stops = tuple(tuple(ramp.color_ramp.evaluate(i / 8)) for i in range(9))
    return tuple(axis.inputs[1].default_value), stops


def frame_settings(scene):
    """Snapshot scene.openbrush plus timing and film transparency."""
    st = scene_graph.snapshot(scene.openbrush)
    st.transparent = bool(scene.render.film_transparent)
    st.sky = imported_sky(scene) if st.use_imported_sky and not st.transparent else None
    if st.sky:
        st.background_color = st.sky[1][4][:3]
    st.frame = int(scene.frame_current)
    fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
    elapsed = (st.frame - int(scene.frame_start)) / max(fps, 1e-6)
    st.shader_time = elapsed * float(st.time_scale) + float(st.time_offset)
    st.boil_frame = st.frame // max(1, int(st.boil_step)) if st.boil else 0
    return st


class OpenBrushRenderEngine(bpy.types.RenderEngine):
    """Renders Blender scenes with Open Brush stroke geometry and WGSL shaders."""

    bl_idname = "OPENBRUSH"
    bl_label = "Open Brush"
    bl_use_preview = False
    bl_use_postprocess = True
    bl_use_shading_nodes_custom = False
    bl_use_eevee_viewport = True

    # ---------------------------------------------------------------- final render

    def render(self, depsgraph):
        if not renderer_mod.has_wgpu():
            self.report(
                {'ERROR'},
                "Open Brush: wgpu is not installed. Click 'Install GPU Support (wgpu)' in Add-on Preferences.",
            )
            return

        scene = depsgraph.scene
        r = scene.render
        scale = r.resolution_percentage / 100.0
        width = max(1, int(r.resolution_x * scale))
        height = max(1, int(r.resolution_y * scale))
        x0, y0, x1, y1 = 0, 0, width, height
        if r.use_border:
            x0 = int(r.border_min_x * width)
            x1 = int(r.border_max_x * width)
            y0 = int(r.border_min_y * height)
            y1 = int(r.border_max_y * height)
        if x1 <= x0 or y1 <= y0:
            return

        cam_obj = self.camera_override or scene.camera
        if cam_obj is None:
            self.report({'ERROR'}, "Open Brush: the scene has no camera")
            return
        cam_obj = cam_obj.evaluated_get(depsgraph)
        st = frame_settings(scene)

        def check():
            if self.test_break():
                raise Cancelled

        last = [0.0]

        def progress(fraction, label):
            now = time.perf_counter()
            if now - last[0] > 0.1 or fraction in (0.0, 1.0):
                last[0] = now
                self.update_progress(fraction)
                self.update_stats("", label)

        view_layer = depsgraph.view_layer_eval.name
        result = self.begin_result(0, 0, x1 - x0, y1 - y0, layer=view_layer)
        finished = False
        try:
            self.update_stats("", "Reading the scene")
            use_gp = scene_graph.gpencil_enabled(depsgraph, st)
            capture = scene_graph.capture_scene(depsgraph, st, self.test_break, use_gpencil=use_gp)
            check()
            if use_gp:
                scene_graph.gpencil_suppress(depsgraph)
            cam = scene_graph.render_camera(scene, depsgraph, cam_obj, width, height, st.scene_scale)

            layer = result.layers[0]
            combined = layer.passes["Combined"]
            depth_pass = next((p for p in layer.passes if p.name in {"Depth", "Z"}), None)

            rgba, depth = renderer_mod.render_frame(
                capture,
                cam,
                st,
                width,
                height,
                want_depth=depth_pass is not None,
                check=check,
                progress=progress,
            )
            _set_pass(combined, rgba[y0:y1, x0:x1])
            if depth_pass is not None and depth is not None:
                _set_pass(depth_pass, depth[y0:y1, x0:x1])
            finished = True
        except Cancelled:
            pass
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, f"Open Brush: {exc}")
        finally:
            self.end_result(result, cancel=not finished and not self.test_break())

    def update_render_passes(self, scene=None, renderlayer=None):
        self.register_pass(scene, renderlayer, "Combined", 4, "RGBA", 'COLOR')
        if renderlayer is None:
            return
        if renderlayer.use_pass_z:
            name = "Depth" if bpy.app.version >= (4, 0, 0) else "Z"
            self.register_pass(scene, renderlayer, name, 1, "Z", 'VALUE')

    # ------------------------------------------------------------------- viewport

    def _engine_token(self) -> int:
        token = self.__dict__.get("_token")
        if token is None:
            token = self._token = next(_engine_tokens)
        return token

    def _viewport(self, context=None):
        vid = _viewport_id(context)
        if vid is not None:
            view = _viewports.get(vid)
            if view is None:
                view = _viewports[vid] = _Viewport()
            rv3d = getattr(context, "region_data", None)
            space = getattr(context, "space_data", None)
            if rv3d is not None:
                view.rv3d_ptr = rv3d.as_pointer()
            elif space is not None and getattr(space, "region_3d", None) is not None:
                view.rv3d_ptr = space.region_3d.as_pointer()
            if space is not None:
                view.space_ptr = space.as_pointer()
            return view
        view = self.__dict__.get("_view")
        if view is None:
            view = self._view = _Viewport()
        return view

    def view_update(self, context, depsgraph):
        view = self._viewport(context)
        token = self._engine_token()
        if view.restoring:
            view.restoring = False
            view.engine_token = token
            return
        if _syncing_gp:
            return
        updates = getattr(depsgraph, "updates", ())
        has_content_update = any(_is_scene_content_update(u) for u in updates)
        if has_content_update and view.capture is not None and _lighting_only(updates, depsgraph.scene):
            # A previous job can still be using the old snapshot.
            view.capture = copy(view.capture)
            view.capture.lighting = scene_graph.brush_lighting(depsgraph)
            view.dirty = True
            view.changed = time.perf_counter() - VIEWPORT_DELAY
            view.cancel()
            return
        if view.capture is None or has_content_update:
            view.capture_dirty = scene_graph.collect_updates(depsgraph, view.capture_dirty)
            view.capture = view.live_capture = None
        if not updates and view.capture is not None and view.engine_token == token:
            return
        view.dirty = True
        view.changed = time.perf_counter()
        view.cancel()
        space = getattr(context, "space_data", None)
        if has_content_update and view.engine_token == token and _can_use_material_preview(space, depsgraph.scene):
            _schedule_drop_to_material(view, space, depsgraph.scene)

    def view_draw(self, context, depsgraph):
        view = self._viewport(context)
        token = self._engine_token()
        if view.restoring:
            view.restoring = False
            view.engine_token = token
        is_live_engine = view.engine_token == token

        scene = depsgraph.scene
        region, rv3d, space = context.region, context.region_data, context.space_data
        gp_ui_key = (
            bool(space.show_object_viewport_grease_pencil),
            _gp_blender_rendering(space),
        )
        if view.gp_ui_key is not None and gp_ui_key != view.gp_ui_key and context.screen is not None:
            for area in context.screen.areas:
                if area.type == 'PROPERTIES':
                    area.tag_redraw()
        view.gp_ui_key = gp_ui_key

        st = frame_settings(scene)
        settings_key, camera_key, _use_gp = _viewport_keys(
            scene, depsgraph.view_layer, space, region, rv3d, st, suspended=False
        )
        now = time.perf_counter()
        should_drop = False
        if settings_key != view.settings_key:
            if is_live_engine and view.frame is not None and int(st.frame) != view.frame:
                should_drop = True
            view.settings_key = settings_key
            view.frame = int(st.frame)
            view.dirty = True
            view.changed = now
        if camera_key != view.camera_key:
            view.camera_key = camera_key
            if not _render_live(depsgraph, region, rv3d, space, view):
                if is_live_engine:
                    should_drop = True
                view.dirty = True
                view.changed = now

        if not is_live_engine:
            view.engine_token = token
            view.frame = int(st.frame)

        if _needs_viewport_gp_sync(space, scene, depsgraph.view_layer):
            _schedule_viewport_gp_sync()
        if _needs_gp_vg_sync():
            _schedule_gp_vg_sync()

        has_pkg = renderer_mod.has_wgpu()
        if should_drop and _can_use_material_preview(space, scene):
            view.cancel()
            _schedule_drop_to_material(view, space, scene)

        if view.dirty:
            view.cancel()
            if not view.pending_drop and has_pkg and now - view.changed >= VIEWPORT_DELAY:
                view.dirty = False
                view.job = _viewport_job(depsgraph, region, rv3d, space, view, suspended=False)
        if not view.pending_drop and ((view.dirty and has_pkg) or (view.job is not None and not view.job.done)):
            self._poll(view)
        view.use_job_image()

        if view.image is None or view.transparent != st.transparent:
            view.transparent = st.transparent
            view.image = _background_image(st.background_color, view.transparent)
        if view.texture_source is not view.image:
            view.texture = _texture(view.image)
            view.texture_source = view.image
        gpu.state.blend_set('ALPHA_PREMULT')
        draw_texture_2d(view.texture, (0, 0), region.width, region.height)
        gpu.state.blend_set('NONE')

    def _poll(self, view):
        if view.polling:
            return
        view.polling = True
        engine = self

        def tick():
            try:
                job = view.job
                done = job is None or job.done
                if view.dirty or (job is not None and job.image is not view.image):
                    engine.tag_redraw()
                else:
                    engine.as_pointer()
            except ReferenceError:
                view.polling = False
                if not view.suspended and not view.pending_drop:
                    view.cancel()
                return None
            if view.dirty or not done:
                return 0.1
            view.polling = False
            return None

        bpy.app.timers.register(tick, first_interval=0.1)


class _Viewport:
    """State for one 3D viewport, kept separate from the freed-able engine."""

    def __init__(self):
        self.job = None
        self.image = None
        self.texture = None
        self.texture_source = None
        self.transparent = None
        self.dirty = True
        self.camera_key = None
        self.settings_key = None
        self.gp_ui_key = None
        self.frame = None
        self.changed = 0.0
        self.polling = False
        self.space_ptr = None
        self.rv3d_ptr = None
        self.scene_ptr = None
        self.engine_token = None
        self.pending_drop = False
        self.suspended = False
        self.restoring = False
        # Scene capture reused across camera-only changes. capture_cache holds
        # per-instance records; capture_dirty names IDs changed since the last
        # capture (None = recapture everything).
        self.capture = None
        self.capture_key = None
        self.capture_cache = {}
        self.capture_dirty = None
        # The capture that finished rendering, and whether it's quick enough to
        # draw again on every camera move
        self.live_capture = None
        self.live = False

    def cancel(self):
        if self.job is not None:
            self.job.cancel()
            self.job = None

    def use_job_image(self):
        job = self.job
        if job is None or job.image is None or job.image is self.image:
            return
        self.image = job.image
        self.transparent = job.transparent
        # The first render of a capture also builds its strokes, so its time says
        # nothing about later ones. Try those live.
        self.live = job.capture is not self.live_capture or job.duration <= LIVE_FRAME_LIMIT
        self.live_capture = job.capture


def _capture_key(depsgraph, st, use_gp: bool):
    return (use_gp, bool(st.use_curves), depsgraph.view_layer.name, st.frame)


def _viewport_capture(depsgraph, st, use_gp: bool, view):
    """Return the scene capture, reusing records that have not changed."""
    key = _capture_key(depsgraph, st, use_gp)
    if key != view.capture_key:
        view.capture_key = key
        view.capture = None
        view.capture_dirty = None
    if view.capture is None:
        view.capture = scene_graph.capture_scene(
            depsgraph, st, use_gpencil=use_gp, cache=view.capture_cache, dirty=view.capture_dirty
        )
        view.capture_dirty = set()
    return view.capture


def _viewport_args(depsgraph, region, rv3d, space, view, *, suspended: bool = False):
    """Arguments for render_frame that show the scene in a viewport."""
    scene = depsgraph.scene
    st = frame_settings(scene)
    st.supersample = 1
    use_gp = _viewport_use_gp(depsgraph.view_layer, space, st, suspended=suspended)
    capture = _viewport_capture(depsgraph, st, use_gp, view)
    k = max(0.25, min(1.0, float(st.viewport_scale)))
    w = max(1, int(region.width * k))
    h = max(1, int(region.height * k))
    cam = scene_graph.viewport_camera(rv3d, w, h, st.scene_scale)
    return capture, cam, st, w, h


def _viewport_job(depsgraph, region, rv3d, space, view, *, suspended: bool = False):
    return _ViewportJob(*_viewport_args(depsgraph, region, rv3d, space, view, suspended=suspended))


def _render_live(depsgraph, region, rv3d, space, view) -> bool:
    """Draw the new camera position straight away, if only the camera changed and it's quick enough.

    Returns False if it wasn't, and the caller should render in the background.
    """
    st = frame_settings(depsgraph.scene)
    use_gp = _viewport_use_gp(depsgraph.view_layer, space, st)
    if (
        not view.live
        or view.capture is None
        or view.capture is not view.live_capture
        or view.capture_key != _capture_key(depsgraph, st, use_gp)
        or renderer_mod.is_busy()
    ):
        return False
    view.cancel()
    deadline = time.perf_counter() + LIVE_FRAME_LIMIT

    def check():
        if time.perf_counter() > deadline:
            raise Cancelled

    args = _viewport_args(depsgraph, region, rv3d, space, view)
    try:
        view.image, _ = renderer_mod.render_frame(*args, want_depth=False, check=check)
    except Cancelled:
        view.live = False
        return False
    except Exception:
        traceback.print_exc()
        view.live = False
        return False
    view.transparent = bool(args[2].transparent)
    view.dirty = False
    return True


class _ViewportJob:
    """Renders a captured scene snapshot on a background thread."""

    def __init__(self, *args):
        self.capture = args[0]
        self.duration = 0.0
        self.image = None
        self.transparent = bool(args[2].transparent) if len(args) > 2 else False
        self.done = False
        self._stop = threading.Event()
        threading.Thread(target=self._run, args=args, daemon=True, name="openbrush viewport").start()

    def cancel(self):
        self._stop.set()

    def _check(self):
        if self._stop.is_set():
            raise Cancelled

    def _run(self, capture, cam, st, width, height):
        start = time.perf_counter()
        try:
            rgba, _ = renderer_mod.render_frame(
                capture,
                cam,
                st,
                width,
                height,
                want_depth=False,
                check=self._check,
            )
            self.duration = time.perf_counter() - start
            self.image = rgba
        except Cancelled:
            pass
        except Exception:
            traceback.print_exc()
        self.done = True


def _background_image(color, transparent: bool) -> np.ndarray:
    out = np.zeros((1, 1, 4), dtype=np.float32)
    if not transparent:
        out[0, 0, :3] = color[:3]
        out[0, 0, 3] = 1.0
    return out


def _set_pass(render_pass, pixels: np.ndarray) -> None:
    render_pass.rect.foreach_set(np.ascontiguousarray(pixels, dtype=np.float32).ravel())


def _texture(pixels: np.ndarray):
    h, w = pixels.shape[:2]
    data = np.ascontiguousarray(pixels, dtype=np.float32).ravel()
    return gpu.types.GPUTexture((w, h), format='RGBA16F', data=gpu.types.Buffer('FLOAT', len(data), data))


def _viewport_settings(space):
    shading = getattr(space, "shading", None)
    return getattr(shading, "openbrush", None) if shading is not None else None


def _gp_blender_rendering(space) -> bool:
    ob_vp = _viewport_settings(space)
    return bool(ob_vp.gp_blender_rendering) if ob_vp is not None else False


def _want_suppress_gp(space, scene, view_layer=None) -> bool:
    if scene is None or scene.render.engine != 'OPENBRUSH':
        return False
    st = getattr(scene, "openbrush", None)
    if st is None or not st.use_gpencil:
        return False
    if view_layer is not None and not getattr(view_layer, "use_grease_pencil", True):
        return False
    shading = getattr(space, "shading", None)
    if shading is None or shading.type != 'RENDERED':
        return False
    return not _gp_blender_rendering(space)


def _needs_viewport_gp_sync(space, scene, view_layer=None) -> bool:
    if not hasattr(space, "show_object_viewport_grease_pencil"):
        return False
    ob_vp = _viewport_settings(space)
    if ob_vp is None:
        return False
    if _want_suppress_gp(space, scene, view_layer):
        return bool(space.show_object_viewport_grease_pencil)
    return bool(ob_vp.gp_suppressed)


def sync_viewport_gp(space, scene, view_layer=None) -> tuple[bool, bool]:
    """Synchronize ``show_object_viewport_grease_pencil`` for one 3D viewport.

    Returns ``(view_changed, ui_changed)``.
    """
    ob_vp = _viewport_settings(space)
    if ob_vp is None or not hasattr(space, "show_object_viewport_grease_pencil"):
        return (False, False)
    want = _want_suppress_gp(space, scene, view_layer)
    suppressed = bool(ob_vp.gp_suppressed)
    visible = bool(space.show_object_viewport_grease_pencil)
    if want:
        if not suppressed and visible:
            space.show_object_viewport_grease_pencil = False
            ob_vp.gp_suppressed = True
            return (True, False)
        if suppressed and visible:
            # User manually re-enabled Blender's GP eye icon in Rendered mode.
            ob_vp.gp_suppressed = False
            ob_vp.gp_blender_rendering = True
            return (False, True)
        return (False, False)
    if suppressed:
        ob_vp.gp_suppressed = False
        if not visible:
            space.show_object_viewport_grease_pencil = True
            return (True, False)
    return (False, False)


def _iter_viewport_spaces():
    if not hasattr(bpy.data, "screens"):
        return
    active_screens = {}
    wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        for window in wm.windows:
            scr = getattr(window, "screen", None)
            if scr is not None:
                active_screens[scr.as_pointer()] = (window.scene, window.view_layer)
    for screen in bpy.data.screens:
        win_info = active_screens.get(screen.as_pointer())
        for area in screen.areas:
            active_space = area.spaces.active if area.type == 'VIEW_3D' else None
            for space in area.spaces:
                if space.type != 'VIEW_3D' or not hasattr(space, "show_object_viewport_grease_pencil"):
                    continue
                if win_info is not None and area.type == 'VIEW_3D' and space == active_space:
                    yield screen, area, space, win_info[0], win_info[1]
                else:
                    yield screen, area, space, None, None


def sync_viewport_gp_all() -> bool:
    """Synchronize Grease Pencil viewport visibility across all 3D viewports."""
    global _syncing_gp
    if _syncing_gp or not hasattr(bpy.data, "screens"):
        return False
    _syncing_gp = True
    changed = False
    try:
        for screen, area, space, scene, view_layer in _iter_viewport_spaces():
            view_changed, ui_changed = sync_viewport_gp(space, scene, view_layer)
            if view_changed:
                changed = True
                area.tag_redraw()
            if ui_changed:
                changed = True
                for other in screen.areas:
                    if other.type == 'PROPERTIES':
                        other.tag_redraw()
    finally:
        _syncing_gp = False
    if _needs_gp_vg_sync():
        _schedule_gp_vg_sync()
    return changed


def on_gp_blender_rendering_changed(ob_vp) -> None:
    """Apply a user toggle of ``View3DShading.openbrush.gp_blender_rendering``."""
    global _syncing_gp
    if _syncing_gp or not hasattr(bpy.data, "screens"):
        return
    _syncing_gp = True
    try:
        for _screen, area, space, scene, view_layer in _iter_viewport_spaces():
            if _viewport_settings(space) != ob_vp:
                continue
            if ob_vp.gp_blender_rendering:
                space.show_object_viewport_grease_pencil = True
                ob_vp.gp_suppressed = False
                area.tag_redraw()
            elif _want_suppress_gp(space, scene, view_layer):
                space.show_object_viewport_grease_pencil = False
                ob_vp.gp_suppressed = True
                area.tag_redraw()
            elif ob_vp.gp_suppressed:
                space.show_object_viewport_grease_pencil = True
                ob_vp.gp_suppressed = False
                area.tag_redraw()
            break
    finally:
        _syncing_gp = False


def restore_suppressed_viewport_gp(redraw: bool = True) -> None:
    """Restore ``show_object_viewport_grease_pencil`` on any viewport Open Brush suppressed."""
    global _syncing_gp
    if _syncing_gp or not hasattr(bpy.data, "screens"):
        return
    _syncing_gp = True
    try:
        for screen in bpy.data.screens:
            for area in screen.areas:
                for space in area.spaces:
                    if space.type != 'VIEW_3D' or not hasattr(space, "show_object_viewport_grease_pencil"):
                        continue
                    ob_vp = _viewport_settings(space)
                    if ob_vp is not None and ob_vp.gp_suppressed:
                        ob_vp.gp_suppressed = False
                        if not space.show_object_viewport_grease_pencil:
                            space.show_object_viewport_grease_pencil = True
                            if redraw:
                                area.tag_redraw()
    finally:
        _syncing_gp = False


def _gp_vg_sig(ob) -> tuple[tuple[int, str], ...]:
    return tuple((idx, name) for idx, name, _ in scene_graph.gp_vg_brush_entries(ob))


def _sig_str(sig) -> str:
    return json.dumps(sig)


def _openbrush_active() -> bool:
    return hasattr(bpy.data, "scenes") and any(
        sc.render.engine == OpenBrushRenderEngine.bl_idname for sc in bpy.data.scenes
    )


def _is_editable_gp_v3(ob) -> bool:
    return ob.type == 'GREASEPENCIL' and (ob.library is None or ob.override_library is not None)


def _find_vg_bridge_mod(ob):
    for mod in ob.modifiers:
        if mod.name == VG_BRIDGE_MOD_NAME and mod.type == 'NODES':
            return mod
    return None


def _needs_gp_vg_sync(force: bool = False) -> bool:
    if not (hasattr(bpy.data, "objects") and hasattr(bpy.data, "node_groups")):
        return False
    active = force or _openbrush_active()
    for ob in bpy.data.objects:
        if not _is_editable_gp_v3(ob):
            continue
        sig = _gp_vg_sig(ob) if active else ()
        mod = _find_vg_bridge_mod(ob)
        if not sig:
            if mod is not None:
                return True
            continue
        if mod is None:
            return True
        if (
            mod != ob.modifiers[-1]
            or not mod.show_viewport
            or not mod.show_render
            or not mod.show_in_editmode
        ):
            return True
        ng = getattr(mod, "node_group", None)
        if ng is None or ng.get(VG_BRIDGE_SIG_PROP) != _sig_str(sig):
            return True
    return False


def _get_or_create_vg_bridge_tree(sig):
    sig_s = _sig_str(sig)
    for ng in bpy.data.node_groups:
        if ng.type == 'GEOMETRY' and ng.get(VG_BRIDGE_SIG_PROP) == sig_s:
            return ng
    ng = bpy.data.node_groups.new(VG_BRIDGE_TREE_NAME, 'GeometryNodeTree')
    ng[VG_BRIDGE_SIG_PROP] = sig_s
    ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nin = ng.nodes.new('NodeGroupInput')
    nout = ng.nodes.new('NodeGroupOutput')

    best_w_node = ng.nodes.new('ShaderNodeValue')
    best_w_node.outputs[0].default_value = 0.0
    best_w = best_w_node.outputs[0]

    best_i_node = ng.nodes.new('FunctionNodeInputInt')
    best_i_node.integer = -1
    best_i = best_i_node.outputs[0]

    for vg_idx, vg_name in sig:
        n_attr = ng.nodes.new('GeometryNodeInputNamedAttribute')
        n_attr.data_type = 'FLOAT'
        n_attr.inputs["Name"].default_value = vg_name

        n_cmp = ng.nodes.new('FunctionNodeCompare')
        n_cmp.data_type = 'FLOAT'
        n_cmp.operation = 'GREATER_THAN'
        ng.links.new(n_attr.outputs["Attribute"], n_cmp.inputs["A"])
        ng.links.new(best_w, n_cmp.inputs["B"])

        n_sw_w = ng.nodes.new('GeometryNodeSwitch')
        n_sw_w.input_type = 'FLOAT'
        ng.links.new(n_cmp.outputs["Result"], n_sw_w.inputs["Switch"])
        ng.links.new(best_w, n_sw_w.inputs["False"])
        ng.links.new(n_attr.outputs["Attribute"], n_sw_w.inputs["True"])
        best_w = n_sw_w.outputs["Output"]

        n_idx = ng.nodes.new('FunctionNodeInputInt')
        n_idx.integer = int(vg_idx)

        n_sw_i = ng.nodes.new('GeometryNodeSwitch')
        n_sw_i.input_type = 'INT'
        ng.links.new(n_cmp.outputs["Result"], n_sw_i.inputs["Switch"])
        ng.links.new(best_i, n_sw_i.inputs["False"])
        ng.links.new(n_idx.outputs[0], n_sw_i.inputs["True"])
        best_i = n_sw_i.outputs["Output"]

    n_store = ng.nodes.new('GeometryNodeStoreNamedAttribute')
    n_store.data_type = 'INT'
    n_store.domain = 'POINT'
    n_store.inputs["Name"].default_value = scene_graph.VG_BRIDGE_ATTR
    ng.links.new(nin.outputs["Geometry"], n_store.inputs["Geometry"])
    ng.links.new(best_i, n_store.inputs["Value"])
    ng.links.new(n_store.outputs["Geometry"], nout.inputs["Geometry"])
    return ng


def _prune_unused_vg_bridge_trees() -> None:
    if not hasattr(bpy.data, "node_groups"):
        return
    for ng in list(bpy.data.node_groups):
        if ng.get(VG_BRIDGE_SIG_PROP) is not None and ng.users == 0:
            bpy.data.node_groups.remove(ng)


def sync_gp_vg_bridges(force: bool = False) -> bool:
    """Keep transient GPv3 Geometry Nodes vertex-group bridges in sync."""
    global _syncing_vg_bridge
    if _syncing_vg_bridge or not (hasattr(bpy.data, "objects") and hasattr(bpy.data, "node_groups")):
        return False
    if not _needs_gp_vg_sync(force=force):
        return False
    _syncing_vg_bridge = True
    changed = False
    try:
        active = force or _openbrush_active()
        for ob in bpy.data.objects:
            if not _is_editable_gp_v3(ob):
                continue
            sig = _gp_vg_sig(ob) if active else ()
            mod = _find_vg_bridge_mod(ob)
            if not sig:
                if mod is not None:
                    ob.modifiers.remove(mod)
                    changed = True
                continue
            if mod is None:
                mod = ob.modifiers.new(VG_BRIDGE_MOD_NAME, 'NODES')
                changed = True
            if not mod.show_viewport:
                mod.show_viewport = True
                changed = True
            if not mod.show_render:
                mod.show_render = True
                changed = True
            if not mod.show_in_editmode:
                mod.show_in_editmode = True
                changed = True
            mod.show_expanded = False
            if hasattr(mod, "use_pin_to_last"):
                mod.use_pin_to_last = True
            target_ng = _get_or_create_vg_bridge_tree(sig)
            if mod.node_group != target_ng:
                mod.node_group = target_ng
                changed = True
            if mod != ob.modifiers[-1]:
                ob.modifiers.move(list(ob.modifiers).index(mod), len(ob.modifiers) - 1)
                changed = True
        _prune_unused_vg_bridge_trees()
    finally:
        _syncing_vg_bridge = False
    return changed


def remove_gp_vg_bridges() -> None:
    """Remove transient GPv3 vertex-group bridge modifiers and unused node groups."""
    global _syncing_vg_bridge
    if _syncing_vg_bridge or not (hasattr(bpy.data, "objects") and hasattr(bpy.data, "node_groups")):
        return
    _syncing_vg_bridge = True
    try:
        for ob in bpy.data.objects:
            if not _is_editable_gp_v3(ob):
                continue
            mod = _find_vg_bridge_mod(ob)
            if mod is not None:
                ob.modifiers.remove(mod)
        _prune_unused_vg_bridge_trees()
    finally:
        _syncing_vg_bridge = False


def _deferred_gp_vg_sync():
    sync_gp_vg_bridges()
    return None


def _schedule_gp_vg_sync() -> None:
    if not bpy.app.timers.is_registered(_deferred_gp_vg_sync):
        bpy.app.timers.register(_deferred_gp_vg_sync, first_interval=0.0)


def _deferred_viewport_gp_sync():
    sync_viewport_gp_all()
    return None


def _schedule_viewport_gp_sync() -> None:
    if not bpy.app.timers.is_registered(_deferred_viewport_gp_sync):
        bpy.app.timers.register(_deferred_viewport_gp_sync, first_interval=0.0)


def _view3d_draw_sync() -> None:
    space = getattr(bpy.context, "space_data", None)
    if space is None or getattr(space, "type", None) != 'VIEW_3D':
        return
    scene = getattr(bpy.context, "scene", None)
    view_layer = getattr(bpy.context, "view_layer", None)
    if _needs_viewport_gp_sync(space, scene, view_layer):
        _schedule_viewport_gp_sync()
    if _needs_gp_vg_sync():
        _schedule_gp_vg_sync()


def _subscribe_viewport_gp_msgbus() -> None:
    bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    for key in (
        (bpy.types.View3DShading, "type"),
        (bpy.types.RenderSettings, "engine"),
        (bpy.types.SpaceView3D, "show_object_viewport_grease_pencil"),
        (bpy.types.Window, "workspace"),
        (bpy.types.Window, "screen"),
        (bpy.types.Window, "scene"),
    ):
        bpy.msgbus.subscribe_rna(
            key=key,
            owner=_MSGBUS_OWNER,
            args=(),
            notify=sync_viewport_gp_all,
        )
    if hasattr(bpy.types, "VertexGroup"):
        bpy.msgbus.subscribe_rna(
            key=(bpy.types.VertexGroup, "name"),
            owner=_MSGBUS_OWNER,
            args=(),
            notify=_schedule_gp_vg_sync,
        )


# Screen ID property left by an earlier version that switched Blender's Grease
# Pencil drawing off in 3D views (list of area indices it changed).
LEGACY_GP_OVERLAY_MARK = "openbrush_gp_overlay_init"


@persistent
def restore_gp_overlay(_dummy=None):
    """Switch Blender's Grease Pencil drawing back on where an earlier version turned it off.

    Only areas listed in the leftover screen marker are changed, and the
    marker is then removed, so this runs once per file and leaves every other
    view as the user set it.
    """
    if not hasattr(bpy.data, "screens"):
        return None
    for screen in bpy.data.screens:
        marked = screen.get(LEGACY_GP_OVERLAY_MARK)
        if marked is None:
            continue
        indices = {int(i) for i in marked}
        for index, area in enumerate(screen.areas):
            if index not in indices or area.type != 'VIEW_3D':
                continue
            for space in area.spaces:
                if space.type == 'VIEW_3D' and hasattr(space, "show_object_viewport_grease_pencil"):
                    space.show_object_viewport_grease_pencil = True
            area.tag_redraw()
        del screen[LEGACY_GP_OVERLAY_MARK]
    return None


@persistent
def _on_render_pre(_scene=None, _depsgraph=None):
    sync_gp_vg_bridges()


@persistent
def _on_load_post(_dummy=None):
    restore_gp_overlay()
    _subscribe_viewport_gp_msgbus()
    sync_viewport_gp_all()
    sync_gp_vg_bridges()


@persistent
def _on_save_pre(_dummy=None):
    restore_suppressed_viewport_gp(redraw=False)
    remove_gp_vg_bridges()


@persistent
def _on_save_post(_dummy=None):
    sync_viewport_gp_all()
    sync_gp_vg_bridges()


def _startup_sync():
    restore_gp_overlay()
    _subscribe_viewport_gp_msgbus()
    sync_viewport_gp_all()
    sync_gp_vg_bridges()
    return None


def register():
    global _draw_handler
    bpy.utils.register_class(OpenBrushRenderEngine)
    handlers = bpy.app.handlers
    if _on_depsgraph_update not in handlers.depsgraph_update_post:
        handlers.depsgraph_update_post.append(_on_depsgraph_update)
    if _on_frame_change not in handlers.frame_change_post:
        handlers.frame_change_post.append(_on_frame_change)
    if _on_load_pre not in handlers.load_pre:
        handlers.load_pre.append(_on_load_pre)
    render_pre = getattr(handlers, "render_pre", None)
    if render_pre is not None and _on_render_pre not in render_pre:
        render_pre.append(_on_render_pre)
    handlers.load_post.append(_on_load_post)
    handlers.save_pre.append(_on_save_pre)
    handlers.save_post.append(_on_save_post)
    _subscribe_viewport_gp_msgbus()
    if _draw_handler is None:
        _draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            _view3d_draw_sync, (), 'WINDOW', 'POST_PIXEL'
        )
    # Also fix up the file that is already open; bpy.data may be restricted
    # while add-ons register, so defer to a timer.
    bpy.app.timers.register(_startup_sync, first_interval=0.0)


def unregister():
    global _draw_handler
    if bpy.app.timers.is_registered(_startup_sync):
        bpy.app.timers.unregister(_startup_sync)
    if bpy.app.timers.is_registered(_deferred_viewport_gp_sync):
        bpy.app.timers.unregister(_deferred_viewport_gp_sync)
    if bpy.app.timers.is_registered(_deferred_gp_vg_sync):
        bpy.app.timers.unregister(_deferred_gp_vg_sync)
    if bpy.app.timers.is_registered(_monitor_suspended):
        bpy.app.timers.unregister(_monitor_suspended)
    handlers = bpy.app.handlers
    handler_pairs = [
        (handlers.depsgraph_update_post, _on_depsgraph_update),
        (handlers.frame_change_post, _on_frame_change),
        (handlers.load_pre, _on_load_pre),
        (handlers.load_post, _on_load_post),
        (handlers.save_pre, _on_save_pre),
        (handlers.save_post, _on_save_post),
    ]
    render_pre = getattr(handlers, "render_pre", None)
    if render_pre is not None:
        handler_pairs.append((render_pre, _on_render_pre))
    for lst, fn in handler_pairs:
        while fn in lst:
            lst.remove(fn)
    bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    if _draw_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, 'WINDOW')
        _draw_handler = None
    _clear_viewports()
    restore_suppressed_viewport_gp(redraw=True)
    remove_gp_vg_bridges()
    bpy.utils.unregister_class(OpenBrushRenderEngine)
    renderer_mod.shutdown()
