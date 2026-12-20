"""The render engine: final renders and the rendered 3D viewport."""

from __future__ import annotations

import threading
import time
import traceback
from types import SimpleNamespace

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from gpu_extras.presets import draw_texture_2d

from . import renderer as renderer_mod
from . import scene_graph

VIEWPORT_DELAY = 0.2  # seconds the viewport must hold still before rendering

_MSGBUS_OWNER = object()
_draw_handler = None
_syncing_gp = False


class Cancelled(Exception):
    pass


def frame_settings(scene):
    """Snapshot scene.openbrush plus timing and film transparency."""
    st = scene_graph.snapshot(scene.openbrush)
    st.transparent = bool(scene.render.film_transparent)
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

    def _viewport(self):
        view = self.__dict__.get("_view")
        if view is None:
            view = self._view = _Viewport()
        return view

    def view_update(self, context, depsgraph):
        view = self._viewport()
        view.capture_dirty = scene_graph.collect_updates(depsgraph, view.capture_dirty)
        view.capture = None
        view.dirty = True
        view.changed = time.perf_counter()

    def view_draw(self, context, depsgraph):
        view = self._viewport()
        scene = depsgraph.scene
        region, rv3d = context.region, context.region_data
        key = (
            region.width,
            region.height,
            context.space_data.show_object_viewport_grease_pencil,
            _gp_blender_rendering(context.space_data),
            tuple(map(tuple, rv3d.view_matrix)),
            tuple(map(tuple, rv3d.window_matrix)),
            scene.frame_current,
        )
        now = time.perf_counter()
        if key != view.key:
            if (
                view.key is not None
                and (key[2] != view.key[2] or key[3] != view.key[3])
                and context.screen is not None
            ):
                for area in context.screen.areas:
                    if area.type == 'PROPERTIES':
                        area.tag_redraw()
            view.key = key
            view.dirty = True
            view.changed = now
        if _needs_viewport_gp_sync(context.space_data, scene, depsgraph.view_layer):
            _schedule_viewport_gp_sync()
        if view.dirty:
            view.cancel()
            if renderer_mod.has_wgpu() and now - view.changed >= VIEWPORT_DELAY:
                view.dirty = False
                view.job = _viewport_job(context, depsgraph, view)
        if (view.dirty and renderer_mod.has_wgpu()) or (view.job is not None and not view.job.done):
            self._poll(view)
        if view.job is not None and view.job.image is not None:
            view.image = view.job.image

        if view.image is None or view.transparent != scene.render.film_transparent:
            view.transparent = bool(scene.render.film_transparent)
            view.image = _background_image(scene.openbrush.background_color, view.transparent)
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
        self.key = None
        self.changed = 0.0
        self.polling = False
        # Scene capture reused across camera-only changes. capture_cache holds
        # per-instance records; capture_dirty names IDs changed since the last
        # capture (None = recapture everything).
        self.capture = None
        self.capture_key = None
        self.capture_cache = {}
        self.capture_dirty = None

    def cancel(self):
        if self.job is not None:
            self.job.cancel()
            self.job = None


def _viewport_capture(depsgraph, st, use_gp: bool, view):
    """Return the scene capture, reusing records that have not changed."""
    key = (use_gp, bool(st.use_curves), depsgraph.view_layer.name, st.frame)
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


def _viewport_job(context, depsgraph, view):
    scene = depsgraph.scene
    region, rv3d, space = context.region, context.region_data, context.space_data
    st = frame_settings(scene)
    st.supersample = 1
    use_gp = (
        scene_graph.gpencil_enabled(depsgraph, st)
        and not space.show_object_viewport_grease_pencil
        and not _gp_blender_rendering(space)
    )
    capture = _viewport_capture(depsgraph, st, use_gp, view)
    k = max(0.25, min(1.0, float(st.viewport_scale)))
    w = max(1, int(region.width * k))
    h = max(1, int(region.height * k))
    cam = scene_graph.viewport_camera(rv3d, w, h, st.scene_scale)
    return _ViewportJob(capture, cam, st, w, h)


class _ViewportJob:
    """Renders a captured scene snapshot on a background thread."""

    def __init__(self, *args):
        self.image = None
        self.done = False
        self._stop = threading.Event()
        threading.Thread(target=self._run, args=args, daemon=True, name="openbrush viewport").start()

    def cancel(self):
        self._stop.set()

    def _check(self):
        if self._stop.is_set():
            raise Cancelled

    def _run(self, capture, cam, st, width, height):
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
    return bool(ob_vp.gp_blender_rendering) if ob_vp is not None else True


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
def _on_load_post(_dummy=None):
    restore_gp_overlay()
    _subscribe_viewport_gp_msgbus()
    sync_viewport_gp_all()


@persistent
def _on_save_pre(_dummy=None):
    restore_suppressed_viewport_gp(redraw=False)


@persistent
def _on_save_post(_dummy=None):
    sync_viewport_gp_all()


def _startup_sync():
    restore_gp_overlay()
    _subscribe_viewport_gp_msgbus()
    sync_viewport_gp_all()
    return None


def register():
    global _draw_handler
    bpy.utils.register_class(OpenBrushRenderEngine)
    bpy.app.handlers.load_post.append(_on_load_post)
    bpy.app.handlers.save_pre.append(_on_save_pre)
    bpy.app.handlers.save_post.append(_on_save_post)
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
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    if _on_save_pre in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(_on_save_pre)
    if _on_save_post in bpy.app.handlers.save_post:
        bpy.app.handlers.save_post.remove(_on_save_post)
    bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    if _draw_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, 'WINDOW')
        _draw_handler = None
    restore_suppressed_viewport_gp(redraw=True)
    bpy.utils.unregister_class(OpenBrushRenderEngine)
    renderer_mod.shutdown()
