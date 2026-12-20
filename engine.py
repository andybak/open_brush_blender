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
            tuple(map(tuple, rv3d.view_matrix)),
            tuple(map(tuple, rv3d.window_matrix)),
            scene.frame_current,
        )
        now = time.perf_counter()
        if key != view.key:
            if view.key is not None and key[2] != view.key[2] and context.screen is not None:
                for area in context.screen.areas:
                    if area.type == 'PROPERTIES':
                        area.tag_redraw()
            view.key = key
            view.dirty = True
            view.changed = now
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
    use_gp = scene_graph.gpencil_enabled(depsgraph, st) and not space.show_object_viewport_grease_pencil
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


def register():
    bpy.utils.register_class(OpenBrushRenderEngine)
    bpy.app.handlers.load_post.append(restore_gp_overlay)
    # Also fix up the file that is already open; bpy.data may be restricted
    # while add-ons register, so defer to a timer.
    bpy.app.timers.register(restore_gp_overlay, first_interval=0.0)


def unregister():
    if restore_gp_overlay in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(restore_gp_overlay)
    if bpy.app.timers.is_registered(restore_gp_overlay):
        bpy.app.timers.unregister(restore_gp_overlay)
    bpy.utils.unregister_class(OpenBrushRenderEngine)
    renderer_mod.shutdown()
