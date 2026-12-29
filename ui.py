"""Panels, add-on preferences, and operators for Open Brush Render Engine."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import subprocess
import sys

import bpy
import numpy as np
from bpy.types import AddonPreferences, Operator, Panel

from . import engine, scene_graph, strokes
from .engine import frame_settings
from .properties import BRUSH_ITEMS, SHADER_ITEMS
from .renderer import has_wgpu

ENGINE = "OPENBRUSH"
REQUIREMENTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
GPU_PACKAGES = ("wgpu>=0.19", "cffi>=1.15.0", "pycparser") + (
    ("rubicon-objc>=0.4.1",) if sys.platform == "darwin" else ()
)

# Extension builds include wgpu, which Blender installs with the add-on
GPU_BUNDLED = os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheels"))

EXCLUDE_PANELS = {'VIEWLAYER_PT_filter', 'VIEWLAYER_PT_layer_passes', 'RENDER_PT_freestyle'}
INCLUDE_PANELS = (
    'EEVEE_MATERIAL_PT_context_material',
    'EEVEE_MATERIAL_PT_surface',
    'EEVEE_NEXT_MATERIAL_PT_surface',
)


def _builtin_panels():
    for panel in bpy.types.Panel.__subclasses__():
        engines = getattr(panel, "COMPAT_ENGINES", None)
        if engines is not None and 'BLENDER_RENDER' in engines and panel.__name__ not in EXCLUDE_PANELS:
            yield panel
    for name in INCLUDE_PANELS:
        panel = getattr(bpy.types, name, None)
        if panel is not None and hasattr(panel, "COMPAT_ENGINES"):
            yield panel


def _viewport_spaces(context):
    """3D viewport spaces in the active screen, or across open windows if the active screen has none."""
    seen = set()
    spaces = []

    def collect(screen):
        if screen is None:
            return
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                space = area.spaces.active
                if (
                    space is not None
                    and hasattr(space, "show_object_viewport_grease_pencil")
                    and getattr(getattr(space, "shading", None), "openbrush", None) is not None
                ):
                    ptr = space.as_pointer()
                    if ptr not in seen:
                        seen.add(ptr)
                        spaces.append(space)

    collect(context.screen)
    if not spaces and getattr(context, "window_manager", None) is not None:
        for window in context.window_manager.windows:
            collect(window.screen)
    return spaces


def _subproc_kwargs():
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def _modules_dir():
    return bpy.utils.user_resource('SCRIPTS', path="modules", create=True)


def _pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _ensure_pip():
    if importlib.util.find_spec("pip") is not None:
        return
    subprocess.run(
        [sys.executable, "-m", "ensurepip", "--default-pip"],
        check=True,
        capture_output=True,
        text=True,
        **_subproc_kwargs(),
    )


def _pip_install(args):
    """Install packages into Blender's user scripts/modules without shadowing Blender's NumPy."""
    _ensure_pip()
    target = _modules_dir()
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--no-deps", "--target", target, *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, **_subproc_kwargs())
    if proc.returncode != 0:
        out = (proc.stderr or proc.stdout or "").strip()
        if out:
            print(out)
        raise RuntimeError(out.splitlines()[-1] if out else f"pip exited with code {proc.returncode}")
    if target not in sys.path:
        sys.path.append(target)
    importlib.invalidate_caches()
    return target


def _draw_gpu_fix(layout):
    if GPU_BUNDLED:
        layout.label(text="Restart Blender. If that doesn't help, reinstall this add-on.")
    else:
        layout.operator(OPENBRUSH_OT_install_gpu.bl_idname, icon='IMPORT')


class OPENBRUSH_OT_install_gpu(Operator):
    bl_idname = "openbrush.install_gpu"
    bl_label = "Install GPU Support (wgpu)"
    bl_description = "Install wgpu into Blender's user scripts/modules folder for Open Brush rendering"

    def execute(self, context):
        was_installed = has_wgpu()
        try:
            target = _pip_install(list(GPU_PACKAGES))
        except Exception as exc:
            self.report({'ERROR'}, f"Failed to install wgpu: {exc}")
            return {'CANCELLED'}
        if was_installed:
            self.report({'INFO'}, f"Installed wgpu into {target}. Restart Blender if upgrading.")
        else:
            self.report({'INFO'}, f"Installed GPU support (wgpu) into {target}.")
        return {'FINISHED'}


class OpenBrushPreferences(AddonPreferences):
    bl_idname = __package__

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        col = box.column(align=True)
        wgpu_ver = _pkg_version("wgpu")
        if has_wgpu():
            label = f"wgpu {wgpu_ver} (installed)" if wgpu_ver else "wgpu (installed)"
            col.label(text=label, icon='CHECKMARK')
        else:
            col.label(text="GPU support (wgpu) is missing. Rendering needs it.", icon='ERROR')
        col.label(
            text=f"Vendored catalog: {len(BRUSH_ITEMS)} stroke brushes, {len(SHADER_ITEMS)} WGSL shaders",
            icon='INFO',
        )
        if not (GPU_BUNDLED and has_wgpu()):
            _draw_gpu_fix(box)


class OPENBRUSH_OT_standard_view(Operator):
    bl_idname = "openbrush.standard_view"
    bl_label = "Use Standard View Transform"
    bl_description = "Show Open Brush colors unchanged: Standard view transform, no look, default exposure and gamma"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        vs = context.scene.view_settings
        vs.view_transform = 'Standard'
        vs.look = 'None'
        vs.exposure = 0.0
        vs.gamma = 1.0
        return {'FINISHED'}


class OPENBRUSH_OT_bake_strokes(Operator):
    bl_idname = "openbrush.bake_strokes"
    bl_label = "Bake Open Brush Strokes to Mesh"
    bl_description = "Convert selected Curve and Grease Pencil objects into Blender Mesh objects with vertex colors and UVs"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if engine.sync_gp_vg_bridges(force=True):
            context.view_layer.update()
        try:
            depsgraph = context.evaluated_depsgraph_get()
            scene = context.scene
            st = frame_settings(scene)
            selected = {ob.name_full for ob in context.selected_objects}
            if not selected:
                self.report({'WARNING'}, "Select one or more Curve or Grease Pencil objects")
                return {'CANCELLED'}

            r = scene.render
            cam_obj = scene.camera
            if cam_obj is not None:
                cam = scene_graph.render_camera(
                    scene, depsgraph, cam_obj.evaluated_get(depsgraph),
                    max(1, r.resolution_x), max(1, r.resolution_y), st.scene_scale,
                )
            else:
                import numpy as _np
                view_b = _np.eye(4, dtype=_np.float64)
                proj_gl = _np.eye(4, dtype=_np.float64)
                cam = scene_graph._build_camera(view_b, proj_gl, 1280, 720, st.scene_scale)

            capture = scene_graph.capture_scene(depsgraph, st, use_gpencil=True)
        finally:
            engine.sync_gp_vg_bridges()
        capture.meshes = []
        capture.curves = [c for c in capture.curves if c.name in selected or any(c.name == ob.name for ob in context.selected_objects)]
        capture.gpencil = [g for g in capture.gpencil if g.name in selected or any(g.name == ob.name for ob in context.selected_objects)]

        baked_list = strokes.bake_stroke_meshes(capture, cam, st)
        if not baked_list:
            self.report({'WARNING'}, "No stroke geometry generated from selection")
            return {'CANCELLED'}

        created = []
        for bm in baked_list:
            mesh = bpy.data.meshes.new(bm.name)
            mesh.from_pydata(bm.vertices.tolist(), [], bm.triangles.tolist())
            mesh.update()

            # Vertex color attribute
            col_attr = mesh.color_attributes.new(name="Col", type='FLOAT_COLOR', domain='POINT')
            col_attr.data.foreach_set("color", np.ascontiguousarray(bm.colors, dtype=np.float32).ravel())

            # UVMap on loops
            uv_layer = mesh.uv_layers.new(name="UVMap")
            loop_verts = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", loop_verts)
            uv_loops = bm.uv0[loop_verts]
            uv_layer.data.foreach_set("uv", np.ascontiguousarray(uv_loops, dtype=np.float32).ravel())

            ob = bpy.data.objects.new(bm.name, mesh)
            if bm.material_name and bm.material_name in bpy.data.materials:
                ob.data.materials.append(bpy.data.materials[bm.material_name])
            context.collection.objects.link(ob)
            created.append(ob)

        bpy.ops.object.select_all(action='DESELECT')
        for ob in created:
            ob.select_set(True)
        context.view_layer.objects.active = created[0]
        self.report({'INFO'}, f"Baked {len(created)} Open Brush mesh(es)")
        return {'FINISHED'}


class _Panel:
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    COMPAT_ENGINES = {ENGINE}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def _layout(self):
        self.layout.use_property_split = True
        self.layout.use_property_decorate = False
        return self.layout


class _RenderPanel(_Panel):
    bl_context = "render"
    props = ()
    toggle = None

    def draw_header(self, context):
        if self.toggle:
            self.layout.prop(context.scene.openbrush, self.toggle, text="")

    def draw(self, context):
        layout = self._layout()
        st = context.scene.openbrush
        if self.toggle:
            layout.active = getattr(st, self.toggle)
        for p in self.props:
            layout.prop(st, p)


class OPENBRUSH_PT_render(_RenderPanel, Panel):
    bl_label = "Open Brush"

    def draw(self, context):
        layout = self._layout()
        scene = context.scene
        st = scene.openbrush
        if not has_wgpu():
            box = layout.box()
            box.label(text="GPU support (wgpu) is missing", icon='ERROR')
            _draw_gpu_fix(box)
        if scene.view_settings.view_transform not in {'Standard', 'Raw'}:
            box = layout.box()
            box.label(text=f"{scene.view_settings.view_transform} alters brush colors", icon='INFO')
            box.operator(OPENBRUSH_OT_standard_view.bl_idname)
        col = layout.column()
        col.prop(st, "scene_scale")
        col.prop(st, "supersample")
        col.prop(st, "viewport_scale")
        col.prop(st, "viewport_material_preview")
        col.prop(st, "seed")
        sub = col.column()
        sub.active = not scene.render.film_transparent
        if engine.imported_sky(scene):
            sub.prop(st, "use_imported_sky")
            if not st.use_imported_sky:
                sub.prop(st, "background_color")
        else:
            sub.prop(st, "background_color")
        if scene.get("open_brush_lighting"):
            ambient = scene_graph.ambient_socket(scene.world)
            if ambient is not None:
                col.prop(ambient, "default_value", text="Ambient")
        col.prop(scene.render, "film_transparent", text="Transparent")
        col.separator()
        col.operator(OPENBRUSH_OT_bake_strokes.bl_idname, icon='MESH_DATA')


class OPENBRUSH_PT_meshes(_RenderPanel, Panel):
    bl_label = "Meshes"
    props = (
        "mesh_surface",
        "surface_shader",
        "mesh_strokes",
        "mesh_brush",
        "mesh_stroke_size",
        "crease_angle",
        "mesh_surface_offset",
    )


class OPENBRUSH_PT_curves(_RenderPanel, Panel):
    bl_label = "Curves"
    toggle = "use_curves"
    props = ("curve_brush", "curve_size_scale", "curve_default_radius")


class OPENBRUSH_PT_gpencil(_RenderPanel, Panel):
    bl_label = "Grease Pencil"
    toggle = "use_gpencil"
    props = ("gp_brush", "gp_size_scale", "gp_fills")

    def draw(self, context):
        layout = self._layout()
        st = context.scene.openbrush
        col = layout.column()
        col.active = st.use_gpencil
        for p in self.props:
            col.prop(st, p)
        views = _viewport_spaces(context)
        if views:
            layout.separator()
            for idx, space in enumerate(views, 1):
                heading = "Viewport" if len(views) == 1 else f"Viewport {idx}"
                row = layout.row(heading=heading)
                row.prop(space.shading.openbrush, "gp_blender_rendering", text="Blender Rendering")


class OPENBRUSH_PT_animation(_RenderPanel, Panel):
    bl_label = "Animation"
    props = ("time_scale", "time_offset", "boil", "boil_step")


class OPENBRUSH_PT_passes(_Panel, Panel):
    bl_label = "Passes"
    bl_context = "view_layer"

    def draw(self, context):
        layout = self._layout()
        layout.prop(context.view_layer, "use_pass_z")


class OPENBRUSH_PT_material(_Panel, Panel):
    bl_label = "Open Brush"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.material is not None

    def draw(self, context):
        layout = self._layout()
        st = context.material.openbrush
        layout.prop(st, "brush")
        layout.prop(st, "size_scale")
        row = layout.row(heading="Color")
        row.prop(st, "use_color", text="")
        sub = row.row()
        sub.active = st.use_color
        sub.prop(st, "color", text="")
        if not getattr(context.material, "grease_pencil", None):
            layout.prop(st, "mesh_surface")
            layout.prop(st, "surface_shader")
            layout.prop(st, "mesh_strokes")


classes = (
    OPENBRUSH_OT_install_gpu,
    OpenBrushPreferences,
    OPENBRUSH_OT_standard_view,
    OPENBRUSH_OT_bake_strokes,
    OPENBRUSH_PT_render,
    OPENBRUSH_PT_meshes,
    OPENBRUSH_PT_curves,
    OPENBRUSH_PT_gpencil,
    OPENBRUSH_PT_animation,
    OPENBRUSH_PT_passes,
    OPENBRUSH_PT_material,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    for panel in _builtin_panels():
        panel.COMPAT_ENGINES.add(ENGINE)


def unregister():
    for panel in _builtin_panels():
        panel.COMPAT_ENGINES.discard(ENGINE)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
