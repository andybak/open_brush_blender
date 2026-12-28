"""Scene and material settings (``scene.openbrush``, ``material.openbrush``)."""

from __future__ import annotations

import json
from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
)
from bpy.types import PropertyGroup

from .strokes import stroke_brush_descriptors


def _load_brush_items():
    items = []
    for desc in stroke_brush_descriptors():
        name = desc.durable_name
        label = desc.description or name
        tip = f"{desc.prefab_class} ({desc.shader_name or 'Fallback'})"
        items.append((name, name, f"{label} — {tip}"))
    if not items:
        items.append(("Ink", "Ink", "Default Ink brush"))
    return tuple(items)


def _load_shader_items():
    registry_path = Path(__file__).resolve().parent / "openbrush" / "render" / "shaders" / "registry.json"
    names = []
    if registry_path.is_file():
        with open(registry_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("shaders", data) if isinstance(data, dict) else data
        if isinstance(entries, dict):
            names = sorted(entries.keys())
        elif isinstance(entries, list):
            for e in entries:
                if isinstance(e, dict) and e.get("name"):
                    names.append(e["name"])
            names = sorted(set(names))
    if not names:
        shaders_dir = registry_path.parent
        names = sorted(
            p.stem for p in shaders_dir.glob("*.wgsl") if p.name != "_common.wgsl"
        )
    if "DiffuseOpaqueSingleSided" not in names:
        names.insert(0, "DiffuseOpaqueSingleSided")
    return tuple((n, n, f"Open Brush shader {n}") for n in names)


# Static tuples built once at import time to avoid Blender dynamic EnumProperty GC issues.
BRUSH_ITEMS = _load_brush_items()
SHADER_ITEMS = _load_shader_items()
MATERIAL_BRUSH_ITEMS = (("SCENE", "Scene", "Use the scene brush"),) + BRUSH_ITEMS
MATERIAL_SHADER_ITEMS = (("SCENE", "Scene", "Use the scene surface shader"),) + SHADER_ITEMS

_DEFAULT_BRUSH = "Ink" if any(k == "Ink" for k, _, _ in BRUSH_ITEMS) else BRUSH_ITEMS[0][0]
_DEFAULT_GP_BRUSH = "OilPaint" if any(k == "OilPaint" for k, _, _ in BRUSH_ITEMS) else _DEFAULT_BRUSH
_DEFAULT_SHADER = (
    "DiffuseOpaqueSingleSided"
    if any(k == "DiffuseOpaqueSingleSided" for k, _, _ in SHADER_ITEMS)
    else SHADER_ITEMS[0][0]
)

MESH_SURFACE_ITEMS = (
    ("SHADER", "Shader", "Shade mesh faces with an Open Brush WGSL shader"),
    ("OCCLUDE", "Occlude", "Write depth only so meshes hide strokes behind them"),
    ("NONE", "None", "Skip mesh surfaces"),
)
MATERIAL_MESH_SURFACE_ITEMS = (("SCENE", "Scene", "Use the scene mesh surface mode"),) + MESH_SURFACE_ITEMS

MESH_STROKES_ITEMS = (
    ("CONTOURS", "Contours", "Draw silhouette, boundary, crease, and sharp edges"),
    ("EDGES", "Edges", "Draw all polygon edges"),
    ("NONE", "None", "Do not draw strokes on mesh edges"),
)
MATERIAL_MESH_STROKES_ITEMS = (("SCENE", "Scene", "Use the scene mesh stroke mode"),) + MESH_STROKES_ITEMS


def _on_use_gpencil_update(_self, _context):
    from . import engine

    engine.sync_viewport_gp_all()


def _on_gp_blender_rendering_update(self, _context):
    from . import engine

    engine.on_gp_blender_rendering_changed(self)


class OpenBrushSettings(PropertyGroup):
    # General
    scene_scale: FloatProperty(
        name="Scene Scale",
        default=10.0,
        min=0.01,
        max=1000.0,
        description="Units per Blender meter (Open Brush default is 10.0 decimeters/meter)",
    )
    supersample: IntProperty(
        name="Supersampling",
        default=1,
        min=1,
        max=4,
        description="Render at this multiple of the output resolution, then average down",
    )
    viewport_scale: FloatProperty(
        name="Viewport Scale",
        default=0.75,
        min=0.25,
        max=1.0,
        subtype='FACTOR',
        description="Resolution scale used in the rendered 3D viewport",
    )
    viewport_material_preview: BoolProperty(
        name="Material Preview While Updating",
        default=True,
        description=(
            "Drop the 3D viewport to Material Preview during scene edits, and camera moves that are too slow to draw live, "
            "and restore Rendered mode once the new frame is ready"
        ),
    )
    seed: IntProperty(
        name="Seed",
        default=0,
        min=0,
        description="Deterministic seed for randomized brush strokes (spray, particles, etc.)",
    )
    use_imported_sky: BoolProperty(
        name="Use Imported Sky",
        default=True,
        description="Use the imported Open Brush World gradient as the background",
    )
    background_color: FloatVectorProperty(
        name="Background",
        subtype='COLOR',
        size=3,
        min=0.0,
        max=1.0,
        default=(0.05, 0.05, 0.06),
        description="Background color (ignored when Film > Transparent is enabled)",
    )

    # Meshes
    mesh_surface: EnumProperty(
        name="Surface",
        items=MESH_SURFACE_ITEMS,
        default="SHADER",
        description="How mesh faces are rendered",
    )
    surface_shader: EnumProperty(
        name="Shader",
        items=SHADER_ITEMS,
        default=_DEFAULT_SHADER,
        description="Open Brush WGSL shader used for shaded mesh surfaces",
    )
    mesh_strokes: EnumProperty(
        name="Strokes",
        items=MESH_STROKES_ITEMS,
        default="CONTOURS",
        description="Which mesh edges are converted to Open Brush strokes",
    )
    mesh_brush: EnumProperty(
        name="Brush",
        items=BRUSH_ITEMS,
        default=_DEFAULT_BRUSH,
        description="Open Brush brush used for mesh edge strokes",
    )
    mesh_stroke_size: FloatProperty(
        name="Stroke Size",
        default=0.04,
        min=0.001,
        max=10.0,
        soft_max=0.5,
        subtype='DISTANCE',
        unit='LENGTH',
        description="Nominal width of mesh edge strokes in Blender meters",
    )
    crease_angle: FloatProperty(
        name="Crease Angle",
        default=35.0,
        min=1.0,
        max=179.0,
        description="Minimum angle in degrees between adjacent faces to draw a crease stroke",
    )
    mesh_surface_offset: FloatProperty(
        name="Surface Offset",
        default=0.25,
        min=0.0,
        max=5.0,
        description="Push mesh strokes outward along vertex normals (in stroke radii) to avoid z-fighting",
    )

    # Curves
    use_curves: BoolProperty(
        name="Curves",
        default=True,
        description="Render Blender Curve and Curves objects as Open Brush strokes",
    )
    curve_brush: EnumProperty(
        name="Brush",
        items=BRUSH_ITEMS,
        default=_DEFAULT_BRUSH,
        description="Open Brush brush used for curves",
    )
    curve_size_scale: FloatProperty(
        name="Size Scale",
        default=1.0,
        min=0.01,
        max=100.0,
        description="Multiplies curve stroke width",
    )
    curve_default_radius: FloatProperty(
        name="Default Radius",
        default=0.025,
        min=0.0005,
        max=5.0,
        soft_max=0.5,
        subtype='DISTANCE',
        unit='LENGTH',
        description="World radius in meters for a curve point with radius 1.0",
    )

    # Grease Pencil
    use_gpencil: BoolProperty(
        name="Grease Pencil",
        default=True,
        description="Render Grease Pencil objects as Open Brush strokes (off leaves them to Blender)",
        update=_on_use_gpencil_update,
    )
    gp_brush: EnumProperty(
        name="Brush",
        items=BRUSH_ITEMS,
        default=_DEFAULT_GP_BRUSH,
        description="Open Brush brush used for Grease Pencil strokes",
    )
    gp_size_scale: FloatProperty(
        name="Size Scale",
        default=1.0,
        min=0.01,
        max=100.0,
        description="Multiplies Grease Pencil stroke width",
    )
    gp_fills: BoolProperty(
        name="Fills",
        default=True,
        description="Triangulate and render Grease Pencil fills",
    )

    # Animation
    time_scale: FloatProperty(
        name="Time Scale",
        default=1.0,
        description="Multiplier for shader animation time",
    )
    time_offset: FloatProperty(
        name="Time Offset",
        default=0.0,
        description="Constant offset in seconds added to shader animation time",
    )
    boil: BoolProperty(
        name="Boil",
        default=False,
        description="Re-seed randomized brushes over time for hand-drawn line boil",
    )
    boil_step: IntProperty(
        name="Boil Step",
        default=3,
        min=1,
        max=24,
        description="Frames between boil seed changes",
    )


class OpenBrushMaterialSettings(PropertyGroup):
    brush: EnumProperty(
        name="Brush",
        items=MATERIAL_BRUSH_ITEMS,
        default="SCENE",
        description="Override the Open Brush brush for this material",
    )
    size_scale: FloatProperty(
        name="Size Scale",
        default=1.0,
        min=0.01,
        max=100.0,
        description="Multiplier for stroke width on this material",
    )
    use_color: BoolProperty(
        name="Override Color",
        default=False,
        description="Override stroke and surface color for this material",
    )
    color: FloatVectorProperty(
        name="Color",
        subtype='COLOR',
        size=3,
        min=0.0,
        max=1.0,
        default=(0.8, 0.8, 0.8),
        description="Override color for this material",
    )
    mesh_surface: EnumProperty(
        name="Mesh Surface",
        items=MATERIAL_MESH_SURFACE_ITEMS,
        default="SCENE",
        description="Override mesh surface mode for this material",
    )
    surface_shader: EnumProperty(
        name="Surface Shader",
        items=MATERIAL_SHADER_ITEMS,
        default="SCENE",
        description="Override Open Brush WGSL shader for this material",
    )
    mesh_strokes: EnumProperty(
        name="Mesh Strokes",
        items=MATERIAL_MESH_STROKES_ITEMS,
        default="SCENE",
        description="Override mesh edge stroke mode for this material",
    )


class OpenBrushViewportSettings(PropertyGroup):
    gp_blender_rendering: BoolProperty(
        name="Blender Rendering",
        default=False,
        description=(
            "Use Blender's Grease Pencil renderer in Rendered viewport mode "
            "(off uses Open Brush in Rendered mode while keeping Blender's preview active "
            "in Wireframe, Solid, and Material Preview)"
        ),
        update=_on_gp_blender_rendering_update,
    )
    gp_suppressed: BoolProperty(
        name="GP Suppressed",
        default=False,
        options={'HIDDEN'},
        description="Internal: Open Brush hid Blender's Grease Pencil for Rendered mode",
    )


classes = (OpenBrushSettings, OpenBrushMaterialSettings, OpenBrushViewportSettings)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.openbrush = PointerProperty(type=OpenBrushSettings)
    bpy.types.Material.openbrush = PointerProperty(type=OpenBrushMaterialSettings)
    bpy.types.View3DShading.openbrush = PointerProperty(type=OpenBrushViewportSettings)


def unregister():
    del bpy.types.View3DShading.openbrush
    del bpy.types.Material.openbrush
    del bpy.types.Scene.openbrush
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
