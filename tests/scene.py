"""Builds the multi-object test scene for Open Brush Render Engine tests."""

from __future__ import annotations

import math
import os
import sys

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_addon():
    sys.path.insert(0, os.path.dirname(ROOT))
    import importlib

    addon = importlib.import_module(os.path.basename(ROOT))
    if not hasattr(bpy.types.Scene, "openbrush"):
        addon.register()
    return addon


def material(name: str, color):
    m = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    return m


def add_curve(name: str, points, mat=None, curve_type: str = 'POLY', cyclic: bool = False):
    cdata = bpy.data.curves.new(name, type='CURVE')
    cdata.dimensions = '3D'
    spline = cdata.splines.new(type=curve_type)
    spline.use_cyclic_u = cyclic
    if curve_type == 'BEZIER':
        spline.bezier_points.add(len(points) - 1)
        spline.resolution_u = 8
        for i, pt in enumerate(points):
            bp = spline.bezier_points[i]
            bp.co = pt[:3]
            bp.handle_left_type = 'AUTO'
            bp.handle_right_type = 'AUTO'
            if len(pt) > 3:
                bp.radius = pt[3]
            if len(pt) > 4:
                bp.tilt = pt[4]
    else:
        spline.points.add(len(points) - 1)
        if curve_type == 'NURBS':
            spline.use_endpoint_u = not cyclic
            spline.resolution_u = 8
        for i, pt in enumerate(points):
            sp = spline.points[i]
            sp.co = (pt[0], pt[1], pt[2], 1.0)
            if len(pt) > 3:
                sp.radius = pt[3]
            if len(pt) > 4:
                sp.tilt = pt[4]
    if mat is not None:
        cdata.materials.append(mat)
    ob = bpy.data.objects.new(name, cdata)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def add_gpencil_v3(name: str, stroke_pts, color=(1.0, 0.2, 0.1, 1.0), fill_color=None, cyclic=False, radius=0.05):
    """Create a Blender 4.3+ GREASEPENCIL object with one stroke (and optional fill)."""
    gp_data = bpy.data.grease_pencils.new(name)
    gp_obj = bpy.data.objects.new(name, gp_data)
    bpy.context.scene.collection.objects.link(gp_obj)

    mat = bpy.data.materials.new(f"{name}_Mat")
    bpy.data.materials.create_gpencil_data(mat)
    gp_style = mat.grease_pencil
    gp_style.color = color
    if fill_color is not None:
        gp_style.fill_color = fill_color
    gp_data.materials.append(mat)

    layer = gp_data.layers.new("Lines")
    frame = layer.frames.new(1)
    drawing = frame.drawing
    drawing.add_strokes([len(stroke_pts)])
    stroke = drawing.strokes[0]
    stroke.cyclic = cyclic
    for i, pt in enumerate(stroke_pts):
        p = stroke.points[i]
        p.position = pt[:3]
        p.radius = pt[3] if len(pt) > 3 else radius
        p.opacity = pt[4] if len(pt) > 4 else 1.0

    # Blender 5.2+ per-curve fill visibility via fill_id attribute
    if fill_color is not None:
        prop = bpy.types.MaterialGPencilStyle.bl_rna.properties.get("show_fill")
        if prop is None or getattr(prop, "is_deprecated", False):
            attr = drawing.attributes.get("fill_id") or drawing.attributes.new("fill_id", 'INT', 'CURVE')
            attr.data[0].value = 1
        else:
            gp_style.show_fill = True
        if hasattr(stroke, "fill_color"):
            fc = tuple(fill_color) + (1.0,) * max(0, 4 - len(fill_color))
            stroke.fill_color = fc[:4]
        if hasattr(stroke, "fill_opacity"):
            stroke.fill_opacity = fill_color[3]
    return gp_obj


def build(width: int = 640, height: int = 360):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, "openbrush"):
        load_addon()
    scene = bpy.context.scene
    ops = bpy.ops.mesh

    def add(op, mat, smooth=False, **kw):
        op(**kw)
        ob = bpy.context.active_object
        ob.data.materials.append(mat)
        if smooth:
            bpy.ops.object.shade_smooth()
        return ob

    add(ops.primitive_plane_add, material("Ground", (0.25, 0.28, 0.34)), size=12)
    monkey = add(
        ops.primitive_monkey_add,
        material("Monkey", (0.72, 0.22, 0.14)),
        True,
        size=2.0,
        location=(0.0, 0.0, 1.3),
        rotation=(-0.3, 0.0, 0.35),
    )
    monkey.modifiers.new("Subdivision", 'SUBSURF').render_levels = 1
    add(
        ops.primitive_torus_add,
        material("Torus", (0.12, 0.45, 0.85)),
        True,
        location=(-2.5, 0.3, 1.1),
        rotation=(1.2, 0.3, 0.2),
        major_radius=0.85,
        minor_radius=0.28,
    )
    add(
        ops.primitive_cube_add,
        material("Cube", (0.85, 0.62, 0.12)),
        size=1.4,
        location=(2.5, 0.6, 0.7),
        rotation=(0.0, 0.0, 0.55),
    )

    # 3D arch Bezier curve
    arch_pts = [
        (-2.2, -1.6, 0.3, 1.0, 0.0),
        (-0.8, -1.4, 2.2, 1.6, 0.2),
        (0.8, -1.4, 2.4, 1.4, -0.2),
        (2.2, -1.6, 0.4, 0.9, 0.0),
    ]
    c_mat = material("CurveMat", (0.15, 0.95, 0.75))
    c_mat.openbrush.brush = "NeonPulse" if any(
        b.durable_name == "NeonPulse" for b in load_addon().strokes.stroke_brush_descriptors()
    ) else "Ink"
    add_curve("ArchCurve", arch_pts, mat=c_mat, curve_type='BEZIER')

    # Grease Pencil v3 ring in front-left
    if hasattr(bpy.data, "grease_pencils") and bpy.app.version >= (4, 3, 0):
        ring_pts = [
            (
                -1.6 + 0.55 * math.cos(i * 2.0 * math.pi / 20),
                -2.2,
                2.0 + 0.55 * math.sin(i * 2.0 * math.pi / 20),
                0.045,
                1.0,
            )
            for i in range(20)
        ]
        add_gpencil_v3("GPRing", ring_pts, color=(1.0, 0.35, 0.08, 1.0), cyclic=True)

    bpy.ops.object.camera_add(location=(0.5, -8.2, 3.2), rotation=(1.28, 0.0, 0.06))
    scene.camera = bpy.context.active_object
    scene.camera.data.lens = 40

    r = scene.render
    r.engine = 'OPENBRUSH'
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.image_settings.file_format = 'PNG'
    bpy.ops.openbrush.standard_view()
    return scene
