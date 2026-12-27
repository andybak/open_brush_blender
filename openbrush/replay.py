"""Recreate one recorded Open Brush stroke in canvas units, without Blender or wgpu."""

import numpy as np

from .canvas import Canvas, Pointer
from .math3d import Color, Quat, Vec3
from .stroke import ControlPoint, Stroke


def replay_stroke(brush, positions, orientations, pressures, timestamps, *, size, scale, color, seed, point_colors=None):
    """Accept recorded xyzw rotations or already evaluated pointer quaternions."""
    canvas = Canvas()
    line = Stroke()
    line.m_IntendedCanvas = canvas
    line.m_BrushGuid = brush.brush_guid
    line.m_BrushSize = float(size)
    line.m_BrushScale = float(scale)
    line.m_Color = Color(*color)
    line.m_Seed = int(seed)
    points = []
    for p, q, pressure, timestamp in zip(positions, orientations, pressures, timestamps, strict=True):
        if not isinstance(q, Quat):
            q = Quat(*(q if any(q) else (0, 0, 0, 1)))
        points.append(ControlPoint(Vec3(*p), q, float(pressure), int(timestamp)))
    line.m_ControlPoints = points
    line.m_ControlPointsToDrop = [False] * len(points)
    mesh = Pointer(canvas).RecreateLineFromMemory(line)
    if mesh is None or not mesh.num_verts or not mesh.num_tris:
        return None
    if point_colors is not None:
        # Use the nearest control point, bounding temporary memory for long strokes.
        positions = np.asarray(positions)
        colors = np.ones((mesh.num_verts, 4), dtype=np.float32)
        if mesh.colors is not None:
            colors[:, 3] = mesh.colors[:, 3] / 255.0
        step = max(1, 1_000_000 // len(positions))
        for start in range(0, mesh.num_verts, step):
            delta = mesh.vertices[start:start + step, None] - positions
            nearest = np.einsum("ijk,ijk->ij", delta, delta).argmin(axis=1)
            colors[start:start + step, :3] = point_colors[nearest]
        mesh.colors = colors
    return mesh
