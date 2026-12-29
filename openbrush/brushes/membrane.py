"""Port of Assets/Scripts/Brushes/MembraneBrush.cs and Mesh Processing/MembraneFill.cs.

A square grid is stretched over the closed stroke: its rim follows the stroke by arc
length, and each inner vertex is a fixed blend of the rim. Every vertex is therefore a
blend of control points, so positions and per-point colors go through the same code.

Only finished strokes are built, without the live preview. The faceted option isn't
ported, as none of Open Brush's brushes use it. The grid's size is constant because
those brushes all have the same vertex budget, which it fits inside.
"""

from __future__ import annotations

import colorsys
import functools
import math
from collections import namedtuple
from typing import List, Optional

import numpy as np

from ..geometry_pool import MeshData, Semantic, VertexLayout
from ..math3d import Quat, TrTransform, Vec3, compute_minimal_rotation_frame
from .base import METERS_TO_UNITS
from .geometry_brush import GeometryBrush

_GRID = 24
_RELAXATION_STEPS = 192
_BOUNDARY_SUBDIVISIONS = 4
_RIM = 4 * _GRID
_BOUNDARY = _RIM * _BOUNDARY_SUBDIVISIONS

_Topology = namedtuple("_Topology", "rim inner influences coarse triangles uvs")


def _rim_index(i: int) -> int:
    side, offset = divmod(i, _GRID)
    stride = _GRID + 1
    return (offset, offset * stride + _GRID, _GRID * stride + _GRID - offset, (_GRID - offset) * stride)[side]


@functools.lru_cache(maxsize=1)
def _topology() -> _Topology:
    """Everything that's the same for every stroke."""
    n, stride = _GRID, _GRID + 1
    count = stride * stride
    rim = np.array([_rim_index(i) for i in range(_RIM)])

    # How much each part of the rim pulls on each vertex, after relaxing from the rim's mean
    weights = np.full((count, _RIM), 1 / _RIM, dtype=np.float32)
    weights[rim] = np.eye(_RIM, dtype=np.float32)
    weights = weights.reshape(stride, stride, _RIM)
    for _ in range(_RELAXATION_STEPS):
        weights[1:-1, 1:-1] = (weights[1:-1, :-2] + weights[1:-1, 2:] + weights[:-2, 1:-1] + weights[2:, 1:-1]) * 0.25
    inner = np.setdiff1d(np.arange(count), rim)
    influences = weights.reshape(count, _RIM)[inner].astype(np.float64)

    uvs = [(i % stride / n, i // stride / n) for i in range(count)]
    position = {int(index): i for i, index in enumerate(rim)}
    boundary = []  # Vertex numbers of the refined rim
    for i in range(_BOUNDARY):
        start, sub = divmod(i, _BOUNDARY_SUBDIVISIONS)
        a, b = uvs[rim[start]], uvs[rim[(start + 1) % _RIM]]
        if sub:
            boundary.append(len(uvs))
            t = sub / _BOUNDARY_SUBDIVISIONS
            uvs.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
        else:
            boundary.append(int(rim[start]))

    def edge(a, b):
        """The first corner, and any refined vertices between it and the next."""
        i, j = position.get(a), position.get(b)
        if i is None or j is None or (i - j) % _RIM not in (1, _RIM - 1):
            return [a]
        step = 1 if (i + 1) % _RIM == j else -1
        return [a] + [boundary[(i * _BOUNDARY_SUBDIVISIONS + step * k) % _BOUNDARY] for k in range(1, _BOUNDARY_SUBDIVISIONS)]

    triangles, coarse = [], []
    for y in range(n):
        for x in range(n):
            corner = y * stride + x
            for a, b, c in ((corner, corner + 1, corner + stride + 1), (corner, corner + stride + 1, corner + stride)):
                polygon = edge(a, b) + edge(b, c) + edge(c, a)
                if len(polygon) == 3:
                    triangles.append((a, b, c))
                    continue
                center = len(uvs)
                coarse.append((a, b, c))
                uvs.append(tuple(sum(uvs[v][k] for v in (a, b, c)) / 3 for k in range(2)))
                triangles += [(p, q, center) for p, q in zip(polygon, polygon[1:] + polygon[:1])]
    return _Topology(rim, inner, influences, np.array(coarse), np.array(triangles, dtype=np.int32),
                     np.array(uvs, dtype=np.float32))


class MembraneFill:
    """A membrane over a closed path. Use `create`, which returns None if the path is too thin to fill."""

    def __init__(self, path: np.ndarray, lengths: np.ndarray):
        distances = lengths[-1] * np.arange(_BOUNDARY) / _BOUNDARY
        self._segments = np.minimum(np.searchsorted(lengths, distances, side="right") - 1, len(path) - 1)
        spans = np.diff(lengths)[self._segments]
        self._blend = np.divide(distances - lengths[self._segments], spans, out=np.zeros(_BOUNDARY), where=spans > 0)
        self.boundary = self.on_boundary(path)
        self.vertices = self.spread(self.boundary)

    @classmethod
    def create(cls, path, tolerance: float = 0.0) -> Optional["MembraneFill"]:
        path = np.asarray(path, dtype=np.float64)
        if len(path) < 2 or not np.isfinite(path).all():
            return None
        steps = np.linalg.norm(np.roll(path, -1, axis=0) - path, axis=1)
        lengths = np.concatenate([[0.0], np.cumsum(steps)])
        offsets = path - path[0]
        squared = (offsets**2).sum(axis=1)
        longest = squared.max()
        if lengths[-1] <= 0 or longest <= 0:
            return None
        width = max(math.sqrt(longest) * 0.025, max(0.0, tolerance) * 0.2)
        areas = (np.cross(offsets[squared.argmax()], offsets)**2).sum(axis=1)
        if not (areas >= width * width * longest).any():
            return None
        return cls(path, lengths)

    def on_boundary(self, values: np.ndarray) -> np.ndarray:
        """Values for each point of the path, as values for each point of the refined rim."""
        following = (self._segments + 1) % len(values)
        return values[self._segments] + (values[following] - values[self._segments]) * self._blend[:, None]

    @staticmethod
    def spread(boundary: np.ndarray) -> np.ndarray:
        """Values for each point of the refined rim, as values for every vertex."""
        t = _topology()
        coarse_rim = boundary[::_BOUNDARY_SUBDIVISIONS]
        grid = np.empty(((_GRID + 1) ** 2, boundary.shape[1]))
        grid[t.rim] = coarse_rim
        grid[t.inner] = t.influences @ coarse_rim
        extra = boundary[np.arange(_BOUNDARY) % _BOUNDARY_SUBDIVISIONS != 0]
        return np.concatenate([grid, extra, grid[t.coarse].mean(axis=1)])

    def normals(self) -> np.ndarray:
        triangles = _topology().triangles
        a, b, c = (self.vertices[triangles[:, i]] for i in range(3))
        faces = np.cross(b - a, c - a)
        normals = np.zeros_like(self.vertices)
        for i in range(3):
            np.add.at(normals, triangles[:, i], faces)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        return np.where(lengths > 0, normals / np.where(lengths > 0, lengths, 1), (0.0, 1.0, 0.0))


def _tint(rgb: np.ndarray) -> np.ndarray:
    """The outline's color, which contrasts with the fill's."""
    result = np.empty_like(rgb)
    for i, color in enumerate(rgb):
        hue, saturation, value = colorsys.rgb_to_hsv(*np.clip(color, 0, 1))
        result[i] = colorsys.hsv_to_rgb(hue, saturation, value * 0.5 if value >= 0.5 else (value + 1) * 0.5)
    return result


class MembraneBrush(GeometryBrush):
    PREFAB_CLASS = "MembraneBrush"
    CSHARP_SOURCE = "Assets/Scripts/Brushes/MembraneBrush.cs"

    def __init__(self):
        super().__init__(b_can_batch=True, upper_bound_verts_per_knot=1, b_double_sided=False)
        self.m_SimplifyTolerance = 0.0
        self.m_OutlineWidth = 0.0
        self._update_count = 0
        self._knot_sources: List[int] = []
        self._fill: Optional[MembraneFill] = None
        self._has_outline = False

    def InitBrush(self, desc, localPointerXf: TrTransform):
        super().InitBrush(desc, localPointerXf)
        self.m_SimplifyTolerance = float(desc.get("m_SimplifyTolerance", 0.0))
        self.m_OutlineWidth = float(desc.get("m_OutlineWidth", 0.0))
        self.SetDoubleSided(desc)
        self.m_geometry.Layout = self.GetVertexLayout(desc)
        self._update_count = 0
        self._knot_sources = [-1, -1]

    init_brush = InitBrush

    def GetVertexLayout(self, desc) -> VertexLayout:
        layout = VertexLayout(bUseColors=True, bUseNormals=True)
        layout.uv0Size = 3
        layout.uv0Semantic = Semantic.XyIsUvZIsDistance
        return layout

    get_vertex_layout = GetVertexLayout

    def GetSpawnInterval(self, pressure01: float) -> float:
        return self.m_Desc.m_SolidMinLengthMeters_PS * self.POINTER_TO_LOCAL * METERS_TO_UNITS

    get_spawn_interval = GetSpawnInterval

    def UpdatePositionImpl(self, pos: Vec3, ori: Quat, pressure: float) -> bool:
        # Note which control point each knot came from, for BlendPointColors
        self._knot_sources[len(self.m_knots) - 1] = self._update_count
        keep = super().UpdatePositionImpl(pos, ori, pressure)
        if keep:
            self._knot_sources.append(self._update_count)
        self._update_count += 1
        return keep

    update_position_impl = UpdatePositionImpl

    def ControlPointsChanged(self, iKnot0: int):
        pass  # It depends on the whole stroke, so it's built once the stroke is finished

    control_points_changed = ControlPointsChanged

    def FinalizeSolitaryBrush(self):
        layout = self.m_geometry.Layout
        super().FinalizeSolitaryBrush()
        path = [tuple(knot.point.m_Pos) for knot in self.m_knots]
        size = self.m_BaseSize_PS * self.POINTER_TO_LOCAL
        fill = self._fill = MembraneFill.create(path, self.m_SimplifyTolerance * size)
        if fill is None:
            return self.mesh_data
        topology = _topology()
        vertices, normals, uvs, triangles = fill.vertices, fill.normals(), topology.uvs, topology.triangles
        outline = self._make_outline(fill.boundary, self.m_OutlineWidth * size) if self.m_OutlineWidth > 0 else None
        self._has_outline = outline is not None
        if outline is not None:
            triangles = np.concatenate([triangles, outline[3] + len(vertices)])
            vertices, normals, uvs = (np.concatenate(pair) for pair in zip((vertices, normals, uvs), outline))

        base = np.array([self.m_Color.r, self.m_Color.g, self.m_Color.b]) / 255
        rgb = self._blend_colors(np.tile(base, (len(path), 1)))
        alpha = np.full((len(rgb), 1), self.m_Color.a / 255)
        colors = np.rint(np.hstack([rgb, alpha]) * 255).astype(np.uint8)
        uvs = np.column_stack([uvs, np.full(len(uvs), self.m_BaseSize_PS)])
        if self.m_bDoubleSided:
            vertices, colors, uvs = (np.repeat(a, 2, axis=0) for a in (vertices, colors, uvs))
            normals = np.stack([normals, -normals], axis=1).reshape(-1, 3)
            back = triangles[:, [0, 2, 1]] * 2 + 1
            triangles = np.stack([triangles * 2, back], axis=1).reshape(-1, 3)
        self.mesh_data = MeshData(
            vertices=vertices.astype(np.float32), triangles=triangles.astype(np.int32), layout=layout,
            normals=normals.astype(np.float32), colors=colors, uv0=uvs.astype(np.float32))
        self.mesh_data.recalculate_bounds()
        return self.mesh_data

    finalize_solitary_brush = FinalizeSolitaryBrush

    def BlendPointColors(self, point_colors) -> np.ndarray:
        """RGB for every vertex of the finished mesh, given one for every control point."""
        base = np.array([[self.m_Color.r, self.m_Color.g, self.m_Color.b]]) / 255
        # Like Open Brush, the knot from before the first control point keeps the stroke's own color
        rgb = self._blend_colors(np.concatenate([np.asarray(point_colors)[:, :3], base])[self._knot_sources])
        return np.repeat(rgb, self.NS, axis=0)

    def _blend_colors(self, knot_colors: np.ndarray) -> np.ndarray:
        boundary = self._fill.on_boundary(knot_colors)
        colors = self._fill.spread(boundary)
        if self._has_outline:
            tinted = _tint(boundary)
            colors = np.concatenate([colors, np.repeat(np.concatenate([tinted, tinted[:1]]), 8, axis=0)])
        return colors

    def _make_outline(self, boundary: np.ndarray, radius: float):
        """A square tube around the rim, as (vertices, normals, uvs, triangles). None if it can't be made."""
        points = [Vec3(*p) for p in boundary]
        count = len(points)
        orientation = self.m_knots[1].point.m_Orient
        frames: List[Quat] = []
        for i, point in enumerate(points):
            before, after = points[i - 1], points[(i + 1) % count]
            choices = [after - before, after - point, point - before]
            if frames:
                choices.append(frames[-1] * Vec3.forward)
            tangent = next((c.normalized for c in choices if c.sqr_magnitude >= 1e-12), None)
            if tangent is None:
                return None
            if frames:
                frames.append(compute_minimal_rotation_frame(tangent, frames[-1], orientation))
            else:
                up, right, forward = (orientation * axis for axis in (Vec3.up, Vec3.right, Vec3.forward))
                # The axis least like the direction of travel. Ties go to right, then forward, as in Open Brush
                bootstrap = up if abs(Vec3.dot(up, tangent)) < abs(Vec3.dot(right, tangent)) else right
                if abs(Vec3.dot(forward, tangent)) < abs(Vec3.dot(bootstrap, tangent)):
                    bootstrap = forward
                frames.append(Quat.look_rotation(tangent, bootstrap))

        # Spread the twist left over at the end along the whole rim, so that it joins up
        first_tangent = frames[0] * Vec3.forward
        frames.append(compute_minimal_rotation_frame(first_tangent, frames[-1], orientation))
        end_up, start_up = frames[-1] * Vec3.up, frames[0] * Vec3.up
        twist = Vec3.angle(end_up, start_up)
        if Vec3.dot(first_tangent, Vec3.cross(end_up, start_up)) < 0:
            twist = -twist

        ups, rights = np.empty((count + 1, 3)), np.empty((count + 1, 3))
        for i, frame in enumerate(frames):
            frame = Quat.angle_axis(twist * i / count, frame * Vec3.forward) * frame
            ups[i], rights[i] = tuple(frame * Vec3.up), tuple(frame * Vec3.right)
        centers = np.concatenate([boundary, boundary[:1]])
        vertices, normals = np.empty((count + 1, 8, 3)), np.empty((count + 1, 8, 3))
        uvs = np.empty((count + 1, 8, 2))
        uvs[:, :, 0] = np.arange(count + 1)[:, None] / count
        for corner in range(4):
            def direction(angle):
                return -math.cos(angle) * ups - math.sin(angle) * rights

            angle = corner * math.pi / 2
            vertices[:, 2 * corner] = vertices[:, 2 * corner + 1] = centers + radius * direction(angle)
            normals[:, 2 * corner] = direction(angle - math.pi / 4)
            normals[:, 2 * corner + 1] = direction(angle + math.pi / 4)
            uvs[:, 2 * corner, 1] = corner / 4 if corner else 1
            uvs[:, 2 * corner + 1, 1] = corner / 4
        triangles = []
        for ring in range(0, count * 8, 8):
            following = ring + 8
            for side in range(4):
                start, end = side * 2 + 1, (side + 1) % 4 * 2
                triangles += [(ring + start, following + start, following + end), (ring + start, following + end, ring + end)]
        return vertices.reshape(-1, 3), normals.reshape(-1, 3), uvs.reshape(-1, 2), np.array(triangles)


__all__ = ["MembraneBrush", "MembraneFill"]
