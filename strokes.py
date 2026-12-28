"""Pure Python/NumPy bridge from captured Blender scenes to Open Brush DrawItems.

No ``bpy`` imports live here so viewport rendering can safely run on a
background thread.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .openbrush.brushes import STROKE_BRUSH_CLASSES
from .openbrush.replay import replay_stroke
from .openbrush.catalog import BrushCatalog, BrushDescriptor
from .openbrush.geometry_pool import MeshData, Semantic, TexcoordInfo, VertexLayout
from .openbrush.math3d import (
    Quat,
    Vec3,
)
from .openbrush.render import DrawItem
from .scene_graph import R_B2OB

INK_GUID = "f5c336cf-5108-4b40-ade9-c687504385ab"
MAX_CHUNK_PTS = 250


# ======================================================================================
# Color & Coordinate Helpers
# ======================================================================================

def linear_to_srgb_rgb(rgb: Sequence[float]) -> Tuple[float, float, float]:
    """Convert scene-linear Rec.709 RGB to sRGB [0, 1]."""
    c = np.clip(np.asarray(rgb[:3], dtype=np.float64), 0.0, 1.0)
    out = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return float(out[0]), float(out[1]), float(out[2])


def srgb_to_linear_array(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float array [0, 1] to scene-linear Rec.709 float32."""
    c = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def blender_to_ob_points(pts: np.ndarray, scene_scale: float) -> np.ndarray:
    """(N, 3) Blender Z-up meters -> Open Brush Y-up scaled units."""
    return (np.asarray(pts, dtype=np.float64) @ R_B2OB.T) * float(scene_scale)


def blender_to_ob_normals(norms: np.ndarray) -> np.ndarray:
    """(N, 3) Blender Z-up normals -> Open Brush Y-up normals."""
    return np.asarray(norms, dtype=np.float64) @ R_B2OB.T


def ob_to_blender_points(pts: np.ndarray, scene_scale: float) -> np.ndarray:
    """(N, 3) Open Brush Y-up scaled units -> Blender Z-up meters."""
    inv_scale = 1.0 / max(float(scene_scale), 1e-9)
    return (np.asarray(pts, dtype=np.float64) @ R_B2OB) * inv_scale


def _record_cache(rec) -> dict:
    """Per-record memo for camera-independent results.

    Capture records are reused by the viewport until their object changes, so
    anything cached here is invalidated with them.
    """
    cache = rec.__dict__.get("_ob_cache")
    if cache is None:
        cache = rec._ob_cache = {}
    return cache


def _stable_seed(*parts) -> int:
    h = hashlib.blake2b(digest_size=4)
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return int.from_bytes(h.digest(), "little") & 0x7FFFFFFF


# ======================================================================================
# Brush Catalog Helpers
# ======================================================================================

def _ensure_catalog() -> None:
    if not BrushCatalog._initialized:
        BrushCatalog.init()


def stroke_brush_descriptors() -> List[BrushDescriptor]:
    """All unique manifest stroke-generating brush descriptors, sorted by durable name."""
    _ensure_catalog()
    by_name = {}
    for desc in BrushCatalog.manifest_brushes():
        if desc.prefab_class not in STROKE_BRUSH_CLASSES:
            continue
        name = desc.durable_name
        if not name:
            continue
        existing = by_name.get(name)
        if existing is None or (existing.hidden_in_gui and not desc.hidden_in_gui):
            by_name[name] = desc
    return sorted(by_name.values(), key=lambda d: d.durable_name.lower())


_BRUSH_NAME_INDEX: Optional[Tuple[dict, dict, dict]] = None


def _brush_name_index() -> Tuple[dict, dict, dict]:
    global _BRUSH_NAME_INDEX
    if _BRUSH_NAME_INDEX is None:
        exact = {}
        lower = {}
        compact = {}
        ambiguous_compact = set()
        for desc in stroke_brush_descriptors():
            name = desc.durable_name
            exact[name] = name
            low = name.lower()
            lower.setdefault(low, name)
            comp = low.replace(" ", "")
            if comp in ambiguous_compact:
                continue
            existing = compact.get(comp)
            if existing is None:
                compact[comp] = name
            elif existing != name:
                del compact[comp]
                ambiguous_compact.add(comp)
        _BRUSH_NAME_INDEX = (exact, lower, compact)
    return _BRUSH_NAME_INDEX


def match_brush_name(name: Optional[str]) -> Optional[str]:
    """Return the canonical stroke brush durable name matching ``name``, or None."""
    if not name:
        return None
    s = str(name)
    exact, lower, compact = _brush_name_index()
    hit = exact.get(s)
    if hit is not None:
        return hit
    low = s.strip().lower()
    if not low:
        return None
    hit = lower.get(low)
    if hit is not None:
        return hit
    return compact.get(low.replace(" ", ""))


def resolve_descriptor(name_or_guid: Optional[str]) -> BrushDescriptor:
    """Resolve a brush durable name or GUID, defaulting to Ink."""
    _ensure_catalog()
    if name_or_guid:
        desc = BrushCatalog.get_brush_by_name(str(name_or_guid))
        if desc is not None and desc.prefab_class in STROKE_BRUSH_CLASSES:
            return desc
        desc = BrushCatalog.get_brush(str(name_or_guid))
        if desc is not None and desc.prefab_class in STROKE_BRUSH_CLASSES:
            return desc
    ink = BrushCatalog.get_brush(INK_GUID)
    if ink is not None:
        return ink
    descs = stroke_brush_descriptors()
    if not descs:
        raise RuntimeError("No stroke-generating brushes available in catalog")
    return descs[0]


# ======================================================================================
# Polyline -> Open Brush DrawItems
# ======================================================================================

def _dedupe_polyline(
    pts: np.ndarray,
    radii: np.ndarray,
    tilts: Optional[np.ndarray],
    eps: float = 1e-6,
):
    if len(pts) < 2:
        return pts, radii, tilts
    keep = [0]
    last = pts[0]
    for i in range(1, len(pts)):
        d = pts[i] - last
        if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > eps * eps:
            keep.append(i)
            last = pts[i]
    idx = np.asarray(keep, dtype=np.int32)
    return pts[idx], radii[idx], (tilts[idx] if tilts is not None else None)


def _sqr_rows(v: np.ndarray) -> np.ndarray:
    """Row-wise ``Vec3.sqr_magnitude``, in the same operation order."""
    return v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2]


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    """Row-wise ``Vec3.normalized``: zero vector at or below magnitude 1e-5."""
    m = np.sqrt(_sqr_rows(v))
    out = np.zeros_like(v)
    ok = m > 1e-5
    out[ok] = v[ok] / m[ok, None]
    return out


def _cross_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise ``Vec3.cross``, in the same operation order."""
    return np.stack(
        (
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ),
        axis=-1,
    )


def _orient_polyline(pts_ob: np.ndarray, tilts: Optional[np.ndarray], cam) -> List[Quat]:
    """Compute per-point orientations matching Open Brush's brush convention.

    QuadStrip*, FlatGeometryBrush, and ThickGeometryBrush take
    ``m_Orient * Vec3.forward`` as the ribbon surface normal and cross it with
    the movement tangent to compute the ribbon's right/width vector.
    TubeBrush computes its own minimal-rotation frame from the movement tangent.

    Tangents, view vectors and cross products are computed for all points at
    once with the same float operations as ``math3d.Vec3``; only the sign
    continuity scan and the quaternion construction run per point.
    """
    pts = np.asarray(pts_ob, dtype=np.float64)
    n = len(pts)
    cam_back = Vec3(float(cam.cam_back_ob[0]), float(cam.cam_back_ob[1]), float(cam.cam_back_ob[2]))
    if cam_back.sqr_magnitude < 1e-10:
        cam_back = Vec3.forward
    else:
        cam_back = cam_back.normalized
    back = np.array([cam_back.x, cam_back.y, cam_back.z], dtype=np.float64)

    t_raw = np.empty_like(pts)
    t_raw[0] = pts[1] - pts[0]
    t_raw[n - 1] = pts[n - 1] - pts[n - 2]
    if n > 2:
        t_raw[1:-1] = pts[2:] - pts[:-2]
    tangent = _normalize_rows(t_raw)
    tangent[_sqr_rows(t_raw) < 1e-12] = (1.0, 0.0, 0.0)

    if cam.is_ortho:
        to_cam = np.broadcast_to(back, pts.shape).copy()
    else:
        cam_pos = np.array([float(v) for v in cam.cam_pos_ob[:3]], dtype=np.float64)
        diff = cam_pos[None, :] - pts
        to_cam = _normalize_rows(diff)
        to_cam[_sqr_rows(diff) <= 1e-10] = back

    up_raw = _cross_rows(to_cam, tangent)
    small = (_sqr_rows(up_raw) < 1e-8).tolist()
    up_n = _normalize_rows(up_raw).tolist()
    tan_l = tangent.tolist()

    # Sequential part: fallback axis for strokes parallel to the view ray, and
    # keeping the ribbon's facing sign consistent along the stroke.
    ups = []
    prev = None
    for i in range(n):
        if small[i]:
            tx, ty, tz = tan_l[i]
            fx, fy, fz = prev if prev is not None else (0.0, 1.0, 0.0)
            ux, uy, uz = fy * tz - fz * ty, fz * tx - fx * tz, fx * ty - fy * tx
            if ux * ux + uy * uy + uz * uz < 1e-8:  # cross(Vec3.right, tangent)
                ux, uy, uz = 0.0 * tz - 0.0 * ty, 0.0 * tx - 1.0 * tz, 1.0 * ty - 0.0 * tx
            m = math.sqrt(ux * ux + uy * uy + uz * uz)
            u = (ux / m, uy / m, uz / m) if m > 1e-5 else (0.0, 0.0, 0.0)
        else:
            u = up_n[i]
        if prev is not None and u[0] * prev[0] + u[1] * prev[1] + u[2] * prev[2] < -0.5:
            u = (-u[0], -u[1], -u[2])
        ups.append(u)
        prev = u

    up = np.asarray(ups, dtype=np.float64).reshape(n, 3)
    normal_raw = _cross_rows(tangent, up)
    normal = _normalize_rows(normal_raw)
    flat = _sqr_rows(normal_raw) <= 1e-8
    normal[flat] = to_cam[flat]

    quats: List[Quat] = []
    tilt_l = tilts.tolist() if tilts is not None else None
    for i, ((nx, ny, nz), (ux, uy, uz)) in enumerate(zip(normal.tolist(), ups)):
        frame = Quat.look_rotation(Vec3(nx, ny, nz), Vec3(ux, uy, uz))
        if tilt_l is not None and abs(float(tilt_l[i])) > 1e-6:
            tilt_deg = math.degrees(float(tilt_l[i]))
            frame = Quat.angle_axis(tilt_deg, Vec3(*tan_l[i])) * frame
        quats.append(frame)
    return quats


def _attribute_orientations(pts_ob: np.ndarray, rows: np.ndarray) -> List[Quat]:
    """Orientations from per-point ``(n, 7)`` tilt, normal and up (Blender space).

    A zero up vector becomes ``cross(normal, tangent)``, the direction across the
    ribbon, as in ``_orient_polyline``.
    """
    pts = np.asarray(pts_ob, dtype=np.float64)
    tangent = np.empty_like(pts)
    tangent[0] = pts[1] - pts[0]
    tangent[-1] = pts[-1] - pts[-2]
    tangent[1:-1] = pts[2:] - pts[:-2]
    tangent = _normalize_rows(tangent)
    normal = _normalize_rows(blender_to_ob_normals(rows[:, 1:4]))
    up = blender_to_ob_normals(rows[:, 4:7])
    unset = _sqr_rows(up) < 1e-12
    up[unset] = _cross_rows(normal, tangent)[unset]

    quats: List[Quat] = []
    for tilt, n, u, t in zip(rows[:, 0].tolist(), normal.tolist(), up.tolist(), tangent.tolist()):
        frame = Quat.look_rotation(Vec3(*n), Vec3(*u))
        if abs(tilt) > 1e-6:
            frame = Quat.angle_axis(math.degrees(tilt), Vec3(*t)) * frame
        quats.append(frame)
    return quats


def _build_chunk_mesh(
    desc: BrushDescriptor,
    pts_ob: np.ndarray,
    radii_ob: np.ndarray,
    quats: List[Quat],
    color_srgb: Tuple[float, float, float],
    alpha: float,
    brush_size_ob: float,
    max_radius_ob: float,
    seed: int,
    time_offset_ms: int = 0,
    brush_scale: float = 1.0,
) -> Optional[MeshData]:
    if len(pts_ob) < 2:
        return None
    pressures = np.clip(radii_ob / max(max_radius_ob, 1e-6), 0.05, 1.0)
    times = range(time_offset_ms, time_offset_ms + 16 * len(pts_ob), 16)
    try:
        return replay_stroke(
            desc, pts_ob.tolist(), quats, pressures, times,
            size=max(1e-3, brush_size_ob) / brush_scale, scale=brush_scale,
            color=tuple(float(np.clip(c, 0, 1)) for c in (*color_srgb, alpha)), seed=seed,
        )
    except Exception:
        return None


def polyline_to_draw_items(
    pts_b: np.ndarray,
    radii_b: np.ndarray,
    color_srgb: Tuple[float, float, float],
    alpha: float,
    brush_name: str,
    size_scale: float,
    scene_scale: float,
    seed: int,
    cam,
    *,
    tilts: Optional[np.ndarray] = None,
    orient: Optional[np.ndarray] = None,
    cyclic: bool = False,
    max_chunk_pts: int = MAX_CHUNK_PTS,
    brush_scale: float = 1.0,
) -> List[DrawItem]:
    """Convert a 3D Blender-space polyline into one or more Open Brush DrawItems.

    ``orient`` holds ``(n, 6)`` normal/up vectors for the ribbon to follow. Without
    it, strokes face the camera. ``tilts`` rotates either one about the stroke.
    """
    pts = np.asarray(pts_b, dtype=np.float64)
    rad = np.asarray(radii_b, dtype=np.float64)
    tlt = np.asarray(tilts, dtype=np.float64) if tilts is not None else None
    if orient is not None:
        # Carry the vectors through the resampling below as extra columns beside tilt.
        tlt = np.column_stack((tlt if tlt is not None else np.zeros(len(pts)), orient))
    if len(pts) < 2 or alpha <= 0.001:
        return []

    if cyclic and len(pts) >= 3:
        pts = np.concatenate((pts, pts[:1]), axis=0)
        rad = np.concatenate((rad, rad[:1]), axis=0)
        if tlt is not None:
            tlt = np.concatenate((tlt, tlt[:1]), axis=0)

    pts, rad, tlt = _dedupe_polyline(pts, rad, tlt)
    if len(pts) < 2:
        return []

    # QuadStrip* brushes require at least 3-4 control points to emit quads;
    # subdivide sparse straight edges/curves cleanly.
    if len(pts) < 4:
        segs = len(pts) - 1
        sub = max(2, int(math.ceil(4.0 / segs)))
        new_pts, new_rad = [], []
        new_tlt = [] if tlt is not None else None
        for i in range(segs):
            ts = np.linspace(0.0, 1.0, sub, endpoint=False)
            new_pts.append(pts[i] + (pts[i + 1] - pts[i]) * ts[:, None])
            new_rad.append(rad[i] + (rad[i + 1] - rad[i]) * ts)
            if new_tlt is not None:
                w = ts[:, None] if tlt.ndim == 2 else ts
                new_tlt.append(tlt[i] + (tlt[i + 1] - tlt[i]) * w)
        new_pts.append(pts[-1:])
        new_rad.append(rad[-1:])
        pts = np.concatenate(new_pts, axis=0)
        rad = np.concatenate(new_rad, axis=0)
        if new_tlt is not None:
            new_tlt.append(tlt[-1:])
            tlt = np.concatenate(new_tlt, axis=0)

    pts_ob = blender_to_ob_points(pts, scene_scale)
    radii_ob = np.maximum(rad * float(scene_scale), 0.0)
    max_radius_ob = float(radii_ob.max())
    if max_radius_ob <= 1e-6:
        return []

    # Open Brush strokes take diameter (width) in Open Brush units.
    brush_size_ob = max(1e-3, 2.0 * max_radius_ob * float(size_scale))
    desc = resolve_descriptor(brush_name)
    if orient is not None:
        quats = _attribute_orientations(pts_ob, tlt)
    else:
        quats = _orient_polyline(pts_ob, tlt, cam)

    items: List[DrawItem] = []
    step = max(2, int(max_chunk_pts) - 1)
    start = 0
    chunk_idx = 0
    n = len(pts_ob)
    while start < n - 1:
        end = min(n, start + max_chunk_pts)
        mesh = _build_chunk_mesh(
            desc=desc,
            pts_ob=pts_ob[start:end],
            radii_ob=radii_ob[start:end],
            quats=quats[start:end],
            color_srgb=color_srgb,
            alpha=alpha,
            brush_size_ob=brush_size_ob,
            max_radius_ob=max_radius_ob,
            seed=(seed + chunk_idx * 97) & 0x7FFFFFFF,
            time_offset_ms=start * 16,
            brush_scale=brush_scale,
        )
        if mesh is not None:
            items.append(DrawItem(mesh=mesh, descriptor=desc))
        if end >= n:
            break
        start += step
        chunk_idx += 1
    return items


# ======================================================================================
# Mesh Surface & Stroke Generation
# ======================================================================================

def _make_submesh_data(
    V_ob: np.ndarray,
    tris_sub: np.ndarray,
    ln_ob: np.ndarray,
    uv_sub: Optional[np.ndarray],
    color_srgb: Tuple[float, float, float],
    alpha: float = 1.0,
) -> Optional[MeshData]:
    nt = len(tris_sub)
    if nt == 0:
        return None
    # Unroll per-corner attributes so hard/crease normals & UV seams stay exact.
    nv = nt * 3
    verts = V_ob[tris_sub.reshape(-1)].astype(np.float32)
    normals = ln_ob.reshape(nv, 3).astype(np.float32)
    indices = np.arange(nv, dtype=np.int32).reshape(nt, 3)

    rgba = np.array(
        [
            int(round(max(0.0, min(1.0, color_srgb[0])) * 255.0)),
            int(round(max(0.0, min(1.0, color_srgb[1])) * 255.0)),
            int(round(max(0.0, min(1.0, color_srgb[2])) * 255.0)),
            int(round(max(0.0, min(1.0, alpha)) * 255.0)),
        ],
        dtype=np.uint8,
    )
    colors = np.broadcast_to(rgba, (nv, 4)).copy()

    if uv_sub is not None:
        uv0 = uv_sub.reshape(nv, 2).astype(np.float32)
    else:
        uv0 = np.zeros((nv, 2), dtype=np.float32)

    layout = VertexLayout(
        texcoord0=TexcoordInfo(2, Semantic.XyIsUv),
        bUseNormals=True,
        bUseColors=True,
    )
    return MeshData(
        vertices=verts,
        triangles=indices,
        layout=layout,
        normals=normals,
        colors=colors,
        uv0=uv0,
    )


# .tilt uses (x, z, y) in Blender coordinates. The renderer also reflects X.
# Apply that reflection after brush generation to preserve pointer handedness.
_TILT_MODEL = np.diag([-1., 1., 1., 1.])


def _imported_brush_item(rec, scene_scale):
    """Recover indexed brush geometry. Particle shaders use vertex_index % 4."""
    data = rec.brush_data
    matrix = data.matrix
    swap = [0, 2, 1]
    length = float(np.linalg.norm(matrix[:3, :3], axis=0).mean()) * scene_scale

    def channel(name, default="Unspecified"):
        values = data.channels.get(name)
        if values is None:
            return None
        result = values.astype(np.float32)
        semantic = data.semantics.get(name, default)
        if semantic in ("Position", "Vector", "UnitlessVector"):
            xyz = values[:, :3] @ matrix[:3, :3].T
            if semantic == "Position":
                xyz += matrix[:3, 3]
            if semantic == "UnitlessVector":
                xyz = _normalize_rows(xyz)
            else:
                xyz *= scene_scale
            result[:, :3] = xyz[:, swap]
        elif semantic == "XyIsUvZIsDistance":
            result[:, 2] *= length
        return result

    def per_vertex(corners):
        result = np.zeros((len(rec.V), corners.shape[-1]), dtype=np.float32)
        result[rec.tris] = corners
        return result

    colors = data.channels["Col"].astype(np.float32)
    rgb = np.maximum(colors[:, :3], 0.)
    colors[:, :3] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    normals = channel("normal_data")
    if normals is None:
        normals = per_vertex(rec.loop_normals)[:, swap]
    uv0 = channel("texcoord0")
    if uv0 is None and rec.loop_uvs is not None:
        uv0 = per_vertex(rec.loop_uvs)
    mesh = MeshData(
        vertices=(rec.V[:, swap] * scene_scale).astype(np.float32),
        triangles=rec.tris.copy(), layout=VertexLayout(bUseNormals=True, bUseColors=True),
        colors=colors, normals=normals, tangents=channel("tangent", "UnitlessVector"),
        uv0=uv0, uv1=channel("texcoord1"), uv2=channel("texcoord2"),
    )
    return DrawItem(mesh=mesh, descriptor=resolve_descriptor(data.guid), transform=_TILT_MODEL)


def _mesh_surface_items(mesh_rec, st) -> List[DrawItem]:
    key = ("surface", float(st.scene_scale), st.mesh_surface, st.surface_shader)
    cache = _record_cache(mesh_rec)
    items = cache.get(key)
    if items is None:
        items = cache[key] = _build_mesh_surface_items(mesh_rec, st)
    return items


def _build_mesh_surface_items(mesh_rec, st) -> List[DrawItem]:
    if getattr(mesh_rec, "brush_data", None) is not None:
        return [_imported_brush_item(mesh_rec, st.scene_scale)]
    V_ob = blender_to_ob_points(mesh_rec.V, st.scene_scale)
    ln_ob = blender_to_ob_normals(mesh_rec.loop_normals.reshape(-1, 3)).reshape(
        mesh_rec.loop_normals.shape
    )
    nlen = np.linalg.norm(ln_ob, axis=2, keepdims=True)
    ln_ob = np.where(nlen > 1e-12, ln_ob / np.maximum(nlen, 1e-12), np.array([0.0, 1.0, 0.0]))

    items: List[DrawItem] = []
    for mat_idx, mat in mesh_rec.materials.items():
        mode = st.mesh_surface if mat.mesh_surface == 'SCENE' else mat.mesh_surface
        if mode == 'NONE':
            continue
        mask = mesh_rec.tri_mat == mat_idx
        if not mask.any():
            continue
        tris_sub = mesh_rec.tris[mask]
        ln_sub = ln_ob[mask]
        uv_sub = mesh_rec.loop_uvs[mask] if mesh_rec.loop_uvs is not None else None
        color_srgb = linear_to_srgb_rgb(mat.color)
        mesh_data = _make_submesh_data(V_ob, tris_sub, ln_sub, uv_sub, color_srgb, 1.0)
        if mesh_data is None:
            continue
        if mode == 'OCCLUDE':
            item = DrawItem(mesh=mesh_data, shader="Unlit", blend_mode="opaque")
            item.depth_only = True
            items.append(item)
        else:
            shader = st.surface_shader if mat.surface_shader == 'SCENE' else mat.surface_shader
            items.append(DrawItem(mesh=mesh_data, shader=shader))
    return items


def _vertex_normals_b(mesh_rec) -> np.ndarray:
    nv = len(mesh_rec.V)
    vn = np.zeros((nv, 3), dtype=np.float64)
    np.add.at(vn, mesh_rec.tris.reshape(-1), mesh_rec.loop_normals.reshape(-1, 3).astype(np.float64))
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(norms > 1e-12, vn / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))


@dataclass
class _EdgeTopology:
    """Unique contour-candidate edges in first-use order (see ``_contour_topology``)."""

    u: np.ndarray
    v: np.ndarray
    counts: np.ndarray  # adjacent triangles per edge
    t0: np.ndarray  # first adjacent triangle
    t1: np.ndarray  # second adjacent triangle (meaningful when counts >= 2)
    sharp: np.ndarray
    dots: np.ndarray  # dot(fn[t0], fn[t1])
    non_manifold: list  # (edge position, adjacent triangle indices) for counts > 2


def _contour_topology(mesh_rec, allowed_mat_mask: np.ndarray):
    """Camera-independent part of contour extraction: face normals and edge adjacency.

    Unique undirected edges are listed in the order triangles first use them,
    the order a dict filled while walking the triangles would give.
    """
    V = mesh_rec.V
    tris = mesh_rec.tris
    p0 = V[tris[:, 0]]
    p1 = V[tris[:, 1]]
    p2 = V[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    flen = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = flen[:, 0] > 1e-12
    fn = np.where(valid[:, None], fn / np.maximum(flen, 1e-12), np.array([0.0, 0.0, 1.0]))
    centers = (p0 + p1 + p2) * (1.0 / 3.0)

    used = np.flatnonzero(valid & np.asarray(allowed_mat_mask, dtype=bool))
    if len(used) == 0:
        e = np.empty(0, dtype=np.int64)
        return fn, centers, _EdgeTopology(e, e, e, e, e, np.empty(0, bool), np.empty(0), [])
    t = tris[used].astype(np.int64)
    a = t.ravel()  # edges (a, b), (b, c), (c, a) of each triangle, in order
    b = t[:, (1, 2, 0)].ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    tri_of = np.repeat(used, 3)
    nv = max(1, len(V))
    keys = lo * nv + hi
    uniq, first, inverse, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    occ = np.argsort(inverse.ravel(), kind="stable")  # occurrences grouped by edge, in order
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    t0 = tri_of[occ[starts]]
    t1 = tri_of[occ[np.minimum(starts + 1, len(occ) - 1)]]

    sharp = np.zeros(len(uniq), dtype=bool)
    if len(mesh_rec.edges) and mesh_rec.sharp_edges.any():
        se = mesh_rec.edges[mesh_rec.sharp_edges].astype(np.int64)
        sharp = np.isin(uniq, np.minimum(se[:, 0], se[:, 1]) * nv + np.maximum(se[:, 0], se[:, 1]))

    f0, f1 = fn[t0], fn[t1]
    dots = f0[:, 0] * f1[:, 0] + f0[:, 1] * f1[:, 1] + f0[:, 2] * f1[:, 2]

    order = np.argsort(first, kind="stable")
    non_manifold = [
        (pos, tri_of[occ[starts[e]:starts[e] + counts[e]]])
        for pos, e in enumerate(order.tolist())
        if counts[e] > 2
    ]
    return fn, centers, _EdgeTopology(
        lo[first][order],
        hi[first][order],
        counts[order],
        t0[order],
        t1[order],
        sharp[order],
        dots[order],
        non_manifold,
    )


def _extract_contour_edges(mesh_rec, cam, crease_angle_deg: float, allowed_mat_mask: np.ndarray, topo_key=None):
    """Select boundary, silhouette, crease, and sharp edges touching front-facing tris."""
    topo = None
    if topo_key is not None:
        cache = _record_cache(mesh_rec)
        topo = cache.get(topo_key)
    if topo is None:
        topo = _contour_topology(mesh_rec, allowed_mat_mask)
        if topo_key is not None:
            cache[topo_key] = topo
    fn, centers, edges = topo
    if len(edges.u) == 0:
        return []

    if cam.is_ortho:
        front = (fn @ cam.cam_back_b) > 0.0
    else:
        to_cam = cam.cam_pos_b[None, :] - centers
        front = (fn * to_cam).sum(axis=1) > 0.0

    crease_cos = math.cos(math.radians(float(crease_angle_deg)))
    f0 = front[edges.t0]
    f1 = front[edges.t1]
    selected = (edges.counts == 1) | (
        (edges.counts == 2)
        & (
            (f0 != f1)  # silhouette
            | (f0 & f1 & (edges.sharp | (edges.dots < crease_cos)))  # sharp / crease
        )
    )
    for pos, adj in edges.non_manifold:
        # Non-manifold: keep if any adjacent face is front-facing
        selected[pos] = bool(front[adj].any())
    return np.stack((edges.u[selected], edges.v[selected]), axis=1).tolist()


def _chain_edges(edges: Sequence[Tuple[int, int]], V: np.ndarray, turn_cos: float = 0.5):
    """Chain undirected edges into smooth vertex-index polylines.

    From each end of a chain, continue along the unused edge that turns least,
    while its direction stays within ``turn_cos`` of the previous edge's. Edge
    directions are normalised once up front instead of at every step.
    """
    if len(edges) == 0:
        return []
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    d = V[E[:, 1]] - V[E[:, 0]]
    ln = np.sqrt(_sqr_rows(d))
    ok = ln > 1e-12
    unit = d.copy()
    unit[ok] = d[ok] / ln[ok, None]  # degenerate edges keep their raw vector
    dirs = unit.tolist()  # direction u -> v; negated when walked v -> u
    okl = ok.tolist()
    el = E.tolist()

    adj = {}
    for idx, (u, v) in enumerate(el):
        if u == v:
            continue
        adj.setdefault(u, []).append((v, idx))
        adj.setdefault(v, []).append((u, idx))

    used = [False] * len(el)
    chains: List[List[int]] = []

    def _direction(eidx: int, start: int):
        x, y, z = dirs[eidx]
        return (x, y, z) if el[eidx][0] == start else (-x, -y, -z)

    def _extend(cur: int, prev: int, eidx: int) -> List[int]:
        out = []
        dpx, dpy, dpz = _direction(eidx, prev)
        while True:
            best = None
            best_dot = turn_cos
            for nxt, e in adj.get(cur, ()):
                if used[e] or not okl[e]:
                    continue
                nx, ny, nz = _direction(e, cur)
                dot = dpx * nx + dpy * ny + dpz * nz
                if dot > best_dot:
                    best_dot = dot
                    best = (nxt, e, nx, ny, nz)
            if best is None:
                return out
            cur, e, dpx, dpy, dpz = best
            used[e] = True
            out.append(cur)

    for idx, (u, v) in enumerate(el):
        if used[idx] or u == v:
            continue
        used[idx] = True
        forward = _extend(v, u, idx)
        backward = _extend(u, v, idx)
        backward.reverse()
        chains.append(backward + [u, v] + forward)
    return chains


def _edges_mode_chains(mesh_rec, mat_set) -> List[List[int]]:
    """Chain polygon edges touching the requested material(s); camera-independent."""
    edges = np.asarray(mesh_rec.edges)
    if len(mat_set) != len(mesh_rec.materials):
        tri_mask = np.isin(mesh_rec.tri_mat, list(mat_set))
        allowed = np.zeros(len(mesh_rec.V), dtype=bool)
        allowed[mesh_rec.tris[tri_mask].reshape(-1)] = True
        edges = edges[allowed[edges[:, 0]] & allowed[edges[:, 1]]]
    return _chain_edges(edges, mesh_rec.V)


def _mesh_stroke_items(mesh_rec, cam, st, check=None) -> List[DrawItem]:
    items: List[DrawItem] = []
    # Group triangles by their effective stroke mode & material settings
    by_mat_mode = {}
    for mat_idx, mat in mesh_rec.materials.items():
        mode = st.mesh_strokes if mat.mesh_strokes == 'SCENE' else mat.mesh_strokes
        if mode == 'NONE':
            continue
        by_mat_mode.setdefault(mode, []).append(mat_idx)
    if not by_mat_mode:
        return items

    cache = _record_cache(mesh_rec)
    vn = cache.get("vertex_normals")
    if vn is None:
        vn = cache["vertex_normals"] = _vertex_normals_b(mesh_rec)
    default_mat = next(iter(mesh_rec.materials.values()), None)
    radius_b = max(1e-4, 0.5 * float(st.mesh_stroke_size))
    surface_mode = st.mesh_surface
    if default_mat is not None and default_mat.mesh_surface != 'SCENE':
        surface_mode = default_mat.mesh_surface
    offset = float(st.mesh_surface_offset) * radius_b if surface_mode != 'NONE' else 0.0

    for mode, mat_indices in by_mat_mode.items():
        mat_set = set(mat_indices)
        primary_mat = mesh_rec.materials[mat_indices[0]]
        brush_name = st.mesh_brush if primary_mat.brush == 'SCENE' else primary_mat.brush
        size_scale = float(primary_mat.size_scale)
        if primary_mat.use_color and primary_mat.color_override is not None:
            color_srgb = linear_to_srgb_rgb(primary_mat.color_override[:3])
        else:
            # Slightly darken surface color or use crisp ink color when surface is shaded
            if surface_mode == 'SHADER':
                color_srgb = linear_to_srgb_rgb([c * 0.15 for c in primary_mat.color[:3]])
            else:
                color_srgb = linear_to_srgb_rgb(primary_mat.color[:3])

        if mode == 'EDGES':
            if len(mesh_rec.edges) == 0:
                continue
            chains_key = ("edge_chains", tuple(mat_indices))
            chains = cache.get(chains_key)
            if chains is None:
                chains = cache[chains_key] = _edges_mode_chains(mesh_rec, mat_set)
        else:  # CONTOURS
            tri_mask = np.isin(mesh_rec.tri_mat, list(mat_set))
            edges = _extract_contour_edges(
                mesh_rec, cam, st.crease_angle, tri_mask, topo_key=("contour_topology", tuple(mat_indices))
            )
            chains = _chain_edges(edges, mesh_rec.V)

        for ci, chain in enumerate(chains):
            if check is not None and ci % 32 == 0:
                check()
            idx = np.asarray(chain, dtype=np.int32)
            cyclic = len(idx) >= 3 and idx[0] == idx[-1]
            if cyclic:
                idx = idx[:-1]
            pts = mesh_rec.V[idx]
            if offset != 0.0:
                pts = pts + vn[idx] * offset
            radii = np.full(len(pts), radius_b, dtype=np.float64)
            seed = _stable_seed(st.seed, st.boil_frame, mesh_rec.name, mode, ci)
            items.extend(
                polyline_to_draw_items(
                    pts,
                    radii,
                    color_srgb,
                    1.0,
                    brush_name,
                    size_scale,
                    st.scene_scale,
                    seed,
                    cam,
                    cyclic=cyclic,
                )
            )
    return items


# ======================================================================================
# Grease Pencil Fill Triangulation
# ======================================================================================

def _project_to_plane(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    centered = pts - c
    # Newell's method for robust polygon normal
    nxt = np.roll(centered, -1, axis=0)
    nx = np.sum((centered[:, 1] - nxt[:, 1]) * (centered[:, 2] + nxt[:, 2]))
    ny = np.sum((centered[:, 2] - nxt[:, 2]) * (centered[:, 0] + nxt[:, 0]))
    nz = np.sum((centered[:, 0] - nxt[:, 0]) * (centered[:, 1] + nxt[:, 1]))
    normal = np.array([nx, ny, nz], dtype=np.float64)
    nlen = float(np.linalg.norm(normal))
    if nlen < 1e-12:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return centered @ vt[:2].T
    normal /= nlen
    up = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(up, normal)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(normal, u)
    return np.stack((centered @ u, centered @ v), axis=1)


def _signed_area_2d(p: np.ndarray) -> float:
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _triangulate_polygon_3d(pts: np.ndarray) -> np.ndarray:
    """Ear-clip a simple 3D polygon into (M, 3) triangle indices.

    Walks a linked ring of vertices. Only reflex (or collinear) vertices can lie
    inside a candidate ear of a simple polygon, so only they are tested, all at
    once with NumPy. Clipping an ear changes only its two neighbours' angles,
    so only they are re-classified. Typical cost is
    O(n * reflex) instead of the O(n^3) of rescanning every vertex per ear.
    Self-intersecting or degenerate loops that run out of ears fall back to a
    fan over the remaining vertices.
    """
    n = len(pts)
    if n < 3:
        return np.empty((0, 3), dtype=np.int32)
    if n == 3:
        return np.array([[0, 1, 2]], dtype=np.int32)
    p2 = _project_to_plane(pts)
    ring = np.arange(n)
    if _signed_area_2d(p2) < 0.0:
        ring = ring[::-1].copy()
    x = p2[ring, 0].astype(np.float64)
    y = p2[ring, 1].astype(np.float64)
    xl, yl = x.tolist(), y.tolist()
    nxt = list(range(1, n)) + [0]
    prv = [n - 1] + list(range(n - 1))
    alive = np.ones(n, dtype=bool)

    def cross(i: int) -> float:
        a, c = prv[i], nxt[i]
        return (xl[i] - xl[a]) * (yl[c] - yl[a]) - (yl[i] - yl[a]) * (xl[c] - xl[a])

    reflex = np.array([cross(i) <= 1e-10 for i in range(n)], dtype=bool)

    def is_ear(i: int) -> bool:
        if cross(i) <= 1e-10:
            return False
        a, c = prv[i], nxt[i]
        cand = reflex & alive
        cand[a] = cand[i] = cand[c] = False
        k = np.flatnonzero(cand)
        if len(k) == 0:
            return True
        px, py = x[k], y[k]
        ax, ay, bx, by, cx, cy = xl[a], yl[a], xl[i], yl[i], xl[c], yl[c]
        # Same sign test as a point-in-triangle check with a 1e-10 tolerance;
        # points on an edge count as inside.
        d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
        d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
        d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
        has_neg = (d1 < -1e-10) | (d2 < -1e-10) | (d3 < -1e-10)
        has_pos = (d1 > 1e-10) | (d2 > 1e-10) | (d3 > 1e-10)
        return not bool((~(has_neg & has_pos)).any())

    tris = []
    remaining = n
    ear = 0
    stop = prv[0]
    while remaining > 3:
        a, c = prv[ear], nxt[ear]
        if is_ear(ear):
            tris.append((ring[a], ring[ear], ring[c]))
            nxt[a], prv[c] = c, a
            alive[ear] = False
            remaining -= 1
            for j in (a, c):
                reflex[j] = cross(j) <= 1e-10
            ear = c
            stop = a
            continue
        if ear == stop:
            # No ear left: fan over the remaining loop (self-intersecting input).
            rest = [int(ring[i]) for i in np.flatnonzero(alive)]
            for i in range(1, len(rest) - 1):
                tris.append((rest[0], rest[i], rest[i + 1]))
            return np.asarray(tris, dtype=np.int32)
        ear = c
    rest = [int(ring[i]) for i in np.flatnonzero(alive)]
    tris.append((rest[0], rest[1], rest[2]))
    return np.asarray(tris, dtype=np.int32)


def _gp_fill_item(stroke, scene_scale: float) -> Optional[DrawItem]:
    key = ("fill", float(scene_scale))
    cache = _record_cache(stroke)
    if key not in cache:
        cache[key] = _build_gp_fill_item(stroke, scene_scale)
    return cache[key]


def _build_gp_fill_item(stroke, scene_scale: float) -> Optional[DrawItem]:
    if len(stroke.P) < 3 or stroke.fill_alpha <= 0.004:
        return None
    pts_b = stroke.P
    # Remove trailing duplicate point if closed explicitly
    if len(pts_b) > 3 and float(np.linalg.norm(pts_b[0] - pts_b[-1])) < 1e-6:
        pts_b = pts_b[:-1]
    tris = _triangulate_polygon_3d(pts_b)
    if len(tris) == 0:
        return None
    V_ob = blender_to_ob_points(pts_b, scene_scale).astype(np.float32)
    nv = len(V_ob)
    color_srgb = linear_to_srgb_rgb(stroke.fill_color[:3])
    rgba = np.array(
        [
            int(round(max(0.0, min(1.0, color_srgb[0])) * 255.0)),
            int(round(max(0.0, min(1.0, color_srgb[1])) * 255.0)),
            int(round(max(0.0, min(1.0, color_srgb[2])) * 255.0)),
            int(round(max(0.0, min(1.0, stroke.fill_alpha)) * 255.0)),
        ],
        dtype=np.uint8,
    )
    colors = np.broadcast_to(rgba, (nv, 4)).copy()
    layout = VertexLayout(
        texcoord0=TexcoordInfo(2, Semantic.XyIsUv),
        bUseNormals=False,
        bUseColors=True,
    )
    mesh = MeshData(
        vertices=V_ob,
        triangles=tris,
        layout=layout,
        colors=colors,
        uv0=np.zeros((nv, 2), dtype=np.float32),
    )
    blend = "alpha" if stroke.fill_alpha < 0.999 else "opaque"
    return DrawItem(mesh=mesh, shader="Unlit", blend_mode=blend)


# ======================================================================================
# Public Scene Builder & Bake Helper
# ======================================================================================

def _curve_items(curve, cam, st, idx: int) -> List[DrawItem]:
    mat = curve.material
    brush_name = st.curve_brush if mat.brush == 'SCENE' else mat.brush
    size_scale = float(st.curve_size_scale) * float(mat.size_scale)
    base_rad = max(1e-4, float(st.curve_default_radius))
    radii_b = np.maximum(curve.radius * base_rad, 0.0)
    color_srgb = linear_to_srgb_rgb(mat.color[:3])
    seed = _stable_seed(st.seed, st.boil_frame, "curve", curve.name, idx)
    return polyline_to_draw_items(
        curve.P,
        radii_b,
        color_srgb,
        1.0,
        brush_name,
        size_scale,
        st.scene_scale,
        seed,
        cam,
        tilts=curve.tilt,
        orient=getattr(curve, "orient", None),
        cyclic=curve.cyclic,
    )


def _split_stroke_by_brush(
    pts: np.ndarray,
    radii: np.ndarray,
    alphas: np.ndarray,
    point_brushes: Sequence[Optional[str]],
    default_brush: str,
    cyclic: bool,
):
    """Split a polyline into contiguous runs per effective brush with midpoint continuity."""
    eff = [b if b is not None else default_brush for b in point_brushes]
    n = len(eff)
    if n == 0:
        return []
    first = eff[0]
    if all(b == first for b in eff):
        return [(pts, radii, alphas, first, cyclic)]

    if cyclic and eff[0] == eff[-1]:
        rot = next(i for i in range(1, n) if eff[i] != eff[0])
        pts = np.roll(pts, -rot, axis=0)
        radii = np.roll(radii, -rot, axis=0)
        alphas = np.roll(alphas, -rot, axis=0)
        eff = eff[rot:] + eff[:rot]

    runs = []
    start = 0
    for i in range(1, n):
        if eff[i] != eff[start]:
            runs.append((start, i, eff[start]))
            start = i
    runs.append((start, n, eff[start]))

    out = []
    for start, end, brush_name in runs:
        p = pts[start:end]
        r = radii[start:end]
        a = alphas[start:end]
        p_parts = []
        r_parts = []
        a_parts = []
        if start > 0:
            p_parts.append((0.5 * (pts[start - 1] + pts[start]))[None, :])
            r_parts.append(np.array([0.5 * (radii[start - 1] + radii[start])], dtype=radii.dtype))
            a_parts.append(np.array([0.5 * (alphas[start - 1] + alphas[start])], dtype=alphas.dtype))
        elif cyclic:
            p_parts.append((0.5 * (pts[n - 1] + pts[0]))[None, :])
            r_parts.append(np.array([0.5 * (radii[n - 1] + radii[0])], dtype=radii.dtype))
            a_parts.append(np.array([0.5 * (alphas[n - 1] + alphas[0])], dtype=alphas.dtype))
        p_parts.append(p)
        r_parts.append(r)
        a_parts.append(a)
        if end < n:
            p_parts.append((0.5 * (pts[end - 1] + pts[end]))[None, :])
            r_parts.append(np.array([0.5 * (radii[end - 1] + radii[end])], dtype=radii.dtype))
            a_parts.append(np.array([0.5 * (alphas[end - 1] + alphas[end])], dtype=alphas.dtype))
        elif cyclic:
            p_parts.append((0.5 * (pts[n - 1] + pts[0]))[None, :])
            r_parts.append(np.array([0.5 * (radii[n - 1] + radii[0])], dtype=radii.dtype))
            a_parts.append(np.array([0.5 * (alphas[n - 1] + alphas[0])], dtype=alphas.dtype))
        out.append((
            np.concatenate(p_parts, axis=0),
            np.concatenate(r_parts, axis=0),
            np.concatenate(a_parts, axis=0),
            brush_name,
            False,
        ))
    return out


def _recorded_items(stroke, desc, st, size_scale, color_srgb):
    rec = stroke.recorded
    pts = rec.positions[:, [0, 2, 1]] * (st.scene_scale / 10.0)
    axes = stroke.orient[:, [0, 2, 1, 3, 5, 4]]
    rotations = [Quat.look_rotation(Vec3(*row[:3]), Vec3(*row[3:])) for row in axes.tolist()]
    scale = stroke.brush_scale * st.scene_scale / 10.0
    seed = rec.seed if not (st.seed or st.boil_frame) else _stable_seed(rec.seed, st.seed, st.boil_frame)
    override = stroke.mat.use_color and stroke.mat.color_override is not None
    point_colors = None
    if not override:
        color_srgb = linear_to_srgb_rgb(rec.colors[0])
        if np.any(rec.colors != rec.colors[0]):
            point_colors = np.array([linear_to_srgb_rgb(c) for c in rec.colors])
    try:
        mesh = replay_stroke(
            desc, pts.tolist(), rotations, rec.pressures, rec.timestamps,
            size=rec.size * size_scale, scale=scale, color=(*color_srgb, rec.alpha), seed=seed,
            point_colors=point_colors,
        )
    except (ArithmeticError, AssertionError, LookupError, ValueError):
        return []
    if mesh is None:
        return []
    # Compensate for the reflection, just as the Blender mesh importer does.
    mesh.triangles = mesh.triangles[:, [0, 2, 1]].copy()
    return [DrawItem(mesh=mesh, descriptor=desc, transform=_TILT_MODEL)]


def _gp_stroke_items(stroke, obj_name: str, cam, st, idx: int) -> List[DrawItem]:
    # Screen widths and missing orientations depend on the current view.
    # Particle billboards with stored orientation face the camera in WGSL.
    if stroke.screen or getattr(stroke, "orient", None) is None:
        return _build_gp_stroke_items(stroke, obj_name, cam, st, idx)

    # Geometry and material edits replace the captured record. Keep only the
    # latest settings variant so changing the seed or scale can't grow the cache.
    key = (obj_name, idx, st.seed, st.boil_frame, st.gp_brush, st.gp_size_scale, st.scene_scale)
    cache = _record_cache(stroke)
    entry = cache.get("gp_stroke")
    if entry is not None and entry[0] == key:
        return entry[1]
    items = _build_gp_stroke_items(stroke, obj_name, cam, st, idx)
    cache["gp_stroke"] = (key, items)
    return items


def _build_gp_stroke_items(stroke, obj_name: str, cam, st, idx: int) -> List[DrawItem]:
    mat = stroke.mat
    if mat.stroke_holdout:
        return []
    if len(stroke.P) < 2:
        return []

    if stroke.screen:
        # Approximate screen-space pixel radius to world meters at each point's depth
        z = np.maximum(-(stroke.P @ cam.view_b[2, :3] + cam.view_b[2, 3]), 1e-3)
        radii_b = stroke.radius * cam.world_per_px * (1.0 if cam.is_ortho else z)
    else:
        radii_b = stroke.radius

    default_brush = st.gp_brush if mat.brush == 'SCENE' else mat.brush
    size_scale = float(st.gp_size_scale) * float(mat.size_scale)
    if mat.use_color and mat.color_override is not None:
        color_srgb = linear_to_srgb_rgb(mat.color_override[:3])
    else:
        color_srgb = linear_to_srgb_rgb(stroke.color[:3])

    point_brushes = getattr(stroke, "point_brushes", None)
    stroke_brush = getattr(stroke, "brush", None)
    orient = getattr(stroke, "orient", None)
    brush_scale = getattr(stroke, "brush_scale", 1.0)
    if (getattr(stroke, "recorded", None) is not None and not stroke.screen
            and point_brushes is None and orient is not None):
        if stroke.alpha.mean() <= 0.004:
            return []
        return _recorded_items(stroke, resolve_descriptor(stroke_brush or default_brush), st, size_scale, color_srgb)
    if point_brushes is not None and len(point_brushes) == len(stroke.P):
        # Orientation columns ride along with the positions so splits interpolate both.
        rows = stroke.P if orient is None else np.concatenate((stroke.P, orient), axis=1)
        runs = _split_stroke_by_brush(
            rows, radii_b, stroke.alpha, point_brushes, default_brush, stroke.cyclic
        )
        if len(runs) == 1:
            r_pts, r_rad, r_alpha, r_brush, r_cyc = runs[0]
            alpha = float(np.clip(r_alpha.mean(), 0.0, 1.0)) if len(r_alpha) else 0.0
            if alpha <= 0.004:
                return []
            seed = _stable_seed(st.seed, st.boil_frame, "gp", obj_name, idx)
            return polyline_to_draw_items(
                r_pts[:, :3],
                r_rad,
                color_srgb,
                alpha,
                r_brush,
                size_scale,
                st.scene_scale,
                seed,
                cam,
                brush_scale=brush_scale,
                orient=r_pts[:, 3:] if orient is not None else None,
                cyclic=r_cyc,
            )
        items: List[DrawItem] = []
        for ri, (r_pts, r_rad, r_alpha, r_brush, r_cyc) in enumerate(runs):
            a_mean = float(np.clip(r_alpha.mean(), 0.0, 1.0)) if len(r_alpha) else 0.0
            if a_mean <= 0.004 or len(r_pts) < 2:
                continue
            seed = _stable_seed(st.seed, st.boil_frame, "gp", obj_name, idx, ri, r_brush)
            items.extend(
                polyline_to_draw_items(
                    r_pts[:, :3],
                    r_rad,
                    color_srgb,
                    a_mean,
                    r_brush,
                    size_scale,
                    st.scene_scale,
                    seed,
                    cam,
                    brush_scale=brush_scale,
                    orient=r_pts[:, 3:] if orient is not None else None,
                    cyclic=r_cyc,
                )
            )
        return items

    alpha = float(np.clip(stroke.alpha.mean(), 0.0, 1.0)) if len(stroke.alpha) else 0.0
    if alpha <= 0.004:
        return []
    brush_name = stroke_brush if stroke_brush else default_brush
    seed = _stable_seed(st.seed, st.boil_frame, "gp", obj_name, idx)
    return polyline_to_draw_items(
        stroke.P,
        radii_b,
        color_srgb,
        alpha,
        brush_name,
        size_scale,
        st.scene_scale,
        seed,
        cam,
        brush_scale=brush_scale,
        orient=orient,
        cyclic=stroke.cyclic,
    )


def build_draw_items(capture, cam, st, check=None, progress=None) -> Tuple[List[DrawItem], List[DrawItem]]:
    """Return ``(depth_only_items, draw_items)`` for the captured scene."""
    depth_only_items: List[DrawItem] = []
    draw_items: List[DrawItem] = []
    progress = progress or (lambda f, label: None)

    n_total = max(1, len(capture.meshes) + len(capture.curves) + len(capture.gpencil))
    done = 0

    for mrec in capture.meshes:
        if check is not None:
            check()
        progress(0.05 + 0.4 * done / n_total, f"Building {mrec.name}")
        for item in _mesh_surface_items(mrec, st):
            if getattr(item, "depth_only", False):
                depth_only_items.append(item)
            else:
                draw_items.append(item)
        if getattr(mrec, "brush_data", None) is None:
            draw_items.extend(_mesh_stroke_items(mrec, cam, st, check))
        done += 1

    for ci, curve in enumerate(capture.curves):
        if check is not None:
            check()
        progress(0.05 + 0.4 * done / n_total, f"Building curve {curve.name}")
        draw_items.extend(_curve_items(curve, cam, st, ci))
        done += 1

    for gp in sorted(capture.gpencil, key=lambda o: bool(o.in_front)):
        if check is not None:
            check()
        progress(0.05 + 0.4 * done / n_total, f"Building {gp.name}")
        s_idx = 0
        for layer in gp.layers:
            for stroke in layer:
                if check is not None:
                    check()
                if st.gp_fills and stroke.show_fill and not stroke.mat.fill_holdout:
                    fill_item = _gp_fill_item(stroke, st.scene_scale)
                    if fill_item is not None:
                        draw_items.append(fill_item)
                if stroke.show_stroke:
                    draw_items.extend(_gp_stroke_items(stroke, gp.name, cam, st, s_idx))
                s_idx += 1
        done += 1

    return depth_only_items, draw_items


@dataclass
class BakedMesh:
    name: str
    vertices: np.ndarray  # (N, 3) float32 in Blender world space
    triangles: np.ndarray  # (M, 3) int32
    colors: np.ndarray  # (N, 4) float32 RGBA in scene-linear
    uv0: np.ndarray  # (N, 2) float32
    material_name: str


def bake_stroke_meshes(capture, cam, st) -> List[BakedMesh]:
    """Generate Blender-space stroke meshes for Curves and Grease Pencil objects."""
    out: List[BakedMesh] = []
    for ci, curve in enumerate(capture.curves):
        items = _curve_items(curve, cam, st, ci)
        baked = _merge_items_to_baked(f"{curve.name}_strokes_{ci}", items, st.scene_scale, curve.material.name)
        if baked is not None:
            out.append(baked)

    for gp in capture.gpencil:
        gp_items: List[DrawItem] = []
        s_idx = 0
        for layer in gp.layers:
            for stroke in layer:
                if stroke.show_stroke:
                    gp_items.extend(_gp_stroke_items(stroke, gp.name, cam, st, s_idx))
                s_idx += 1
        baked = _merge_items_to_baked(f"{gp.name}_strokes", gp_items, st.scene_scale, "")
        if baked is not None:
            out.append(baked)
    return out


def _merge_items_to_baked(
    name: str,
    items: Sequence[DrawItem],
    scene_scale: float,
    material_name: str,
) -> Optional[BakedMesh]:
    verts_list, tris_list, cols_list, uvs_list = [], [], [], []
    offset = 0
    for item in items:
        mesh = item.mesh
        if mesh is None or mesh.num_verts == 0 or mesh.num_tris == 0:
            continue
        v_b = ob_to_blender_points(mesh.vertices, scene_scale).astype(np.float32)
        if item.transform is _TILT_MODEL:
            v_b[:, 0] *= -1
        t = np.asarray(mesh.triangles, dtype=np.int32) + offset
        nv = len(v_b)
        if mesh.colors is not None:
            c_u8 = np.asarray(mesh.colors)
            cf = c_u8.astype(np.float32) / 255.0 if c_u8.dtype == np.uint8 else c_u8.astype(np.float32)
            col = np.empty((nv, 4), dtype=np.float32)
            col[:, :3] = srgb_to_linear_array(cf[:, :3])
            col[:, 3] = cf[:, 3]
        else:
            col = np.ones((nv, 4), dtype=np.float32)
        if mesh.uv0 is not None:
            uv = np.asarray(mesh.uv0, dtype=np.float32)[:, :2]
        else:
            uv = np.zeros((nv, 2), dtype=np.float32)
        verts_list.append(v_b)
        tris_list.append(t)
        cols_list.append(col)
        uvs_list.append(uv)
        offset += nv

    if not verts_list:
        return None
    return BakedMesh(
        name=name,
        vertices=np.concatenate(verts_list, axis=0),
        triangles=np.concatenate(tris_list, axis=0),
        colors=np.concatenate(cols_list, axis=0),
        uv0=np.concatenate(uvs_list, axis=0),
        material_name=material_name,
    )
