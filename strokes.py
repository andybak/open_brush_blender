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
from .openbrush.brushes.master_brush import MasterBrush
from .openbrush.canvas import Canvas, Pointer
from .openbrush.catalog import BrushCatalog, BrushDescriptor
from .openbrush.geometry_pool import MeshData, Semantic, TexcoordInfo, VertexLayout
from .openbrush.math3d import (
    Color,
    Quat,
    TrTransform,
    Vec3,
)
from .openbrush.render import DrawItem
from .openbrush.stroke import ControlPoint, Stroke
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


# ======================================================================================
# MasterBrush scratch-buffer template
# ======================================================================================

def _install_master_brush_template() -> None:
    """Build MasterBrush's 6000-vertex scratch lists once and copy them per stroke.

    The vendored ``MasterBrush.__init__`` allocates ~42k Python objects for every
    stroke chunk (~4 ms). Brushes only ever replace list elements, never mutate
    the vectors in place, so a shallow copy of a prebuilt instance is equivalent
    and ~30x faster. Done here rather than in ``openbrush/`` because
    ``tools/sync_upstream.py`` overwrites the vendored package.
    """
    if getattr(MasterBrush, "_openbrush_blender_template", False):
        return
    original_init = MasterBrush.__init__
    template = {}

    def __init__(self):
        if not template:
            proto = MasterBrush.__new__(MasterBrush)
            original_init(proto)
            template.update(proto.__dict__)
        for key, value in template.items():
            if isinstance(value, (list, dict, set)):
                value = value.copy()
            setattr(self, key, value)

    MasterBrush.__init__ = __init__
    MasterBrush._openbrush_blender_template = True


_install_master_brush_template()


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


def _orient_polyline(pts_ob: np.ndarray, tilts: Optional[np.ndarray], cam) -> List[Quat]:
    """Compute per-point orientations matching Open Brush's brush convention.

    QuadStrip*, FlatGeometryBrush, and ThickGeometryBrush take
    ``m_Orient * Vec3.forward`` as the ribbon surface normal and cross it with
    the movement tangent to compute the ribbon's right/width vector.
    TubeBrush computes its own minimal-rotation frame from the movement tangent.
    """
    n = len(pts_ob)
    quats: List[Quat] = []
    cam_pos = Vec3(float(cam.cam_pos_ob[0]), float(cam.cam_pos_ob[1]), float(cam.cam_pos_ob[2]))
    cam_back = Vec3(float(cam.cam_back_ob[0]), float(cam.cam_back_ob[1]), float(cam.cam_back_ob[2]))
    if cam_back.sqr_magnitude < 1e-10:
        cam_back = Vec3.forward
    else:
        cam_back = cam_back.normalized

    prev_up: Optional[Vec3] = None
    for i in range(n):
        if i == 0:
            t_arr = pts_ob[1] - pts_ob[0]
        elif i == n - 1:
            t_arr = pts_ob[n - 1] - pts_ob[n - 2]
        else:
            t_arr = pts_ob[i + 1] - pts_ob[i - 1]
        tangent = Vec3(float(t_arr[0]), float(t_arr[1]), float(t_arr[2]))
        if tangent.sqr_magnitude < 1e-12:
            tangent = Vec3.right
        else:
            tangent = tangent.normalized

        p_vec = Vec3(float(pts_ob[i, 0]), float(pts_ob[i, 1]), float(pts_ob[i, 2]))
        if cam.is_ortho:
            to_cam = cam_back
        else:
            diff = cam_pos - p_vec
            to_cam = diff.normalized if diff.sqr_magnitude > 1e-10 else cam_back

        # Ribbon width vector = cross(to_cam, tangent) (lies in view plane,
        # perpendicular to stroke tangent).
        up = Vec3.cross(to_cam, tangent)
        if up.sqr_magnitude < 1e-8:
            # Stroke is nearly parallel to the view ray: pick a stable fallback.
            fallback = prev_up if prev_up is not None else Vec3.up
            up = Vec3.cross(fallback, tangent)
            if up.sqr_magnitude < 1e-8:
                up = Vec3.cross(Vec3.right, tangent)
        up = up.normalized
        # Keep facing sign consistent along the stroke.
        if prev_up is not None and Vec3.dot(up, prev_up) < -0.5:
            up = -up
        prev_up = up

        # Ribbon surface normal orthogonal to tangent and width vector.
        normal = Vec3.cross(tangent, up)
        normal = normal.normalized if normal.sqr_magnitude > 1e-8 else to_cam
        frame = Quat.look_rotation(normal, up)

        if tilts is not None and abs(float(tilts[i])) > 1e-6:
            tilt_deg = math.degrees(float(tilts[i]))
            frame = Quat.angle_axis(tilt_deg, tangent) * frame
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
) -> Optional[MeshData]:
    if len(pts_ob) < 2:
        return None
    cps: List[ControlPoint] = []
    inv_max_r = 1.0 / max(max_radius_ob, 1e-6)
    for i in range(len(pts_ob)):
        p = pts_ob[i]
        pressure = max(0.05, min(1.0, float(radii_ob[i]) * inv_max_r))
        cps.append(ControlPoint(
            m_Pos=Vec3(float(p[0]), float(p[1]), float(p[2])),
            m_Orient=quats[i],
            m_Pressure=pressure,
            m_TimestampMs=time_offset_ms + i * 16,
        ))
    canvas = Canvas()
    pointer = Pointer(canvas)
    stroke = Stroke()
    stroke.m_Type = Stroke.Type.NotCreated
    stroke.m_IntendedCanvas = canvas
    stroke.m_BrushGuid = desc.brush_guid
    stroke.m_BrushScale = 1.0
    stroke.m_BrushSize = float(max(1e-3, brush_size_ob))
    stroke.m_Color = Color(
        float(max(0.0, min(1.0, color_srgb[0]))),
        float(max(0.0, min(1.0, color_srgb[1]))),
        float(max(0.0, min(1.0, color_srgb[2]))),
        float(max(0.0, min(1.0, alpha))),
    )
    stroke.m_Seed = int(seed)
    stroke.m_ControlPoints = cps
    stroke.m_ControlPointsToDrop = [False] * len(cps)
    try:
        mesh = stroke.Recreate(pointer, TrTransform.identity, canvas)
    except Exception:
        return None
    if mesh is None or mesh.num_verts == 0 or mesh.num_tris == 0:
        return None
    return mesh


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
    cyclic: bool = False,
    max_chunk_pts: int = MAX_CHUNK_PTS,
) -> List[DrawItem]:
    """Convert a 3D Blender-space polyline into one or more Open Brush DrawItems."""
    pts = np.asarray(pts_b, dtype=np.float64)
    rad = np.asarray(radii_b, dtype=np.float64)
    tlt = np.asarray(tilts, dtype=np.float64) if tilts is not None else None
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
                new_tlt.append(tlt[i] + (tlt[i + 1] - tlt[i]) * ts)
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


def _mesh_surface_items(mesh_rec, st) -> List[DrawItem]:
    key = ("surface", float(st.scene_scale), st.mesh_surface, st.surface_shader)
    cache = _record_cache(mesh_rec)
    items = cache.get(key)
    if items is None:
        items = cache[key] = _build_mesh_surface_items(mesh_rec, st)
    return items


def _build_mesh_surface_items(mesh_rec, st) -> List[DrawItem]:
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


def _contour_topology(mesh_rec, allowed_mat_mask: np.ndarray):
    """Camera-independent part of contour extraction: face normals and edge adjacency."""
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

    # Map undirected edge (min_v, max_v) -> list of adjacent triangle indices
    edge_tris = {}
    for ti in range(len(tris)):
        if not valid[ti] or not allowed_mat_mask[ti]:
            continue
        a, b, c = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            lst = edge_tris.get(key)
            if lst is None:
                edge_tris[key] = [ti]
            else:
                lst.append(ti)

    sharp_set = set()
    if len(mesh_rec.edges):
        for i in np.flatnonzero(mesh_rec.sharp_edges):
            u, v = int(mesh_rec.edges[i, 0]), int(mesh_rec.edges[i, 1])
            sharp_set.add((u, v) if u < v else (v, u))
    return fn, centers, edge_tris, sharp_set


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
    fn, centers, edge_tris, sharp_set = topo

    if cam.is_ortho:
        front = (fn @ cam.cam_back_b) > 0.0
    else:
        to_cam = cam.cam_pos_b[None, :] - centers
        front = (fn * to_cam).sum(axis=1) > 0.0

    crease_cos = math.cos(math.radians(float(crease_angle_deg)))
    selected = []
    for key, adj in edge_tris.items():
        if len(adj) == 1:
            selected.append(key)
        elif len(adj) == 2:
            t0, t1 = adj[0], adj[1]
            f0, f1 = bool(front[t0]), bool(front[t1])
            if f0 != f1:
                selected.append(key)  # silhouette
            elif f0 or f1:
                if key in sharp_set:
                    selected.append(key)
                elif float(np.dot(fn[t0], fn[t1])) < crease_cos:
                    selected.append(key)  # crease
        else:
            # Non-manifold: keep if any adjacent face is front-facing
            if any(front[t] for t in adj):
                selected.append(key)
    return selected


def _chain_edges(edges: Sequence[Tuple[int, int]], V: np.ndarray, turn_cos: float = 0.5):
    """Chain undirected edges into smooth vertex-index polylines."""
    if not edges:
        return []
    adj = {}
    for idx, (u, v) in enumerate(edges):
        if u == v:
            continue
        adj.setdefault(u, []).append((v, idx))
        adj.setdefault(v, []).append((u, idx))

    used = [False] * len(edges)
    chains: List[List[int]] = []

    def _extend(chain: List[int], forward: bool):
        while True:
            cur = chain[-1] if forward else chain[0]
            prev = chain[-2] if forward else chain[1]
            d_prev = V[cur] - V[prev]
            lp = float(np.linalg.norm(d_prev))
            if lp > 1e-12:
                d_prev = d_prev / lp
            best = None
            best_dot = turn_cos
            for nxt, eidx in adj.get(cur, ()):
                if used[eidx]:
                    continue
                d_nxt = V[nxt] - V[cur]
                ln = float(np.linalg.norm(d_nxt))
                if ln <= 1e-12:
                    continue
                d_nxt = d_nxt / ln
                dot = float(np.dot(d_prev, d_nxt))
                if dot > best_dot:
                    best_dot = dot
                    best = (nxt, eidx)
            if best is None:
                break
            nxt, eidx = best
            used[eidx] = True
            if forward:
                chain.append(nxt)
            else:
                chain.insert(0, nxt)

    for idx, (u, v) in enumerate(edges):
        if used[idx] or u == v:
            continue
        used[idx] = True
        chain = [u, v]
        _extend(chain, True)
        _extend(chain, False)
        chains.append(chain)
    return chains


def _edges_mode_chains(mesh_rec, mat_set) -> List[List[int]]:
    """Chain polygon edges touching the requested material(s); camera-independent."""
    if len(mat_set) == len(mesh_rec.materials):
        edges = [(int(u), int(v)) for u, v in mesh_rec.edges]
    else:
        tri_mask = np.isin(mesh_rec.tri_mat, list(mat_set))
        allowed_verts = set(int(v) for v in mesh_rec.tris[tri_mask].reshape(-1))
        edges = [
            (int(u), int(v))
            for u, v in mesh_rec.edges
            if int(u) in allowed_verts and int(v) in allowed_verts
        ]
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


def _point_in_tri_2d(pt, a, b, c) -> bool:
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1 = sign(pt, a, b)
    d2 = sign(pt, b, c)
    d3 = sign(pt, c, a)
    has_neg = (d1 < -1e-10) or (d2 < -1e-10) or (d3 < -1e-10)
    has_pos = (d1 > 1e-10) or (d2 > 1e-10) or (d3 > 1e-10)
    return not (has_neg and has_pos)


def _triangulate_polygon_3d(pts: np.ndarray) -> np.ndarray:
    """Ear-clip a simple 3D polygon into (M, 3) triangle indices."""
    n = len(pts)
    if n < 3:
        return np.empty((0, 3), dtype=np.int32)
    if n == 3:
        return np.array([[0, 1, 2]], dtype=np.int32)
    p2 = _project_to_plane(pts)
    indices = list(range(n))
    if _signed_area_2d(p2) < 0.0:
        indices.reverse()
    tris = []
    guard = n * n + 10
    while len(indices) > 3 and guard > 0:
        guard -= 1
        m = len(indices)
        clipped = False
        for i in range(m):
            ia = indices[(i - 1) % m]
            ib = indices[i]
            ic = indices[(i + 1) % m]
            a, b, c = p2[ia], p2[ib], p2[ic]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue
            if any(
                _point_in_tri_2d(p2[k], a, b, c)
                for k in indices
                if k not in (ia, ib, ic)
            ):
                continue
            tris.append((ia, ib, ic))
            indices.pop(i)
            clipped = True
            break
        if not clipped:
            # Fallback fan for self-intersecting / nearly degenerate loops
            for i in range(1, len(indices) - 1):
                tris.append((indices[0], indices[i], indices[i + 1]))
            return np.asarray(tris, dtype=np.int32)
    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    return np.asarray(tris, dtype=np.int32) if tris else np.empty((0, 3), dtype=np.int32)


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
        cyclic=curve.cyclic,
    )


def _gp_stroke_items(stroke, obj_name: str, cam, st, idx: int) -> List[DrawItem]:
    mat = stroke.mat
    if mat.stroke_holdout:
        return []
    alpha = float(np.clip(stroke.alpha.mean(), 0.0, 1.0)) if len(stroke.alpha) else 0.0
    if alpha <= 0.004:
        return []
    if len(stroke.P) < 2:
        return []

    if stroke.screen:
        # Approximate screen-space pixel radius to world meters at each point's depth
        z = np.maximum(-(stroke.P @ cam.view_b[2, :3] + cam.view_b[2, 3]), 1e-3)
        radii_b = stroke.radius * cam.world_per_px * (1.0 if cam.is_ortho else z)
    else:
        radii_b = stroke.radius

    brush_name = st.gp_brush if mat.brush == 'SCENE' else mat.brush
    size_scale = float(st.gp_size_scale) * float(mat.size_scale)
    if mat.use_color and mat.color_override is not None:
        color_srgb = linear_to_srgb_rgb(mat.color_override[:3])
    else:
        color_srgb = linear_to_srgb_rgb(stroke.color[:3])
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
