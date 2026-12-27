"""Scene graph -> plain Python/NumPy snapshots.

Everything the render needs is copied out of the depsgraph here, on the main
thread that owns it. Downstream modules (``strokes.py``, ``renderer.py``) never
touch ``bpy``, so viewport rendering can safely run on a background thread.
"""

from __future__ import annotations

from types import SimpleNamespace

import bpy
import numpy as np

GEOM_TYPES = {'MESH', 'SURFACE', 'FONT', 'META'}
GP_TYPES = {'GPENCIL', 'GREASEPENCIL'}
VG_BRIDGE_ATTR = "__openbrush_vg_brush"
CATMULL_ROM, POLY, BEZIER, NURBS = 0, 1, 2, 3
TINY = 1e-6  # see gpencil_suppress()
DEFAULT_COLOR = (0.8, 0.8, 0.8)

# Right-handed rotation from Blender Z-up to Open Brush Y-up (det = +1):
# (x, y, z)_blender -> (-x, z, y)_openbrush
# Maps Blender's front camera (-Y looking toward +Y) to Open Brush (-Z looking
# toward +Z), matching _common.wgsl's LIGHT_DIR_WS = normalize(0.4, 0.6, -0.7).
R_B2OB = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# OpenGL clip z in [-1, 1] -> WebGPU clip z in [0, 1]
D_GL2WGPU = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


# ======================================================================================
# Settings
# ======================================================================================

def snapshot(group):
    """Copy a PropertyGroup's scalar/array values into a plain SimpleNamespace."""
    out = SimpleNamespace()
    for prop in group.bl_rna.properties:
        key = prop.identifier
        if key in ("rna_type", "name") or prop.type in {'POINTER', 'COLLECTION'}:
            continue
        value = getattr(group, key)
        if getattr(prop, "is_array", False):
            value = tuple(value)
        setattr(out, key, value)
    return out


# ======================================================================================
# Materials
# ======================================================================================

_COLOR_INPUTS = {
    'BSDF_PRINCIPLED': "Base Color",
    'BSDF_DIFFUSE': "Color",
    'EMISSION': "Color",
    'BSDF_GLASS': "Color",
    'BSDF_GLOSSY': "Color",
    'BSDF_TOON': "Color",
    'BSDF_TRANSLUCENT': "Color",
    'SUBSURFACE_SCATTERING': "Color",
}


def _socket_color(sock, depth: int = 0):
    if sock is None:
        return None
    if not sock.is_linked:
        return tuple(sock.default_value)[:3]
    node = sock.links[0].from_node
    if depth < 8:
        if node.type == 'RGB':
            return tuple(node.outputs[0].default_value)[:3]
        if node.type == 'REROUTE':
            return _socket_color(node.inputs[0], depth + 1)
    return None


def _shader_color(node, depth: int = 0):
    name = _COLOR_INPUTS.get(node.type)
    if name:
        return _socket_color(node.inputs.get(name))
    if depth < 8:
        for sock in node.inputs:
            if (sock.type == 'SHADER' and sock.is_linked) or (
                node.type == 'REROUTE' and sock.is_linked
            ):
                color = _shader_color(sock.links[0].from_node, depth + 1)
                if color is not None:
                    return color
    return None


def material_color(mat):
    """Scene-linear RGB color of a material: surface shader constant color or viewport display."""
    if mat is None:
        return DEFAULT_COLOR
    nodes = bpy.app.version >= (5, 0, 0) or mat.use_nodes
    tree = mat.node_tree if nodes else None
    if tree is not None:
        out = next(
            (n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output),
            None,
        )
        surface = out.inputs.get("Surface") if out else None
        if surface is not None and surface.is_linked:
            color = _shader_color(surface.links[0].from_node)
            if color is not None:
                return color
    return tuple(mat.diffuse_color)[:3]


def _capture_material(mat, cache: dict):
    key = mat.original.name_full if mat is not None else None
    if key in cache:
        return cache[key]
    m = SimpleNamespace(
        name=mat.name if mat else "",
        color=material_color(mat),
        brush='SCENE',
        size_scale=1.0,
        use_color=False,
        color_override=None,
        mesh_surface='SCENE',
        surface_shader='SCENE',
        mesh_strokes='SCENE',
    )
    st = getattr(mat, "openbrush", None) if mat is not None else None
    if st is not None:
        m.brush = st.brush
        m.size_scale = float(st.size_scale)
        m.use_color = bool(st.use_color)
        if m.use_color:
            m.color_override = tuple(st.color)
            m.color = m.color_override[:3]
        m.mesh_surface = st.mesh_surface
        m.surface_shader = st.surface_shader
        m.mesh_strokes = st.mesh_strokes
    cache[key] = m
    return m


def _face_material(ob, mesh, index: int):
    slots = ob.material_slots
    if index < len(slots) and slots[index].link == 'OBJECT':
        return slots[index].material
    if index < len(mesh.materials):
        return mesh.materials[index]
    return slots[index].material if index < len(slots) else None


# ======================================================================================
# Meshes
# ======================================================================================

def _capture_brush_attributes(mesh, M):
    """Copy the importer's point-domain shader channels before releasing the mesh."""
    guid = mesh.get("open_brush_guid")
    if not guid or "Col" not in mesh.attributes:
        return None
    channels = {}
    for name in ("Col", "texcoord0", "texcoord1", "texcoord2", "normal_data", "tangent"):
        attr = mesh.attributes.get(name)
        if attr is None or attr.domain != 'POINT' or attr.data_type not in _GET:
            continue
        width = _GET[attr.data_type][1]
        if width >= 2:
            channels[name] = _attr(mesh.attributes, name, len(mesh.vertices), (0.,) * width)
    if "Col" not in channels or channels["Col"].shape[1] != 4:
        return None
    return SimpleNamespace(guid=guid, channels=channels, matrix=M.copy(),
                           semantics=dict(mesh.get("open_brush_semantics", {})))


def _capture_mesh(ob, M: np.ndarray, mat_cache: dict):
    try:
        mesh = ob.to_mesh()
    except RuntimeError:
        return None
    if mesh is None:
        return None
    try:
        mesh.calc_loop_triangles()
        nv = len(mesh.vertices)
        nt = len(mesh.loop_triangles)
        if nv == 0 or nt == 0:
            return None

        R = M[:3, :3]
        t = M[:3, 3]
        det = float(np.linalg.det(R))
        flip = det < 0.0

        co = np.empty(nv * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        V = co.reshape(nv, 3).astype(np.float64) @ R.T + t

        tris = np.empty(nt * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(nt, 3)

        loops = np.empty(nt * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", loops)
        loops = loops.reshape(nt, 3)

        tri_mat = np.empty(nt, dtype=np.int32)
        mesh.loop_triangles.foreach_get("material_index", tri_mat)

        # Corner/loop normals (Blender 4.1+ uses corner_normals)
        n_loops = len(mesh.loops)
        flat_normals = np.empty(n_loops * 3, dtype=np.float32)
        corner_normals = getattr(mesh, "corner_normals", None)
        if corner_normals is not None and len(corner_normals) == n_loops:
            corner_normals.foreach_get("vector", flat_normals)
        else:
            mesh.loops.foreach_get("normal", flat_normals)
        ln_all = flat_normals.reshape(n_loops, 3).astype(np.float64)
        try:
            nmat = np.linalg.inv(R).T
        except np.linalg.LinAlgError:
            nmat = np.eye(3, dtype=np.float64)
        ln_world = ln_all @ nmat.T
        if flip:
            ln_world = -ln_world
        norms = np.linalg.norm(ln_world, axis=1, keepdims=True)
        ln_world = np.where(norms > 1e-12, ln_world / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
        loop_normals = ln_world[loops].astype(np.float32)

        # Active UV layer
        loop_uvs = None
        uv_layer = mesh.uv_layers.active
        if uv_layer is not None and len(uv_layer.data) == n_loops:
            uv_flat = np.empty(n_loops * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", uv_flat)
            loop_uvs = uv_flat.reshape(n_loops, 2)[loops].astype(np.float32)

        if flip:
            tris = tris[:, (0, 2, 1)].copy()
            loop_normals = loop_normals[:, (0, 2, 1), :].copy()
            if loop_uvs is not None:
                loop_uvs = loop_uvs[:, (0, 2, 1), :].copy()

        # Polygon edges (avoids triangulation diagonals in EDGES mode)
        ne = len(mesh.edges)
        if ne > 0:
            edge_verts = np.empty(ne * 2, dtype=np.int32)
            mesh.edges.foreach_get("vertices", edge_verts)
            edges = edge_verts.reshape(ne, 2)
            sharp = np.zeros(ne, dtype=bool)
            sharp_attr = mesh.attributes.get("sharp_edge")
            if sharp_attr is not None and len(sharp_attr.data) == ne:
                sbuf = np.empty(ne, dtype=bool)
                sharp_attr.data.foreach_get("value", sbuf)
                sharp |= sbuf
            elif hasattr(mesh.edges[0], "use_edge_sharp"):
                sbuf = np.empty(ne, dtype=bool)
                mesh.edges.foreach_get("use_edge_sharp", sbuf)
                sharp |= sbuf
            fs_attr = mesh.attributes.get("freestyle_edge")
            if fs_attr is not None and len(fs_attr.data) == ne:
                fbuf = np.empty(ne, dtype=bool)
                fs_attr.data.foreach_get("value", fbuf)
                sharp |= fbuf
            elif hasattr(mesh.edges[0], "use_freestyle_mark"):
                fbuf = np.empty(ne, dtype=bool)
                mesh.edges.foreach_get("use_freestyle_mark", fbuf)
                sharp |= fbuf
        else:
            edges = np.empty((0, 2), dtype=np.int32)
            sharp = np.empty(0, dtype=bool)

        # Materials per unique index
        unique_mats = np.unique(tri_mat)
        materials = {}
        for idx in unique_mats:
            ii = int(idx)
            mat = _face_material(ob, mesh, ii)
            materials[ii] = _capture_material(mat, mat_cache)

        return SimpleNamespace(
            name=ob.original.name,
            V=V,
            brush_data=_capture_brush_attributes(mesh, M),
            tris=tris,
            tri_mat=tri_mat,
            loop_normals=loop_normals,
            loop_uvs=loop_uvs,
            edges=edges,
            sharp_edges=sharp,
            materials=materials,
            center=M[:3, 3].copy(),
        )
    finally:
        ob.to_mesh_clear()


# ======================================================================================
# Curve evaluation helpers (shared by CURVE and GREASEPENCIL)
# ======================================================================================

def _segments(rows: np.ndarray, cyclic: bool):
    nxt = np.roll(rows, -1, axis=0)
    return (rows, nxt) if cyclic else (rows[:-1], nxt[:-1])


def _finish(rows: np.ndarray, pieces: np.ndarray, cyclic: bool) -> np.ndarray:
    out = pieces.reshape(-1, rows.shape[1])
    return out if cyclic else np.concatenate((out, rows[-1:]), axis=0)


def _catmull_rom(rows: np.ndarray, cyclic: bool, res: int) -> np.ndarray:
    if len(rows) < 2:
        return rows
    p = (
        np.concatenate((rows[-1:], rows, rows[:2]), axis=0)
        if cyclic
        else np.concatenate((rows[:1], rows, rows[-1:]), axis=0)
    )
    n = len(rows) if cyclic else len(rows) - 1
    t = (np.arange(res, dtype=np.float64) / res)[None, :, None]
    p0, p1, p2, p3 = (p[k:k + n, None] for k in range(4))
    q = 0.5 * (
        2.0 * p1
        + (p2 - p0) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t ** 2
        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t ** 3
    )
    return _finish(rows, q, cyclic)


def _bezier(rows: np.ndarray, left: np.ndarray, right: np.ndarray, cyclic: bool, res: int) -> np.ndarray:
    if len(rows) < 2:
        return rows
    a, b = _segments(rows, cyclic)
    h1 = _segments(right, cyclic)[0]
    h2 = _segments(left, cyclic)[1]
    t = (np.arange(res, dtype=np.float64) / res)[None, :, None]
    omt = 1.0 - t
    q = a[:, None] * omt + b[:, None] * t
    q[..., :3] = (
        a[:, None, :3] * omt ** 3
        + 3.0 * h1[:, None] * t * omt ** 2
        + 3.0 * h2[:, None] * t ** 2 * omt
        + b[:, None, :3] * t ** 3
    )
    return _finish(rows, q, cyclic)


def _nurbs(
    rows: np.ndarray,
    weights: np.ndarray,
    order: int,
    knots_mode: int,
    cyclic: bool,
    res: int,
) -> np.ndarray:
    k = min(max(2, int(order)), len(rows))
    if len(rows) < 2:
        return rows
    if cyclic:
        rows = np.concatenate((rows, rows[:k - 1]), axis=0)
        weights = np.concatenate((weights, weights[:k - 1]), axis=0)
    n = len(rows)
    knots = np.arange(n + k, dtype=np.float64)
    if not cyclic and knots_mode in (1, 3):  # endpoint / endpoint bezier: clamped
        knots = np.clip(knots, k - 1, n)
    u = np.linspace(knots[k - 1], knots[n], max(2, int(res) * (n - k + 1) + 1))
    N = ((u[:, None] >= knots[None, :-1]) & (u[:, None] < knots[None, 1:])).astype(np.float64)
    last = np.flatnonzero(knots[:-1] < knots[1:])
    N[u >= knots[n], :] = 0.0
    if len(last):
        valid = last[last < n]
        if len(valid):
            N[u >= knots[n], valid.max()] = 1.0
    for d in range(1, k):
        m = N.shape[1] - 1
        with np.errstate(divide='ignore', invalid='ignore'):
            l = (u[:, None] - knots[:m]) / (knots[d:d + m] - knots[:m])
            r = (knots[d + 1:d + 1 + m] - u[:, None]) / (knots[d + 1:d + 1 + m] - knots[1:1 + m])
        N = (
            np.nan_to_num(l, posinf=0.0, neginf=0.0) * N[:, :m]
            + np.nan_to_num(r, posinf=0.0, neginf=0.0) * N[:, 1:]
        )
    w = N[:, :n] * weights[None, :]
    return (w @ rows) / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)


def _scale(M: np.ndarray) -> float:
    return float(np.linalg.norm(M[:3, :3], axis=0).mean())


# ======================================================================================
# Curves (CURVE and CURVES)
# ======================================================================================

def _capture_curve_object(ob, M: np.ndarray, mat_cache: dict):
    data = ob.data
    R, t = M[:3, :3], M[:3, 3]
    scale = _scale(M)
    slots = ob.material_slots
    out = []
    for spline in data.splines:
        mat_idx = spline.material_index
        mat = slots[mat_idx].material if mat_idx < len(slots) else None
        mat_rec = _capture_material(mat, mat_cache)
        cyclic = bool(spline.use_cyclic_u)
        res = max(1, int(spline.resolution_u))
        if spline.type == 'BEZIER':
            n = len(spline.bezier_points)
            if n < 2:
                continue
            pts = np.array([bp.co for bp in spline.bezier_points], dtype=np.float64)
            hl = np.array([bp.handle_left for bp in spline.bezier_points], dtype=np.float64)
            hr = np.array([bp.handle_right for bp in spline.bezier_points], dtype=np.float64)
            rad = np.array([bp.radius for bp in spline.bezier_points], dtype=np.float64)
            tilt = np.array([bp.tilt for bp in spline.bezier_points], dtype=np.float64)
            rows = np.concatenate((pts, rad[:, None], tilt[:, None]), axis=1)
            eval_rows = _bezier(rows, hl, hr, cyclic, res)
        elif spline.type == 'NURBS':
            n = len(spline.points)
            if n < 2:
                continue
            pts4 = np.array([p.co for p in spline.points], dtype=np.float64)
            pts = pts4[:, :3]
            w = np.maximum(pts4[:, 3], 1e-6)
            rad = np.array([p.radius for p in spline.points], dtype=np.float64)
            tilt = np.array([p.tilt for p in spline.points], dtype=np.float64)
            rows = np.concatenate((pts, rad[:, None], tilt[:, None]), axis=1)
            knots_mode = 1 if spline.use_endpoint_u else 0
            eval_rows = _nurbs(rows, w, spline.order_u, knots_mode, cyclic, res)
        else:  # POLY
            n = len(spline.points)
            if n < 2:
                continue
            pts = np.array([p.co[:3] for p in spline.points], dtype=np.float64)
            rad = np.array([p.radius for p in spline.points], dtype=np.float64)
            tilt = np.array([p.tilt for p in spline.points], dtype=np.float64)
            eval_rows = np.concatenate((pts, rad[:, None], tilt[:, None]), axis=1)

        P = eval_rows[:, :3] @ R.T + t
        radii = np.maximum(eval_rows[:, 3], 0.0) * scale
        tilts = eval_rows[:, 4]
        out.append(SimpleNamespace(
            name=ob.original.name,
            P=P,
            radius=radii,
            tilt=tilts,
            cyclic=cyclic,
            scale=scale,
            material=mat_rec,
        ))
    return out


_GET = {
    'FLOAT': ("value", 1, np.float32),
    'INT': ("value", 1, np.int32),
    'INT8': ("value", 1, np.int32),
    'BOOLEAN': ("value", 1, bool),
    'FLOAT2': ("vector", 2, np.float32),
    'FLOAT_VECTOR': ("vector", 3, np.float32),
    'FLOAT_COLOR': ("color", 4, np.float32),
    'BYTE_COLOR': ("color", 4, np.float32),
}


def _attr(attrs, name: str, n: int, default):
    a = attrs.get(name)
    width = np.size(default)
    if a is None or a.data_type not in _GET or len(a.data) != n or _GET[a.data_type][1] != width:
        return np.broadcast_to(np.asarray(default, np.float64), (n, width) if width > 1 else (n,))
    prop, width, dtype = _GET[a.data_type]
    buf = np.empty(n * width, dtype)
    a.data.foreach_get(prop, buf)
    return buf.reshape(n, width).astype(np.float64) if width > 1 else buf.astype(np.float64)


# Optional per-point FLOAT_VECTOR attributes, in object (or GP drawing) space:
# the direction the ribbon faces, and an up direction for brushes that also need roll.
NORMAL_ATTR = "stroke_normal"
UP_ATTR = "stroke_up"


def _point_orient(at, n: int):
    """Per-point ``(n, 6)`` normal/up vectors, or None without a usable normal attribute.

    Up vectors are zero where unset; ``strokes`` derives those from the stroke direction.
    """
    a = at.get(NORMAL_ATTR)
    if a is None or a.data_type != 'FLOAT_VECTOR' or len(a.data) != n:
        return None
    zero = (0.0, 0.0, 0.0)
    return np.concatenate((_attr(at, NORMAL_ATTR, n, zero), _attr(at, UP_ATTR, n, zero)), axis=1)


def _has_normals(orient) -> bool:
    """True if every point has a normal. New points default to zero, meaning "face the camera"."""
    return orient is not None and bool((np.abs(orient[:, :3]).max(axis=1) > 1e-6).all())


def _transform_orient(orient: np.ndarray, L3: np.ndarray) -> np.ndarray:
    """Transform normals by the inverse transpose and up vectors as directions."""
    try:
        normals = orient[:, :3] @ np.linalg.inv(L3)
    except np.linalg.LinAlgError:
        normals = orient[:, :3] @ L3.T
    return np.concatenate((normals, orient[:, 3:6] @ L3.T), axis=1)


def _capture_curves_v3(ob, M: np.ndarray, mat_cache: dict):
    data = ob.data
    if not hasattr(data, "curve_offset_data") and not hasattr(data, "curve_offsets"):
        return []
    offs_prop = getattr(data, "curve_offsets", None) or getattr(data, "curve_offset_data", None)
    if offs_prop is None or len(offs_prop) < 2:
        return []
    offs = np.empty(len(offs_prop), dtype=np.int32)
    offs_prop.foreach_get("value", offs)
    nc, n = len(offs) - 1, int(offs[-1])
    if n == 0:
        return []
    R, t = M[:3, :3], M[:3, 3]
    scale = _scale(M)
    at = data.attributes
    P_all = _attr(at, "position", n, (0.0, 0.0, 0.0))
    rad_all = _attr(at, "radius", n, 1.0)
    tilt_all = _attr(at, "tilt", n, 0.0)
    orient_all = _point_orient(at, n)
    cyclic_all = _attr(at, "cyclic", nc, 0).astype(bool)
    slots = ob.material_slots
    mat = slots[0].material if len(slots) else None
    mat_rec = _capture_material(mat, mat_cache)
    out = []
    for c in range(nc):
        a, b = int(offs[c]), int(offs[c + 1])
        if b - a < 2:
            continue
        orient = orient_all[a:b] if orient_all is not None else None
        out.append(SimpleNamespace(
            name=ob.original.name,
            P=P_all[a:b] @ R.T + t,
            radius=np.maximum(rad_all[a:b], 0.0) * scale,
            tilt=tilt_all[a:b],
            orient=_transform_orient(orient, R) if _has_normals(orient) else None,
            cyclic=bool(cyclic_all[c]),
            scale=scale,
            material=mat_rec,
        ))
    return out


# ======================================================================================
# Grease Pencil (legacy GPENCIL <=4.2 and GREASEPENCIL v3 4.3+)
# ======================================================================================

def gpencil_enabled(depsgraph, st) -> bool:
    return bool(st.use_gpencil and getattr(depsgraph.view_layer, "use_grease_pencil", True))


def gpencil_suppress(depsgraph) -> None:
    """Keep Blender from compositing Grease Pencil over the render result."""
    for inst in depsgraph.object_instances:
        if inst.object.type in GP_TYPES:
            for layer in inst.object.data.layers:
                if layer.opacity > 10 * TINY:
                    layer.opacity *= TINY


def _layer_opacity(layer) -> float:
    a = layer.opacity
    return a / TINY if 0 < a <= 10 * TINY else a


def _layer_visible(layer, view_layer: str) -> bool:
    if (
        layer.hide
        or getattr(layer, "annotation_hide", False)
        or layer.viewlayer_render not in ("", view_layer)
    ):
        return False
    group = getattr(layer, "parent_group", None)
    while group is not None:
        if group.hide:
            return False
        group = group.parent_group
    return True


def _per_curve_visibility() -> bool:
    """Blender 5.2+ keeps stroke and fill visibility per curve, not per material."""
    prop = bpy.types.MaterialGPencilStyle.bl_rna.properties.get("show_stroke")
    return prop is None or getattr(prop, "is_deprecated", False)


def _gp_material(ob, index: int, cache: dict):
    if index in cache:
        return cache[index]
    slots = ob.material_slots
    mat = slots[min(max(index, 0), len(slots) - 1)].material if len(slots) else None
    gp = mat.grease_pencil if mat is not None else None
    m = SimpleNamespace(
        name=mat.name if mat else "",
        hide=False,
        mode='LINE',
        color=(0.0, 0.0, 0.0, 1.0),
        fill_color=(0.5, 0.5, 0.5, 1.0),
        show_stroke=True,
        show_fill=False,
        stroke_holdout=False,
        fill_holdout=False,
        brush='SCENE',
        size_scale=1.0,
        use_color=False,
        color_override=None,
    )
    if gp is not None:
        m.hide = gp.hide
        m.mode = gp.mode
        m.color = tuple(gp.color)
        m.fill_color = tuple(gp.fill_color)
        if gp.fill_style == 'GRADIENT':
            m.fill_color = tuple(0.5 * (a + b) for a, b in zip(gp.fill_color, gp.mix_color))
        m.stroke_holdout = gp.use_stroke_holdout
        m.fill_holdout = gp.use_fill_holdout
        if not _per_curve_visibility():
            m.show_stroke = gp.show_stroke
            m.show_fill = gp.show_fill
    st = getattr(mat, "openbrush", None) if mat is not None else None
    if st is not None:
        m.brush = st.brush
        m.size_scale = float(st.size_scale)
        m.use_color = bool(st.use_color)
        if m.use_color:
            m.color_override = tuple(st.color)
    cache[index] = m
    return m


def gp_vg_brush_entries(ob) -> list[tuple[int, str, str]]:
    """Return ``(vg_index, vg_name, canonical_brush_name)`` for GP vertex groups matching a brush."""
    vgs = getattr(ob, "vertex_groups", None)
    if not vgs:
        return []
    from . import strokes

    out = []
    for vg in vgs:
        brush = strokes.match_brush_name(vg.name)
        if brush is not None:
            out.append((int(vg.index), str(vg.name), brush))
    return out


def _finalize_brush_indices(eval_idx: np.ndarray, vg_brushes: dict[int, str]):
    if len(eval_idx) == 0:
        return None, None
    first = int(eval_idx[0])
    if (eval_idx == first).all():
        return (vg_brushes.get(first) if first >= 0 else None), None
    return None, tuple(vg_brushes.get(int(v)) if v >= 0 else None for v in eval_idx.tolist())


def _resample_point_brushes(
    bidx: np.ndarray,
    kind: int,
    cyclic: bool,
    res: int,
    eval_len: int,
    vg_brushes: dict[int, str],
):
    m = len(bidx)
    if m == 0 or (bidx == bidx[0]).all():
        return _finalize_brush_indices(bidx[:1] if m else bidx, vg_brushes)
    if kind == POLY or eval_len == m:
        eval_idx = bidx
    elif kind in (CATMULL_ROM, BEZIER) and m >= 2:
        n_seg = m if cyclic else m - 1
        segs = np.arange(n_seg, dtype=np.int32)[:, None]
        k = np.arange(res, dtype=np.int32)[None, :]
        src = np.where(2 * k < res, segs, (segs + 1) % m).ravel()
        if not cyclic:
            src = np.concatenate((src, np.array([m - 1], dtype=np.int32)))
        if len(src) == eval_len:
            eval_idx = bidx[src]
        elif cyclic:
            src = np.rint(np.linspace(0.0, float(m), eval_len, endpoint=False)).astype(np.int32) % m
            eval_idx = bidx[src]
        else:
            src = np.clip(np.rint(np.linspace(0.0, float(m - 1), eval_len)).astype(np.int32), 0, m - 1)
            eval_idx = bidx[src]
    elif cyclic:
        src = np.rint(np.linspace(0.0, float(m), eval_len, endpoint=False)).astype(np.int32) % m
        eval_idx = bidx[src]
    else:
        src = np.clip(np.rint(np.linspace(0.0, float(m - 1), eval_len)).astype(np.int32), 0, m - 1)
        eval_idx = bidx[src]
    return _finalize_brush_indices(eval_idx, vg_brushes)


def _gp_stroke(mat, P, radius, alpha, vcolor, **kw):
    base = np.array(mat.color, dtype=np.float64)
    mix = vcolor[:, 3:4]
    rgb = base[:3] * (1.0 - mix) + vcolor[:, :3] * mix
    s = SimpleNamespace(
        mat=mat,
        P=P,
        radius=radius,
        alpha=np.clip(alpha * base[3], 0.0, 1.0),
        color=rgb.mean(axis=0),
        screen=False,
        cyclic=False,
        show_stroke=mat.show_stroke,
        show_fill=mat.show_fill,
        fill_group=0,
        fill_color=np.array(mat.fill_color[:3], dtype=np.float64),
        fill_alpha=float(mat.fill_color[3]),
        brush=None,
        point_brushes=None,
        orient=None,
    )
    s.__dict__.update(kw)
    return s


def _mix_fill(mat, color, alpha):
    k = color[3]
    return (
        np.array(mat.fill_color[:3], dtype=np.float64) * (1.0 - k)
        + np.asarray(color[:3], dtype=np.float64) * k,
        float(mat.fill_color[3]) * float(alpha),
    )


def _legacy_gp_strokes(ob, layer, M, opacity):
    frame = layer.active_frame
    if frame is None:
        return []
    data, cache, out = ob.data, {}, []
    entries = gp_vg_brush_entries(ob)
    vg_brushes = {idx: bname for idx, _name, bname in entries}
    tint, tk = np.array(layer.tint_color, dtype=np.float64), float(layer.tint_factor)
    screen = data.stroke_thickness_space == 'SCREENSPACE'
    scale = _scale(M)
    for s in frame.strokes:
        n = len(s.points)
        mat = _gp_material(ob, s.material_index, cache)
        if n == 0 or mat.hide:
            continue
        co = np.empty(n * 3, dtype=np.float32)
        vcol = np.empty(n * 4, dtype=np.float32)
        press = np.empty(n, dtype=np.float32)
        strength = np.empty(n, dtype=np.float32)
        s.points.foreach_get("co", co)
        s.points.foreach_get("vertex_color", vcol)
        s.points.foreach_get("pressure", press)
        s.points.foreach_get("strength", strength)
        diameter = np.maximum(s.line_width + layer.line_change, 0.0) * press.astype(np.float64)
        radius = (
            0.5 * diameter
            if screen
            else 0.5 * diameter * data.pixel_factor * scale / 1000.0
        )
        vcol = vcol.reshape(-1, 4).astype(np.float64)
        vcol[:, 3] *= layer.vertex_paint_opacity
        fc = np.array(s.vertex_color_fill, dtype=np.float64)
        fc[3] *= layer.vertex_paint_opacity
        fill_color, fill_alpha = _mix_fill(mat, fc, opacity)
        s_brush = None
        s_pbrushes = None
        if vg_brushes and hasattr(s.points, "weight_get"):
            bidx = np.full(n, -1, dtype=np.int32)
            for i in range(n):
                best_w = 0.0
                best_i = -1
                for vg_idx in vg_brushes:
                    try:
                        w = float(s.points.weight_get(vertex_group_index=vg_idx, point_index=i))
                    except RuntimeError:
                        continue
                    if w > best_w:
                        best_w = w
                        best_i = vg_idx
                bidx[i] = best_i
            s_brush, s_pbrushes = _finalize_brush_indices(bidx, vg_brushes)
        st = _gp_stroke(
            mat,
            co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3],
            radius,
            strength.astype(np.float64) * opacity,
            vcol,
            cyclic=bool(s.use_cyclic),
            screen=screen,
            show_fill=mat.show_fill and not s.is_nofill_stroke,
            fill_color=fill_color * (1.0 - tk) + tint * tk,
            fill_alpha=fill_alpha,
            brush=s_brush,
            point_brushes=s_pbrushes,
        )
        st.color = st.color * (1.0 - tk) + tint * tk
        out.append(st)
    return out


def _gp_layer_matrix(ob_matrix: np.ndarray, layer, depsgraph) -> np.ndarray:
    local = np.array(layer.matrix_local, dtype=np.float64)
    parent = layer.parent
    if parent is None:
        return ob_matrix @ local
    parent = parent.evaluated_get(depsgraph)
    world = np.array(parent.matrix_world, dtype=np.float64)
    if layer.parent_bone and parent.type == 'ARMATURE':
        bone = parent.pose.bones.get(layer.parent_bone)
        if bone is not None:
            world = world @ np.array(bone.matrix, dtype=np.float64)
    return world @ np.array(layer.matrix_parent_inverse, dtype=np.float64) @ local


def _v3_gp_strokes(ob, layer, M, opacity, depsgraph):
    frame = layer.current_frame()
    drawing = frame.drawing if frame is not None else None
    if drawing is None or len(getattr(drawing, "strokes", ())) == 0:
        return []
    offs = np.empty(len(drawing.curve_offsets), dtype=np.int32)
    drawing.curve_offsets.foreach_get("value", offs)
    nc, n = len(offs) - 1, int(offs[-1])
    if n == 0:
        return []
    at = drawing.attributes
    L = _gp_layer_matrix(M, layer, depsgraph)
    P = _attr(at, "position", n, (0.0, 0.0, 0.0))
    radius = _attr(at, "radius", n, 0.01)
    alpha = _attr(at, "opacity", n, 1.0) * opacity
    vcol = _attr(at, "vertex_color", n, (0.0, 0.0, 0.0, 0.0))
    orient = _point_orient(at, n)
    kinds = _attr(at, "curve_type", nc, CATMULL_ROM).astype(int)
    cyclic = _attr(at, "cyclic", nc, 0).astype(bool)
    mats = _attr(at, "material_index", nc, 0).astype(int)
    scales = _attr(at, "open_brush_scale", nc, 0.0)
    replay = None
    if all("open_brush_" + name in at for name in ("size", "seed", "pressure", "radius", "time_ms", "alpha")):
        replay = SimpleNamespace(
            positions=_attr(at, "open_brush_position", n, (np.nan,) * 3),
            sizes=_attr(at, "open_brush_size", nc, 0.0),
            seeds=_attr(at, "open_brush_seed", nc, 0),
            alphas=_attr(at, "open_brush_alpha", nc, 1.0),
            pressures=_attr(at, "open_brush_pressure", n, 1.0),
            radii=_attr(at, "open_brush_radius", n, 0.0),
            times=_attr(at, "open_brush_time_ms", n, 0).astype(np.int32).view(np.uint32),
        )
    fcol = _attr(at, "fill_color", nc, (0.0, 0.0, 0.0, 0.0))
    falpha = _attr(at, "fill_opacity", nc, 1.0)
    per_curve = _per_curve_visibility()
    hidden = _attr(at, "hide_stroke", nc, 0).astype(bool)
    fill_id = _attr(at, "fill_id", nc, 0).astype(int)
    entries = gp_vg_brush_entries(ob)
    vg_brushes = {idx: bname for idx, _name, bname in entries}
    brush_idx = None
    if vg_brushes:
        bridge_attr = at.get(VG_BRIDGE_ATTR)
        if bridge_attr is not None and bridge_attr.data_type == 'INT' and len(bridge_attr.data) == n:
            brush_idx = np.empty(n, dtype=np.int32)
            bridge_attr.data.foreach_get("value", brush_idx)
        else:
            best_w = np.zeros(n, dtype=np.float32)
            best_i = np.full(n, -1, dtype=np.int32)
            found = False
            for vg_idx, vg_name, _bname in entries:
                va = at.get(vg_name)
                if va is None or va.data_type != 'FLOAT' or len(va.data) != n:
                    continue
                found = True
                wbuf = np.empty(n, dtype=np.float32)
                va.data.foreach_get("value", wbuf)
                mask = wbuf > best_w
                if mask.any():
                    best_w[mask] = wbuf[mask]
                    best_i[mask] = vg_idx
            if found:
                brush_idx = best_i
    has_non_poly = bool((kinds != POLY).any())
    if has_non_poly:
        hl = _attr(at, "handle_left", n, (0.0, 0.0, 0.0))
        hr = _attr(at, "handle_right", n, (0.0, 0.0, 0.0))
        res = np.maximum(_attr(at, "resolution", nc, 12), 1).astype(int)
        order = _attr(at, "nurbs_order", nc, 4).astype(int)
        knots = _attr(at, "knots_mode", nc, 0).astype(int)
        weights = _attr(at, "nurbs_weight", n, 1.0)
    cache, out = {}, []
    size = _scale(L)
    for c in range(nc):
        a, b = int(offs[c]), int(offs[c + 1])
        mat = _gp_material(ob, int(mats[c]), cache)
        if b <= a or mat.hide:
            continue
        rows = np.concatenate((P[a:b], radius[a:b, None], alpha[a:b, None], vcol[a:b]), axis=1)
        has_orient = orient is not None and _has_normals(orient[a:b])
        if has_orient:
            rows = np.concatenate((rows, orient[a:b]), axis=1)
        used_kind = POLY
        c_res = int(res[c]) if has_non_poly else 1
        if kinds[c] == CATMULL_ROM:
            rows = _catmull_rom(rows, bool(cyclic[c]), c_res)
            used_kind = CATMULL_ROM
        elif kinds[c] == BEZIER and "handle_left" in at:
            rows = _bezier(rows, hl[a:b], hr[a:b], bool(cyclic[c]), c_res)
            used_kind = BEZIER
        elif kinds[c] == NURBS:
            rows = _nurbs(rows, weights[a:b], int(order[c]), int(knots[c]), bool(cyclic[c]), c_res)
            used_kind = NURBS
        fill_color, fill_alpha = _mix_fill(mat, fcol[c], opacity * falpha[c])
        kw = {}
        if per_curve:
            kw = {
                "show_stroke": not bool(hidden[c]),
                "show_fill": bool(fill_id[c] != 0),
                "fill_group": int(fill_id[c]),
            }
        if np.isfinite(scales[c]) and scales[c] > 0 and size > 0:
            kw["brush_scale"] = float(scales[c]) * size
        if has_orient:
            kw["orient"] = _transform_orient(rows[:, 9:15], L[:3, :3])
        # Radius edits, fitted curves and cyclic strokes need Blender's evaluated widths.
        if (replay is not None and has_orient and used_kind == POLY and not cyclic[c]
                and replay.sizes[c] > 0 and scales[c] > 0
                and np.array_equal(radius[a:b], replay.radii[a:b])):
            original = replay.positions[a:b][:, [0, 2, 1]]
            # Round-trip in float32 when comparing against Blender's stored meters.
            # Only reuse source coordinates where the user hasn't moved the point.
            local = P[a:b] * 10.0
            unchanged = np.all((original * 0.1).astype(np.float32) == P[a:b], axis=1)
            local[unchanged] = original[unchanged]
            kw["recorded"] = SimpleNamespace(
                positions=local @ L[:3, :3].T + L[:3, 3] * 10.0,
                size=float(replay.sizes[c]), seed=int(replay.seeds[c]),
                pressures=replay.pressures[a:b], timestamps=replay.times[a:b],
                colors=vcol[a:b, :3], alpha=float(replay.alphas[c]) * opacity,
            )
        if brush_idx is not None:
            s_brush, s_pbrushes = _resample_point_brushes(
                brush_idx[a:b], used_kind, bool(cyclic[c]), c_res, len(rows), vg_brushes
            )
            kw["brush"] = s_brush
            kw["point_brushes"] = s_pbrushes
        out.append(_gp_stroke(
            mat,
            rows[:, :3] @ L[:3, :3].T + L[:3, 3],
            np.maximum(rows[:, 3], 0.0) * size,
            rows[:, 4],
            rows[:, 5:9],
            cyclic=bool(cyclic[c]),
            fill_color=fill_color,
            fill_alpha=fill_alpha,
            **kw,
        ))
    return out


def _capture_gp_object(ob, M, depsgraph, view_layer: str):
    layers = []
    for layer in ob.data.layers:
        opacity = _layer_opacity(layer)
        if opacity <= 0.0 or not _layer_visible(layer, view_layer):
            continue
        if ob.type == 'GPENCIL':
            strokes = _legacy_gp_strokes(ob, layer, M, opacity)
        else:
            strokes = _v3_gp_strokes(ob, layer, M, opacity, depsgraph)
        if strokes:
            layers.append(strokes)
    if not layers:
        return None
    return SimpleNamespace(
        name=ob.original.name,
        in_front=bool(ob.show_in_front),
        center=M[:3, 3].copy(),
        layers=layers,
    )


# ======================================================================================
# Scene Capture
# ======================================================================================

# ID types whose edits can change captured records without tagging the objects
# that use them, so they force a full recapture of the viewport cache.
_FULL_RECAPTURE_TYPES = ('Material', 'NodeTree', 'Library')


def collect_updates(depsgraph, dirty):
    """Fold ``depsgraph.updates`` into a viewport dirty set.

    Returns the updated set of dirty ID names, or ``None`` when everything must
    be captured again. ``dirty=None`` stays ``None``.
    """
    if dirty is None:
        return None
    for update in depsgraph.updates:
        id_ = update.id
        if any(isinstance(id_, getattr(bpy.types, t)) for t in _FULL_RECAPTURE_TYPES):
            return None
        if isinstance(id_, bpy.types.Scene):
            continue  # selection, settings: handled by the cache key
        dirty.add(getattr(id_, "original", id_).name_full)
    return dirty


def _instance_key(inst, ob):
    name = ob.original.name_full
    if inst.is_instance and inst.parent is not None:
        return (name, inst.parent.original.name_full, tuple(inst.persistent_id))
    return name


def _instance_deps(inst, ob):
    deps = {ob.original.name_full}
    data = getattr(ob, "data", None)
    if data is not None:
        deps.add(getattr(data, "original", data).name_full)
    if inst.is_instance and inst.parent is not None:
        deps.add(inst.parent.original.name_full)
    if ob.type in GP_TYPES:
        for layer in getattr(ob.data, "layers", ()):
            parent = getattr(layer, "parent", None)
            if parent is not None:
                deps.add(parent.original.name_full)
    return deps


def ambient_socket(world):
    """The importer separates the camera sky from the diffuse World color."""
    if not world or not world.node_tree:
        return None
    socket = None
    for node in world.node_tree.nodes:
        if node.get("open_brush_ambient"):
            if node.type == 'MIX_RGB':
                return node.inputs[1]
            if node.type == 'BACKGROUND':
                socket = node.inputs['Color']
    return socket


def brush_lighting(depsgraph):
    """Capture only the imported Sun roles, in the gamma project's native RGB."""
    scene = depsgraph.scene_eval
    if not scene.get("open_brush_lighting"):
        return None

    def gamma(rgb):
        return tuple(12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
                     for x in np.maximum(rgb, 0.0))

    socket = ambient_socket(scene.world)
    ambient = gamma(socket.default_value[:3]) if socket is not None else (0., 0., 0.)
    off = ((0., 1., 0.), (0., 0., 0.), False)
    suns = [off, off]
    roles = {}
    for index, role in enumerate(("Shadow", "NoShadow")):
        ob = scene.get("open_brush_sun_" + role)
        if ob is not None:
            roles[ob.original] = index
    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob.type != 'LIGHT' or inst.is_instance or not inst.show_self:
            continue
        index = roles.get(ob.original)
        if index is None or ob.data.type != 'SUN':
            continue
        # Blender emits down local -Z. Shaders use the direction toward the Sun.
        direction = R_B2OB @ np.asarray(inst.matrix_world)[:3, 2]
        length = np.linalg.norm(direction)
        if length < 1e-8:
            continue
        light = ob.data
        rgb = gamma(np.asarray(light.color) * (light.energy / np.pi))
        suns[index] = (tuple(direction / length), rgb, index == 0 and light.use_shadow and any(rgb))
    return ambient, *suns


def capture_scene(depsgraph, st, test_break=None, use_gpencil: bool | None = None, cache=None, dirty=None):
    """Capture meshes, curves, and Grease Pencil objects as plain NumPy snapshots.

    With ``cache`` (a dict owned by the caller), records of instances whose IDs
    are not in ``dirty`` are reused instead of captured again; ``dirty=None``
    captures everything. The cache is replaced only when the pass completes.
    """
    if use_gpencil is None:
        use_gpencil = gpencil_enabled(depsgraph, st)
    use_curves = bool(st.use_curves)
    view_layer = depsgraph.view_layer.name

    meshes = []
    curves = []
    gpencil = []
    mat_cache = {}
    new_cache = {} if cache is not None else None
    completed = True

    for inst in depsgraph.object_instances:
        if test_break is not None and test_break():
            completed = False
            break
        if not inst.show_self:
            continue
        ob = inst.object
        if not getattr(ob, "visible_camera", True):
            continue
        otype = ob.type
        if otype in GEOM_TYPES:
            kind = "mesh"
        elif use_curves and otype in ('CURVE', 'CURVES'):
            kind = "curve"
        elif use_gpencil and otype in GP_TYPES:
            kind = "gp"
        else:
            continue

        key = deps = None
        if new_cache is not None:
            key = _instance_key(inst, ob)
            deps = _instance_deps(inst, ob)
            entry = cache.get(key)
            if entry is not None and dirty is not None and entry[0] == kind and not (entry[1] & dirty):
                records = entry[2]
                new_cache[key] = entry
                (meshes if kind == "mesh" else curves if kind == "curve" else gpencil).extend(records)
                continue

        M = np.array(inst.matrix_world, dtype=np.float64)
        if kind == "mesh":
            rec = _capture_mesh(ob, M, mat_cache)
            records = [rec] if rec is not None else []
            meshes.extend(records)
        elif kind == "curve":
            if otype == 'CURVE':
                records = _capture_curve_object(ob, M, mat_cache)
            else:
                records = _capture_curves_v3(ob, M, mat_cache)
            curves.extend(records)
        else:
            rec = _capture_gp_object(ob, M, depsgraph, view_layer)
            records = [rec] if rec is not None else []
            gpencil.extend(records)
        if new_cache is not None:
            new_cache[key] = (kind, deps, records)

    if new_cache is not None and completed:
        cache.clear()
        cache.update(new_cache)
    return SimpleNamespace(meshes=meshes, curves=curves, gpencil=gpencil,
                           lighting=brush_lighting(depsgraph))


# ======================================================================================
# Cameras
# ======================================================================================

def _build_camera(view_b: np.ndarray, proj_gl: np.ndarray, width: int, height: int, scene_scale: float):
    """Convert Blender view + OpenGL projection matrices into Open Brush WebGPU camera data.

    Keeps ``view_ob`` strictly orthonormal so ``_common.wgsl``'s ``camera_pos_ws()``
    (which reads ``-r3.w`` without normalizing row 3) reconstructs the exact camera
    origin in Open Brush world space.
    """
    s = float(scene_scale)
    proj_wgpu = D_GL2WGPU @ proj_gl
    is_ortho = abs(proj_gl[3, 3]) >= 0.5

    view_ob = np.eye(4, dtype=np.float64)
    view_ob[:3, :3] = view_b[:3, :3] @ R_B2OB.T
    view_ob[:3, 3] = view_b[:3, 3] * s

    proj_ob = proj_wgpu.copy()
    if is_ortho:
        proj_ob[:, :3] /= s
    else:
        proj_ob[:, 3] *= s

    view_proj = proj_ob @ view_ob

    try:
        world_b = np.linalg.inv(view_b)
    except np.linalg.LinAlgError:
        world_b = np.eye(4, dtype=np.float64)
    cam_pos_b = world_b[:3, 3].copy()
    cam_back_b = world_b[:3, 2].copy()
    norm = float(np.linalg.norm(cam_back_b))
    if norm > 1e-12:
        cam_back_b /= norm
    else:
        cam_back_b = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Pixel width in world meters at distance 1 (persp) or total ortho width (for screen-space GP)
    if is_ortho:
        world_per_px = (2.0 / max(abs(proj_gl[0, 0]), 1e-9)) / max(float(width), 1.0)
    else:
        world_per_px = (2.0 / max(abs(proj_gl[0, 0]), 1e-9)) / max(float(width), 1.0)

    return SimpleNamespace(
        view_proj=view_proj,
        proj_wgpu=proj_wgpu,
        view_b=view_b,
        is_ortho=bool(is_ortho),
        cam_pos_b=cam_pos_b,
        cam_back_b=cam_back_b,
        cam_pos_ob=(R_B2OB @ cam_pos_b) * s,
        cam_back_ob=R_B2OB @ cam_back_b,
        scene_scale=s,
        width=int(width),
        height=int(height),
        world_per_px=float(world_per_px),
    )


def render_camera(scene, depsgraph, cam_obj, width: int, height: int, scene_scale: float):
    r = scene.render
    view_b = np.array(cam_obj.matrix_world.normalized().inverted(), dtype=np.float64)
    proj_gl = np.array(
        cam_obj.calc_matrix_camera(
            depsgraph,
            x=width,
            y=height,
            scale_x=r.pixel_aspect_x,
            scale_y=r.pixel_aspect_y,
        ),
        dtype=np.float64,
    )
    return _build_camera(view_b, proj_gl, width, height, scene_scale)


def viewport_camera(rv3d, width: int, height: int, scene_scale: float):
    view_b = np.array(rv3d.view_matrix, dtype=np.float64)
    proj_gl = np.array(rv3d.window_matrix, dtype=np.float64)
    return _build_camera(view_b, proj_gl, width, height, scene_scale)
