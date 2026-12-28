"""Thread-safe wgpu offscreen renderer wrapping ``openbrush.render.Renderer``.

No ``bpy`` imports live here so viewport rendering can run on a background thread.
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from . import lighting, png_loader
from .openbrush.render import (
    Renderer as _BaseRenderer,
    build_interleaved_vertices,
    resolve_material,
    shaders as _shaders,
)
from .openbrush.render.renderer import _pack_frame_bytes, _transform_to_matrix4
from .strokes import build_draw_items, linear_to_srgb_rgb, srgb_to_linear_array

BACKGROUND_DEPTH = 1e10

_lock = threading.Lock()
_cached_renderer: Optional["BlenderRenderer"] = None


_VERTEX_BYTES = 26 * 4  # build_interleaved_vertices: 26 float32 per vertex
_MAX_GROUP_BYTES = 128 << 20  # cap on one merged vertex buffer
_MATERIAL_CACHE_MAX = 1024

# TextureImporter.enableMipMap is off for these Open Brush texture GUIDs.
# Some are waveform lookup tables, where averaging neighbouring values
# changes the shader input rather than filtering a visible surface.
_NO_MIPS = frozenset({
    "2e1a7d5cb3753244e97923f78cc37197",  # Waveform
    "164c6b5add812494f8f5395410e84ac8",  # Plasma
    "d6a5bd2db2f9407499d2c40e01d0fd06",  # Rain
    "0c1a21747a147e64ca86bb92080382ab",  # Sparks
    "7c5b7a5849a78d74594c537e2592bca7",  # WaveformTube
    "7c9e2c33abd01d5468b670b8d02d6925",  # WaveformPulse
    "ea466d6b6f5981a418210cf0db7aee16",  # LightWire
})


def _mip_count(path, width, height):
    # Bundled textures are powers of two. Keep arbitrary external images
    # at their original resolution if a box filter would truncate an edge.
    if path.stem in _NO_MIPS or width & (width - 1) or height & (height - 1):
        return 1
    return max(width, height).bit_length()


def _half_texture(rgba):
    """Average packed brush channels independently, including alpha masks."""
    h, w = rgba.shape[:2]
    total = rgba[::2, ::2].astype(np.uint16)
    if w > 1:
        total += rgba[::2, 1::2]
    if h > 1:
        total += rgba[1::2, ::2]
        if w > 1:
            total += rgba[1::2, 1::2]
    count = min(2, h) * min(2, w)
    return ((total + count // 2) // count).astype(np.uint8)


class _Material:
    """A resolved material with its uniform bytes, passes and texture bind group."""

    __slots__ = ("resolved", "uniform_bytes", "passes", "tex_bg", "key")

    def __init__(self, resolved, tex_bg):
        self.resolved = resolved
        self.uniform_bytes = resolved.uniform_bytes()
        self.passes = tuple(_shaders.passes_for_shader(resolved.shader_body))
        self.tex_bg = tex_bg
        textures = tuple(
            str(resolved.texture_paths.get(prop)) for prop, _binding in _shaders.TEXTURE_SLOTS
        )
        self.key = (resolved.shader_body, resolved.blend_mode, self.uniform_bytes, textures)


class _DrawGroup:
    """Items merged into one vertex/index buffer and drawn with one call per pass."""

    def __init__(self, key, material, model, model_key, depth_only):
        self.key = key
        self.material = material
        self.model = model
        self.model_key = model_key
        self.depth_only = depth_only
        self.members = []
        self.vertex_bytes = 0
        self.num_indices = 0

    def add(self, mesh, triangles, color_override, vbytes):
        self.members.append((mesh, triangles, color_override))
        self.vertex_bytes += vbytes
        self.num_indices += int(triangles.size)

    @property
    def refs(self):
        return tuple((m, c) for m, _t, c in self.members)

    @property
    def signature(self):
        sig = self.__dict__.get("_sig")
        if sig is None:
            sig = self._sig = (
                self.key,
                self.depth_only,
                tuple((id(m), id(c)) for m, _t, c in self.members),
            )
        return sig

    def build(self):
        verts = []
        indices = []
        offset = 0
        for mesh, triangles, color_override in self.members:
            verts.append(build_interleaved_vertices(mesh, color_override))
            indices.append(triangles.reshape(-1).astype(np.uint32) + np.uint32(offset))
            offset += int(mesh.num_verts)
        return np.concatenate(verts, axis=0), np.concatenate(indices)


def has_wgpu() -> bool:
    """Return True if the ``wgpu`` Python package is importable."""
    return importlib.util.find_spec("wgpu") is not None


def _padded_bytes_per_row(width: int) -> int:
    """Bytes per row of a 4-byte-per-texel copy, padded to WebGPU's 256-byte alignment."""
    return ((int(width) * 4 + 255) // 256) * 256


def _srgb_luts() -> Tuple[np.ndarray, np.ndarray]:
    """Lookup tables from 8-bit sRGB to scene-linear float32.

    ``opaque[c]`` decodes a channel. ``premult[a * 256 + c]`` takes a channel
    ``c`` premultiplied by alpha ``a`` (both 0..255), un-premultiplies it,
    decodes it, and premultiplies again in linear space.
    """
    c = np.arange(256, dtype=np.float64) / 255.0
    opaque = srgb_to_linear_array(c)
    a = c[:, None]
    straight = np.where(a > 1e-5, c[None, :] / np.where(a > 1e-5, a, 1.0), 0.0)
    premult = (srgb_to_linear_array(straight) * a).astype(np.float32).ravel()
    return opaque, premult


_SRGB_OPAQUE_LUT, _SRGB_PREMULT_LUT = _srgb_luts()


def srgb8_to_linear_premultiplied(rgba_u8: np.ndarray, transparent: bool) -> np.ndarray:
    """(H, W, 4) uint8 sRGB (premultiplied when transparent) -> float32 scene-linear premultiplied RGBA."""
    out = np.empty(rgba_u8.shape, dtype=np.float32)
    rgb = rgba_u8[..., :3]
    if transparent:
        alpha = rgba_u8[..., 3]
        idx = alpha[..., None].astype(np.intp) * 256 + rgb
        out[..., :3] = _SRGB_PREMULT_LUT[idx]
        out[..., 3] = alpha * np.float32(1.0 / 255.0)
    else:
        out[..., :3] = _SRGB_OPAQUE_LUT[rgb]
        out[..., 3] = 1.0
    return out


# Draw the sky before any brushes so additive and transparent passes blend
# against the same colors as Blender's World. The importer's ramp has 9 stops.
_SKY_SHADER = """
struct Sky {
    axis: vec4f,
    projection: vec4f,
    stops: array<vec4f, 9>,
}
@group(0) @binding(0) var<uniform> sky: Sky;
struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) ray: vec3f,
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> Vertex {
    let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    let ray = xy * sky.projection.xy + sky.projection.zw;
    return Vertex(vec4f(xy, 1.0, 1.0), vec3f(ray, -1.0));
}
@fragment fn fs(v: Vertex) -> @location(0) vec4f {
    let t = clamp(dot(normalize(v.ray), sky.axis.xyz) * 4.0 + 4.0, 0.0, 8.0);
    let i = min(u32(t), 7u);
    let rgb = mix(sky.stops[i].rgb, sky.stops[i+1u].rgb, t - f32(i));
    let srgb = select(1.055 * pow(rgb, vec3f(1.0 / 2.4)) - 0.055, rgb * 12.92, rgb <= vec3f(0.0031308));
    return vec4f(srgb, 1.0);
}
"""


def _sky_uniforms(cam, sky):
    axis, stops = sky
    data = np.zeros((11, 4), dtype=np.float32)
    data[0, :3] = cam.view_b[:3, :3] @ axis
    # Orthographic rays are all parallel. Include lens shift for perspective.
    if not cam.is_ortho:
        p = cam.proj_wgpu
        data[1] = (1 / p[0, 0], 1 / p[1, 1], p[0, 2] / p[0, 0], p[1, 2] / p[1, 1])
    data[2:] = stops
    return data


class BlenderRenderer(_BaseRenderer):
    """Extended offscreen Renderer with resize, PNG fallback, depth readback, and occlusion."""

    def __init__(self, width: int, height: int):
        super().__init__(width, height, background=(0.0, 0.0, 0.0, 1.0))
        # A single sampler is shared by the brush shaders. Filter along
        # tilted ribbons without blurring across their narrow dimension.
        self._sampler = self.device.create_sampler(
            label="openbrush.brush_sampler",
            address_mode_u="repeat", address_mode_v="repeat", address_mode_w="repeat",
            mag_filter="linear", min_filter="linear", mipmap_filter="linear",
            max_anisotropy=4,
        )
        self._recreate_targets(width, height)
        self._depth_only_pipeline = None
        self._transparent_pipelines = {}
        self.lighting = lighting.Lighting(self)
        self._pipeline_layout = _shaders.create_pipeline_layout(
            self.device, [self._frame_bgl, self._material_bgl, self._texture_bgl, self.lighting.layout])

    def _get_module(self, shader_body):
        if shader_body not in self._modules:
            self._modules[shader_body] = lighting.lighting_module(self.device, shader_body)
        return self._modules[shader_body]

    def _staging_buffer(self, name: str, size: int):
        """Readback buffer kept across frames, recreated only when ``size`` changes."""
        staging = self.__dict__.setdefault("_staging", {})
        entry = staging.get(name)
        if entry is not None and entry[0] == size:
            return entry[1]
        if entry is not None:
            try:
                entry[1].destroy()
            except Exception:
                pass
        wgpu = self._wgpu
        buf = self.device.create_buffer(
            size=size,
            usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
            label=f"openbrush_blender.readback.{name}",
        )
        staging[name] = (size, buf)
        return buf

    def _destroy_staging(self) -> None:
        for _size, buf in self.__dict__.get("_staging", {}).values():
            try:
                buf.destroy()
            except Exception:
                pass
        self.__dict__["_staging"] = {}

    def _encode_readback(self, encoder, want_depth: bool):
        """Record color (and depth) copies into staging buffers on ``encoder``."""
        bpr = _padded_bytes_per_row(self.width)
        size = bpr * self.height
        targets = [("color", self._color_texture, "all")]
        if want_depth:
            targets.append(("depth", self._depth_texture, "depth-only"))
        out = []
        for name, texture, aspect in targets:
            buf = self._staging_buffer(name, size)
            encoder.copy_texture_to_buffer(
                {"texture": texture, "mip_level": 0, "origin": (0, 0, 0), "aspect": aspect},
                {"buffer": buf, "offset": 0, "bytes_per_row": bpr, "rows_per_image": self.height},
                (self.width, self.height, 1),
            )
            out.append(buf)
        return out

    def _map_readback(self, buf, dtype) -> np.ndarray:
        """Map a staging buffer and return its rows without padding, as (H, W*4/itemsize)."""
        wgpu = self._wgpu
        bpr = _padded_bytes_per_row(self.width)
        itemsize = np.dtype(dtype).itemsize
        buf.map_sync(wgpu.MapMode.READ)
        try:
            raw = buf.read_mapped()
            arr = np.frombuffer(raw, dtype=dtype, count=bpr * self.height // itemsize)
            arr = arr.reshape(self.height, bpr // itemsize)[:, : self.width * 4 // itemsize]
            return np.array(arr, copy=True)
        finally:
            buf.unmap()

    def _recreate_targets(self, width: int, height: int) -> None:
        wgpu = self._wgpu
        for attr in ("_color_texture", "_depth_texture"):
            old = getattr(self, attr, None)
            if old is not None:
                try:
                    old.destroy()
                except Exception:
                    pass
        self.width = int(width)
        self.height = int(height)
        self._color_texture = self.device.create_texture(
            size=(self.width, self.height, 1),
            format="rgba8unorm",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
            label="openbrush_blender.color_target",
        )
        self._color_view = self._color_texture.create_view()
        self._depth_texture = self.device.create_texture(
            size=(self.width, self.height, 1),
            format="depth32float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
            label="openbrush_blender.depth_target",
        )
        self._depth_view = self._depth_texture.create_view()

    def resize(self, width: int, height: int) -> None:
        if int(width) == self.width and int(height) == self.height:
            return
        self._recreate_targets(width, height)

    def _load_texture(self, path: Path):
        """Load PNG textures via png_loader so Pillow is not required inside Blender."""
        key = str(path)
        cached = self._texture_cache.get(key)
        if cached is not None:
            return cached
        wgpu = self._wgpu
        arr = png_loader.load_png_rgba(path)
        # Flip vertically: wgpu v=0 is top row, Unity v=0 is bottom row.
        arr = np.ascontiguousarray(arr[::-1, :, :])
        h, w = arr.shape[0], arr.shape[1]
        levels = _mip_count(path, w, h)
        tex = self.device.create_texture(
            size=(w, h, 1),
            mip_level_count=levels,
            format="rgba8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
            label=f"openbrush.tex.{path.name}",
        )
        for level in range(levels):
            if level:
                arr = _half_texture(arr)
            h, w = arr.shape[:2]
            self.device.queue.write_texture(
                {"texture": tex, "mip_level": level, "origin": (0, 0, 0)},
                arr,
                {"offset": 0, "bytes_per_row": w * 4, "rows_per_image": h},
                (w, h, 1),
            )
        view = tex.create_view()
        result = (tex, view)
        self._texture_cache[key] = result
        return result

    def _prepare_sky(self, uniforms):
        if getattr(self, "_sky_buffer", None) is None:
            module = self.device.create_shader_module(label="Open Brush sky", code=_SKY_SHADER)
            self._sky_pipeline = self.device.create_render_pipeline(
                layout="auto",
                vertex={"module": module, "entry_point": "vs"},
                fragment={"module": module, "entry_point": "fs", "targets": [{"format": "rgba8unorm"}]},
                depth_stencil={"format": "depth32float", "depth_write_enabled": False, "depth_compare": "always"},
            )
            usage = self._wgpu.BufferUsage
            self._sky_buffer = self.device.create_buffer(size=uniforms.nbytes, usage=usage.UNIFORM | usage.COPY_DST)
            self._sky_group = self.device.create_bind_group(
                layout=self._sky_pipeline.get_bind_group_layout(0),
                entries=[{"binding": 0, "resource": {"buffer": self._sky_buffer, "size": uniforms.nbytes}}],
            )
        self.device.queue.write_buffer(self._sky_buffer, 0, uniforms)

    def _get_depth_only_pipeline(self):
        if self._depth_only_pipeline is None:
            module = self._get_module("Unlit")
            self._depth_only_pipeline = self.device.create_render_pipeline(
                label="openbrush_blender.depth_only",
                layout=self._pipeline_layout,
                vertex={
                    "module": module,
                    "entry_point": "vs_main",
                    "buffers": [_shaders.create_vertex_buffer_layout()],
                },
                fragment={
                    "module": module,
                    "entry_point": "fs_main",
                    "targets": [{"format": "rgba8unorm", "write_mask": 0}],
                },
                primitive={
                    "topology": "triangle-list",
                    "cull_mode": "none",
                    "front_face": "ccw",
                },
                depth_stencil={
                    "format": "depth32float",
                    "depth_write_enabled": True,
                    "depth_compare": "less",
                },
                multisample={"count": 1},
            )
            self._warmup_pending.add("__depth_only__")
        return self._depth_only_pipeline

    def _get_pipeline_ex(
        self,
        shader_body: str,
        blend_mode: str,
        cull_mode: str = "none",
        vertex_entry: str = "vs_main",
        fragment_entry: str = "fs_main",
        *,
        transparent: bool = False,
    ):
        if transparent and blend_mode == "alpha":
            key = (shader_body, blend_mode, cull_mode, vertex_entry, fragment_entry, True)
            pipe = self._transparent_pipelines.get(key)
            if pipe is None:
                module = self._get_module(shader_body)
                pipe = self.device.create_render_pipeline(
                    label=f"openbrush_blender.transparent.{shader_body}.{cull_mode}",
                    layout=self._pipeline_layout,
                    vertex={
                        "module": module,
                        "entry_point": vertex_entry,
                        "buffers": [_shaders.create_vertex_buffer_layout()],
                    },
                    fragment={
                        "module": module,
                        "entry_point": fragment_entry,
                        "targets": [
                            {
                                "format": "rgba8unorm",
                                "blend": {
                                    "color": {
                                        "src_factor": "src-alpha",
                                        "dst_factor": "one-minus-src-alpha",
                                        "operation": "add",
                                    },
                                    "alpha": {
                                        "src_factor": "one",
                                        "dst_factor": "one-minus-src-alpha",
                                        "operation": "add",
                                    },
                                },
                            }
                        ],
                    },
                    primitive={
                        "topology": "triangle-list",
                        "cull_mode": cull_mode or "none",
                        "front_face": "ccw",
                    },
                    depth_stencil={
                        "format": "depth32float",
                        "depth_write_enabled": False,
                        "depth_compare": "less",
                    },
                    multisample={"count": 1},
                )
                self._transparent_pipelines[key] = pipe
                self._warmup_pending.add(key)
            return pipe
        return self._get_pipeline(shader_body, blend_mode, cull_mode, vertex_entry, fragment_entry)

    # Draw batching ---------------------------------------------------------

    def _material_for(self, item, depth_only: bool) -> "_Material":
        """Resolve an item's material once and reuse it across items and frames.

        ``resolve_material`` re-reads the brush catalogue JSON on every call
        (~3 ms), so results are cached by the identity of the inputs. The cache
        keeps references to those inputs so their ids cannot be reused.
        """
        cache = self.__dict__.setdefault("_material_cache", {})
        if depth_only:
            refs = (None, "Unlit", None, "opaque")
        else:
            refs = (item.material, item.shader, item.descriptor, item.blend_mode)
        key = tuple(id(r) if i in (0, 2) else r for i, r in enumerate(refs))
        entry = cache.get(key)
        if entry is not None and entry[0][0] is refs[0] and entry[0][2] is refs[2]:
            return entry[1]
        if len(cache) >= _MATERIAL_CACHE_MAX:
            cache.clear()
        resolved = resolve_material(refs[0], shader=refs[1], descriptor=refs[2], blend_mode=refs[3])
        mat = _Material(resolved, self._get_texture_bind_group(resolved))
        cache[key] = (refs, mat)
        return mat

    def _group_items(self, items, *, depth_only: bool) -> list:
        """Merge items into as few draws as draw order allows.

        Opaque items with the same material and transform are merged wherever
        they appear: the depth test makes their order irrelevant. Blended items
        merge only with the run of identical neighbours before them, so
        compositing order is unchanged. Opaque draws come first, then blended
        draws in input order, as before.
        """
        cap = self._max_group_bytes()
        opaque, blended = [], []
        open_opaque = {}
        for order, item in enumerate(items):
            mesh = item.mesh
            if mesh is None or int(getattr(mesh, "num_verts", 0)) == 0:
                continue
            triangles = np.asarray(mesh.triangles)
            if triangles.size == 0 or triangles.ndim != 2 or triangles.shape[0] == 0:
                continue
            mat = self._material_for(item, depth_only)
            model = _transform_to_matrix4(item.transform)
            model_key = np.asarray(model, dtype=np.float64).tobytes()
            key = (mat.key, model_key)
            vbytes = int(mesh.num_verts) * _VERTEX_BYTES
            color_override = None if depth_only else item.color_override
            is_opaque = depth_only or mat.resolved.blend_mode == "opaque"
            if is_opaque:
                group = open_opaque.get(key)
            else:
                group = blended[-1] if blended and blended[-1].key == key else None
            if group is None or (group.vertex_bytes + vbytes > cap and group.members):
                group = _DrawGroup(key, mat, model, model_key, depth_only)
                (opaque if is_opaque else blended).append(group)
                if is_opaque:
                    open_opaque[key] = group
            group.add(mesh, triangles, color_override, vbytes)
        return opaque + blended

    def _max_group_bytes(self) -> int:
        limit = int(self.device.limits.get("max-buffer-size", 256 << 20))
        return max(_VERTEX_BYTES, min(limit, _MAX_GROUP_BYTES))

    def _assign_slots(self, groups) -> list:
        """Give each group a draw slot, reusing slots that already hold its geometry.

        A slot remembers the meshes it was last filled from. A group with the
        same meshes (the cached surfaces of an orbiting viewport, or an
        unchanged frame) gets that slot back and skips building and uploading
        its vertices.
        """
        while len(self._draw_slots) < len(groups):
            self._draw_slots.append(None)
        by_sig = {}
        for index, slot in enumerate(self._draw_slots):
            if slot is not None and slot.get("sig") is not None:
                by_sig.setdefault(slot["sig"], index)
        claimed = [None] * len(groups)
        taken = set()
        for gi, group in enumerate(groups):
            index = by_sig.get(group.signature)
            if index is not None and index not in taken:
                claimed[gi] = index
                taken.add(index)
        free = (i for i in range(len(self._draw_slots)) if i not in taken)
        out = []
        for gi, group in enumerate(groups):
            index = claimed[gi]
            if index is not None:
                out.append(self._draw_slots[index])
                continue
            index = next(free)
            taken.add(index)
            verts, indices = group.build()
            vb_bytes = np.ascontiguousarray(verts, dtype="<f4").tobytes()
            idx_bytes = np.ascontiguousarray(indices, dtype="<u4").tobytes()
            slot = self._get_draw_slot(index, len(vb_bytes), len(idx_bytes))
            self.device.queue.write_buffer(slot["vertex_buffer"], 0, vb_bytes)
            self.device.queue.write_buffer(slot["index_buffer"], 0, idx_bytes)
            slot["bounds"] = lighting.world_bounds(verts, group.model)
            slot["sig"] = group.signature
            slot["refs"] = group.refs
            out.append(slot)
        # Slots unused this frame drop their meshes so they can be freed.
        for index, slot in enumerate(self._draw_slots):
            if slot is not None and index not in taken:
                slot["sig"] = None
                slot["refs"] = None
        return out

    def render_scene(
        self,
        draw_items,
        depth_only_items,
        view_proj: np.ndarray,
        *,
        time: float = 0.0,
        background: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        transparent: bool = False,
        want_depth: bool = False,
        sky=None,
        rig=None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if sky is not None:
            self._prepare_sky(sky)
        bg = tuple(float(v) for v in background)
        if len(bg) == 3:
            bg = bg + (1.0,)

        frame_cache = {}

        def frame_bytes(model_key, model):
            data = frame_cache.get(model_key)
            if data is None:
                data = frame_cache[model_key] = _pack_frame_bytes(
                    view_proj, model, (self.width, self.height), float(time)
                )
            return data

        depth_groups = self._group_items(depth_only_items, depth_only=True)
        color_groups = self._group_items(draw_items, depth_only=False)
        slots = self._assign_slots(depth_groups + color_groups)

        depth_resources = []
        color_resources = []
        for group, slot in zip(depth_groups + color_groups, slots):
            mat = group.material
            self.device.queue.write_buffer(slot["frame_buf"], 0, frame_bytes(group.model_key, group.model))
            self.device.queue.write_buffer(slot["mat_buf"], 0, mat.uniform_bytes)
            if group.depth_only:
                depth_resources.append((self._get_depth_only_pipeline(), slot, mat.tex_bg, group.num_indices))
                continue
            pass_pipelines = [
                self._get_pipeline_ex(
                    mat.resolved.shader_body,
                    sp.blend_mode or mat.resolved.blend_mode,
                    sp.cull_mode or "none",
                    sp.vertex_entry,
                    sp.fragment_entry,
                    transparent=transparent,
                )
                for sp in mat.passes
            ]
            color_resources.append((pass_pipelines, slot, mat.tex_bg, group.num_indices))

        shadows = self.lighting.prepare(rig, depth_groups + color_groups, slots, time)
        pending_warmup = bool(self._warmup_pending)
        self._warmup_pending.clear()

        def _encode_and_submit(do_read_depth: bool, do_read_back: bool = True):
            encoder = self.device.create_command_encoder()
            self.lighting.encode(encoder, shadows)
            color_attachment = {
                "view": self._color_view,
                "clear_value": bg,
                "load_op": "clear",
                "store_op": "store",
            }
            depth_attachment = {
                "view": self._depth_view,
                "depth_clear_value": 1.0,
                "depth_load_op": "clear",
                "depth_store_op": "store",
            }
            render_pass = encoder.begin_render_pass(
                color_attachments=[color_attachment],
                depth_stencil_attachment=depth_attachment,
            )
            render_pass.set_viewport(0, 0, self.width, self.height, 0.0, 1.0)
            if sky is not None:
                render_pass.set_pipeline(self._sky_pipeline)
                render_pass.set_bind_group(0, self._sky_group)
                render_pass.draw(3)
            render_pass.set_bind_group(3, self.lighting.group)
            for pipeline, slot, tex_bg, nidx in depth_resources:
                render_pass.set_bind_group(0, slot["frame_bg"])
                render_pass.set_bind_group(1, slot["mat_bg"])
                render_pass.set_bind_group(2, tex_bg)
                render_pass.set_vertex_buffer(0, slot["vertex_buffer"])
                render_pass.set_index_buffer(slot["index_buffer"], "uint32", 0, nidx * 4)
                render_pass.set_pipeline(pipeline)
                render_pass.draw_indexed(nidx, 1, 0, 0, 0)
            for pass_pipelines, slot, tex_bg, nidx in color_resources:
                render_pass.set_bind_group(0, slot["frame_bg"])
                render_pass.set_bind_group(1, slot["mat_bg"])
                render_pass.set_bind_group(2, tex_bg)
                render_pass.set_vertex_buffer(0, slot["vertex_buffer"])
                render_pass.set_index_buffer(slot["index_buffer"], "uint32", 0, nidx * 4)
                for pipeline in pass_pipelines:
                    render_pass.set_pipeline(pipeline)
                    render_pass.draw_indexed(nidx, 1, 0, 0, 0)
            render_pass.end()
            if not do_read_back:
                self.device.queue.submit([encoder.finish()])
                self.device.queue.on_submitted_work_done_sync()
                return None, None
            # Copies go in the same submit as the draw; mapping waits for it.
            buffers = self._encode_readback(encoder, do_read_depth)
            self.device.queue.submit([encoder.finish()])
            rgba = self._map_readback(buffers[0], np.uint8).reshape(self.height, self.width, 4)
            depth = self._map_readback(buffers[1], np.float32) if do_read_depth else None
            return rgba, depth

        if pending_warmup:
            _encode_and_submit(False, do_read_back=False)
        return _encode_and_submit(want_depth)

    def close(self) -> None:
        self.lighting.close()
        self._destroy_staging()
        self.__dict__.pop("_material_cache", None)
        for attr in ("_color_texture", "_depth_texture", "_white_tex", "_neutral_normal_tex", "_frame_buffer", "_sky_buffer"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.destroy()
                except Exception:
                    pass
                setattr(self, attr, None)
        for tex, _view in getattr(self, "_texture_cache", {}).values():
            try:
                tex.destroy()
            except Exception:
                pass
        self._texture_cache.clear()
        for slot in getattr(self, "_draw_slots", []):
            if slot is None:
                continue
            for key in ("frame_buf", "mat_buf", "vertex_buffer", "index_buffer"):
                buf = slot.get(key)
                if buf is not None:
                    try:
                        buf.destroy()
                    except Exception:
                        pass
        self._draw_slots.clear()
        self._pipelines.clear()
        self._transparent_pipelines.clear()
        self._depth_only_pipeline = None
        self._modules.clear()
        self._texture_bind_groups.clear()


def _get_renderer(width: int, height: int) -> BlenderRenderer:
    global _cached_renderer
    if _cached_renderer is None:
        _cached_renderer = BlenderRenderer(width, height)
    else:
        _cached_renderer.resize(width, height)
    return _cached_renderer


def shutdown() -> None:
    """Release the cached wgpu renderer and GPU buffers."""
    global _cached_renderer
    with _lock:
        if _cached_renderer is not None:
            _cached_renderer.close()
            _cached_renderer = None


def is_busy() -> bool:
    """True while another thread is drawing."""
    return _lock.locked()


def _unproject_depth(depth_ndc: np.ndarray, proj_wgpu: np.ndarray) -> np.ndarray:
    """Convert WebGPU [0, 1] NDC depth to linear Blender camera distance in meters."""
    p22 = float(proj_wgpu[2, 2])
    p23 = float(proj_wgpu[2, 3])
    p32 = float(proj_wgpu[3, 2])
    p33 = float(proj_wgpu[3, 3])
    z = depth_ndc.astype(np.float64)
    bg = z >= (1.0 - 1e-7)
    denom = p22 - z * p32
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1e-12)
    z_v = (z * p33 - p23) / safe_denom
    dist = -z_v
    out = np.where(bg | (~np.isfinite(dist)) | (dist < 0.0), BACKGROUND_DEPTH, dist)
    return out.astype(np.float32)


def render_frame(
    capture,
    cam,
    st,
    width: int,
    height: int,
    *,
    want_depth: bool = False,
    check=None,
    progress=None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build strokes and render one frame into scene-linear premultiplied RGBA (bottom-up)."""
    progress = progress or (lambda f, label: None)
    depth_only_items, draw_items = build_draw_items(capture, cam, st, check=check, progress=progress)
    if check is not None:
        check()

    ss = max(1, int(st.supersample))
    rw = max(1, int(width) * ss)
    rh = max(1, int(height) * ss)

    if st.transparent:
        bg = (0.0, 0.0, 0.0, 0.0)
    else:
        br, bg_g, bb = linear_to_srgb_rgb(st.background_color)
        bg = (br, bg_g, bb, 1.0)

    progress(0.55, "Rendering Open Brush")
    with _lock:
        r = _get_renderer(rw, rh)
        limits = r.device.limits
        max_dim = int(limits["max-texture-dimension-2d"])
        max_buf = int(limits["max-buffer-size"])
        while ss > 1:
            row_bytes = ((rw * 4 + 255) // 256) * 256
            if max(rw, rh) <= max_dim and row_bytes * rh <= max_buf:
                break
            ss -= 1
            rw = max(1, int(width) * ss)
            rh = max(1, int(height) * ss)
        r.resize(rw, rh)
        rgba_u8, depth_ndc = r.render_scene(
            draw_items,
            depth_only_items,
            cam.view_proj,
            time=float(st.shader_time),
            background=bg,
            rig=getattr(capture, "lighting", None),
            sky=_sky_uniforms(cam, st.sky) if not st.transparent and getattr(st, "sky", None) else None,
            transparent=bool(st.transparent),
            want_depth=want_depth,
        )

    if check is not None:
        check()
    progress(0.95, "Finishing")

    # Convert top-to-bottom uint8 sRGB -> bottom-to-top float32 scene-linear premultiplied RGBA
    linear = srgb8_to_linear_premultiplied(rgba_u8[::-1], bool(st.transparent))

    if ss > 1:
        linear = linear.reshape(height, ss, width, ss, 4).mean(axis=(1, 3)).astype(np.float32)

    depth_out = None
    if want_depth and depth_ndc is not None:
        d = _unproject_depth(depth_ndc[::-1], cam.proj_wgpu)
        if ss > 1:
            d = d.reshape(height, ss, width, ss).min(axis=(1, 3))
        depth_out = d[..., None].astype(np.float32)

    return linear, depth_out
