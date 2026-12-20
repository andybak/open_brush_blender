"""Thread-safe wgpu offscreen renderer wrapping ``openbrush.render.Renderer``.

No ``bpy`` imports live here so viewport rendering can run on a background thread.
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from . import png_loader
from .openbrush.render import (
    Renderer as _BaseRenderer,
    build_interleaved_vertices,
    read_back,
    resolve_material,
    shaders as _shaders,
)
from .openbrush.render.renderer import _pack_frame_bytes, _transform_to_matrix4
from .strokes import build_draw_items, linear_to_srgb_rgb, srgb_to_linear_array

BACKGROUND_DEPTH = 1e10

_lock = threading.Lock()
_cached_renderer: Optional["BlenderRenderer"] = None


def has_wgpu() -> bool:
    """Return True if the ``wgpu`` Python package is importable."""
    return importlib.util.find_spec("wgpu") is not None


def read_back_depth(device, texture, width: int, height: int) -> np.ndarray:
    """Copy a Depth32Float texture to a (height, width) float32 numpy array."""
    import wgpu

    unpadded_bpr = width * 4
    padded_bpr = ((unpadded_bpr + 255) // 256) * 256
    size = padded_bpr * height
    staging = device.create_buffer(
        size=size,
        usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
        label="openbrush_blender.depth_readback",
    )
    encoder = device.create_command_encoder()
    encoder.copy_texture_to_buffer(
        {
            "texture": texture,
            "mip_level": 0,
            "origin": (0, 0, 0),
            "aspect": "depth-only",
        },
        {
            "buffer": staging,
            "offset": 0,
            "bytes_per_row": padded_bpr,
            "rows_per_image": height,
        },
        (width, height, 1),
    )
    device.queue.submit([encoder.finish()])
    staging.map_sync(wgpu.MapMode.READ)
    raw = staging.read_mapped()
    arr = np.frombuffer(raw, dtype=np.float32, count=size // 4).reshape(height, padded_bpr // 4)
    out = arr[:, :width].copy()
    staging.unmap()
    try:
        staging.destroy()
    except Exception:
        pass
    return out


class BlenderRenderer(_BaseRenderer):
    """Extended offscreen Renderer with resize, PNG fallback, depth readback, and occlusion."""

    def __init__(self, width: int, height: int):
        super().__init__(width, height, background=(0.0, 0.0, 0.0, 1.0))
        self._recreate_targets(width, height)
        self._depth_only_pipeline = None
        self._transparent_pipelines = {}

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
        tex = self.device.create_texture(
            size=(w, h, 1),
            format="rgba8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
            label=f"openbrush.tex.{path.name}",
        )
        self.device.queue.write_texture(
            {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
            arr.tobytes(),
            {"offset": 0, "bytes_per_row": w * 4, "rows_per_image": h},
            (w, h, 1),
        )
        view = tex.create_view()
        result = (tex, view)
        self._texture_cache[key] = result
        return result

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
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        bg = tuple(float(v) for v in background)
        if len(bg) == 3:
            bg = bg + (1.0,)

        # Prepare depth-only occluder items
        depth_resources = []
        slot_index = 0
        for item in depth_only_items:
            mesh = item.mesh
            if mesh is None or int(getattr(mesh, "num_verts", 0)) == 0:
                continue
            triangles = np.asarray(mesh.triangles, dtype=np.int32)
            if triangles.size == 0 or triangles.ndim != 2 or triangles.shape[0] == 0:
                continue
            resolved = resolve_material(shader="Unlit", blend_mode="opaque")
            model = _transform_to_matrix4(item.transform)
            verts = build_interleaved_vertices(mesh, item.color_override)
            indices = triangles.reshape(-1).astype(np.uint32, copy=False)
            vb_bytes = np.ascontiguousarray(verts, dtype="<f4").tobytes()
            idx_bytes = np.ascontiguousarray(indices, dtype="<u4").tobytes()
            slot = self._get_draw_slot(slot_index, len(vb_bytes), len(idx_bytes))
            slot_index += 1
            frame_data = _pack_frame_bytes(view_proj, model, (self.width, self.height), float(time))
            self.device.queue.write_buffer(slot["frame_buf"], 0, frame_data)
            self.device.queue.write_buffer(slot["mat_buf"], 0, resolved.uniform_bytes())
            self.device.queue.write_buffer(slot["vertex_buffer"], 0, vb_bytes)
            self.device.queue.write_buffer(slot["index_buffer"], 0, idx_bytes)
            tex_bg = self._get_texture_bind_group(resolved)
            depth_resources.append((self._get_depth_only_pipeline(), slot, tex_bg, int(indices.shape[0])))

        # Prepare color draw items (opaque first, then blended in input order)
        prepared = []
        for order, item in enumerate(draw_items):
            mesh = item.mesh
            if mesh is None or int(getattr(mesh, "num_verts", 0)) == 0:
                continue
            triangles = np.asarray(mesh.triangles, dtype=np.int32)
            if triangles.size == 0 or triangles.ndim != 2 or triangles.shape[0] == 0:
                continue
            resolved = resolve_material(
                item.material,
                shader=item.shader,
                descriptor=item.descriptor,
                blend_mode=item.blend_mode,
            )
            model = _transform_to_matrix4(item.transform)
            verts = build_interleaved_vertices(mesh, item.color_override)
            indices = triangles.reshape(-1).astype(np.uint32, copy=False)
            prepared.append((order, resolved, model, verts, indices))

        prepared.sort(key=lambda row: (0 if row[1].blend_mode == "opaque" else 1, row[0]))

        color_resources = []
        for _order, resolved, model, verts, indices in prepared:
            pass_pipelines = [
                self._get_pipeline_ex(
                    resolved.shader_body,
                    sp.blend_mode or resolved.blend_mode,
                    sp.cull_mode or "none",
                    sp.vertex_entry,
                    sp.fragment_entry,
                    transparent=transparent,
                )
                for sp in _shaders.passes_for_shader(resolved.shader_body)
            ]
            vb_bytes = np.ascontiguousarray(verts, dtype="<f4").tobytes()
            idx_bytes = np.ascontiguousarray(indices, dtype="<u4").tobytes()
            slot = self._get_draw_slot(slot_index, len(vb_bytes), len(idx_bytes))
            slot_index += 1
            frame_data = _pack_frame_bytes(view_proj, model, (self.width, self.height), float(time))
            self.device.queue.write_buffer(slot["frame_buf"], 0, frame_data)
            self.device.queue.write_buffer(slot["mat_buf"], 0, resolved.uniform_bytes())
            self.device.queue.write_buffer(slot["vertex_buffer"], 0, vb_bytes)
            self.device.queue.write_buffer(slot["index_buffer"], 0, idx_bytes)
            tex_bg = self._get_texture_bind_group(resolved)
            color_resources.append((pass_pipelines, slot, tex_bg, int(indices.shape[0])))

        pending_warmup = bool(self._warmup_pending)
        self._warmup_pending.clear()

        def _encode_and_submit(do_read_depth: bool):
            encoder = self.device.create_command_encoder()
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
            self.device.queue.submit([encoder.finish()])
            self.device.queue.on_submitted_work_done_sync()
            rgba = read_back(self.device, self._color_texture, self.width, self.height)
            depth = read_back_depth(self.device, self._depth_texture, self.width, self.height) if do_read_depth else None
            return rgba, depth

        if pending_warmup:
            _encode_and_submit(False)
        return _encode_and_submit(want_depth)

    def close(self) -> None:
        for attr in ("_color_texture", "_depth_texture", "_white_tex", "_neutral_normal_tex", "_frame_buffer"):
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
            transparent=bool(st.transparent),
            want_depth=want_depth,
        )

    if check is not None:
        check()
    progress(0.95, "Finishing")

    # Convert top-to-bottom uint8 sRGB -> bottom-to-top float32 scene-linear premultiplied RGBA
    rgba_f = rgba_u8[::-1].astype(np.float32) * (1.0 / 255.0)
    linear = np.empty_like(rgba_f, dtype=np.float32)
    if st.transparent:
        a = np.clip(rgba_f[..., 3], 0.0, 1.0)
        safe_a = np.where(a > 1e-5, a, 1.0)[..., None]
        straight_srgb = np.where(a[..., None] > 1e-5, rgba_f[..., :3] / safe_a, 0.0)
        linear_rgb = srgb_to_linear_array(straight_srgb)
        linear[..., :3] = linear_rgb * a[..., None]
        linear[..., 3] = a
    else:
        linear[..., :3] = srgb_to_linear_array(rgba_f[..., :3])
        linear[..., 3] = 1.0

    if ss > 1:
        linear = linear.reshape(height, ss, width, ss, 4).mean(axis=(1, 3)).astype(np.float32)

    depth_out = None
    if want_depth and depth_ndc is not None:
        d = _unproject_depth(depth_ndc[::-1], cam.proj_wgpu)
        if ss > 1:
            d = d.reshape(height, ss, width, ss).min(axis=(1, 3))
        depth_out = d[..., None].astype(np.float32)

    return linear, depth_out
