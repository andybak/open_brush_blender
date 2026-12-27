"""Two-Sun lighting and the main Sun's orthographic shadow pass."""

from pathlib import Path

import numpy as np

from .openbrush.render import shaders
from .openbrush.render.renderer import _pack_frame_bytes

SIZE = 2048
SOURCE = Path(__file__).with_suffix(".wgsl").read_text(encoding="utf-8")


def lighting_module(device, name):
    # The standalone renderer and shadow pass keep the original three bindings.
    before, rest = shaders.read_common_text().split("// BEGIN LIGHT SOURCE")
    _, after = rest.split("// END LIGHT SOURCE")
    return device.create_shader_module(label=f"lit.{name}", code=before + SOURCE + after + shaders.read_body_text(name))


def world_bounds(vertices, model):
    """Eight corners per slot, cached with the vertex upload."""
    xyz = vertices[:, :3]
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    corners = np.where(np.arange(8)[:, None] & [1, 2, 4], hi, lo)
    return corners @ model[:3, :3].T + model[:3, 3]


def shadow_matrix(direction, bounds):
    """Fit the casters in WebGPU clip space, with depth increasing away from the Sun."""
    z = -np.asarray(direction, dtype=float)
    x = np.cross(np.eye(3)[np.argmin(np.abs(z))], z)
    x /= np.linalg.norm(x)
    basis = np.array([x, np.cross(x, z), z])
    pts = bounds @ basis.T
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = max(float(np.max(hi - lo)) * 0.01, 0.001)
    scale = np.array([2., 2., 1.]) / (hi - lo + 2 * pad)
    matrix = np.eye(4)
    matrix[:3, :3] = basis * scale[:, None]
    matrix[:3, 3] = -(lo - pad) * scale - [1., 1., 0.]
    return matrix


class Lighting:
    def __init__(self, renderer):
        self.device = device = renderer.device
        self.shadow_layout = renderer._pipeline_layout
        self.frame_layout = renderer._frame_bgl
        self.wgpu = wgpu = renderer._wgpu
        stage = wgpu.ShaderStage.FRAGMENT
        self.layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": stage, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": stage, "texture": {"sample_type": "depth"}},
            {"binding": 2, "visibility": stage, "sampler": {"type": "comparison"}},
        ])
        self.buffer = self._uniform(9 * 16)
        self.sampler = device.create_sampler(compare="less-equal", min_filter="linear", mag_filter="linear")
        self.pipelines = {}
        self.frames = {}
        self.texture = None
        self.resolution = 0

    def _uniform(self, size):
        usage = self.wgpu.BufferUsage
        return self.device.create_buffer(size=size, usage=usage.UNIFORM | usage.COPY_DST)

    def _target(self, size):
        if self.resolution >= size:
            return
        if self.texture is not None:
            self.texture.destroy()
        usage = self.wgpu.TextureUsage
        self.texture = self.device.create_texture(
            size=(size, size, 1), format="depth32float", usage=usage.TEXTURE_BINDING | usage.RENDER_ATTACHMENT)
        self.view = self.texture.create_view()
        self.group = self.device.create_bind_group(layout=self.layout, entries=[
            {"binding": 0, "resource": {"buffer": self.buffer}},
            {"binding": 1, "resource": self.view},
            {"binding": 2, "resource": self.sampler},
        ])
        self.resolution = size

    def _pipeline(self, body, entry):
        key = (body, entry)
        if key not in self.pipelines:
            # Run the original vertex deformation and fragment discard tests.
            # The standalone module never samples the depth target being written.
            module = shaders.load_module(self.device, body)
            self.pipelines[key] = self.device.create_render_pipeline(
                label=f"shadow.{body}", layout=self.shadow_layout,
                vertex={"module": module, "entry_point": entry.vertex_entry,
                        "buffers": [shaders.create_vertex_buffer_layout()]},
                fragment={"module": module, "entry_point": entry.fragment_entry, "targets": []},
                primitive={"topology": "triangle-list", "cull_mode": entry.cull_mode or "none"},
                depth_stencil={"format": "depth32float", "depth_compare": "less", "depth_write_enabled": True,
                               "depth_bias": 2, "depth_bias_slope_scale": 1.5},
            )
        return self.pipelines[key]

    def prepare(self, rig, groups, slots, time):
        data = np.zeros((9, 4), dtype="<f4")
        draws = []
        casters = []
        if rig is not None:
            ambient, main, fill = rig
            data[4] = (*ambient, 1.)
            data[5, :3], data[6, :3] = main[:2]
            data[7, :3], data[8, :3] = fill[:2]
            if main[2]:
                casters = [(g, slot) for g, slot in zip(groups, slots)
                           if g.material.resolved.blend_mode == "opaque"]
        self._target(SIZE if casters else 1)
        if casters:
            bounds = np.concatenate([slot["bounds"] for _, slot in casters])
            matrix = shadow_matrix(main[0], bounds)
            data[:4] = matrix.T
            data[5, 3] = 1.
            # One frame binding per distinct model, reused across camera moves.
            models = {}
            for group, slot in casters:
                if group.model_key not in models:
                    i = len(models)
                    if i not in self.frames:
                        buf = self._uniform(shaders.FRAME_SIZE)
                        bg = self.device.create_bind_group(layout=self.frame_layout, entries=[
                            {"binding": 0, "resource": {"buffer": buf}}])
                        self.frames[i] = buf, bg
                    buf, bg = self.frames[i]
                    self.device.queue.write_buffer(buf, 0, _pack_frame_bytes(matrix, group.model, (SIZE, SIZE), time))
                    models[group.model_key] = bg
                mat = group.material
                pipe = self._pipeline(mat.resolved.shader_body, mat.passes[0])
                draws.append((pipe, models[group.model_key], slot, mat.tex_bg, group.num_indices))
        self.device.queue.write_buffer(self.buffer, 0, data)
        return draws

    def encode(self, encoder, draws):
        if not draws:
            return
        render = encoder.begin_render_pass(color_attachments=[], depth_stencil_attachment={
            "view": self.view, "depth_clear_value": 1., "depth_load_op": "clear", "depth_store_op": "store"})
        for pipe, frame, slot, textures, count in draws:
            render.set_pipeline(pipe)
            render.set_bind_group(0, frame)
            render.set_bind_group(1, slot["mat_bg"])
            render.set_bind_group(2, textures)
            render.set_vertex_buffer(0, slot["vertex_buffer"])
            render.set_index_buffer(slot["index_buffer"], "uint32", 0, count * 4)
            render.draw_indexed(count)
        render.end()

    def close(self):
        if self.texture is not None:
            self.texture.destroy()
        self.buffer.destroy()
        for buf, _ in self.frames.values():
            buf.destroy()
