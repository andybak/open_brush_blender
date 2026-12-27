"""Pure-Python tests for per-point stroke normals."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_gp_vertex_groups as gp_tests  # noqa: E402


class StrokeNormalTests(unittest.TestCase):
    # Same stubbed package setup as the vertex group tests
    setUpClass = classmethod(gp_tests.TestGPVertexGroupBrushes.setUpClass.__func__)
    tearDownClass = classmethod(gp_tests.TestGPVertexGroupBrushes.tearDownClass.__func__)

    def _ribbon(self, forward, n=8, brush="Ink", up=(1.0, 0.0, 0.0), tilt=None):
        pts = np.stack([np.linspace(0, 1, n), np.zeros(n), np.zeros(n)], axis=1)
        orient = None
        if forward is not None:
            orient = np.tile(np.array([*forward, *up]), (n, 1))
        items = self.strokes.polyline_to_draw_items(
            pts, np.full(n, 0.05), (1, 0, 0), 1.0, brush, 1.0, 10.0, 0, gp_tests._make_cam(),
            orient=orient, tilts=None if tilt is None else np.full(n, tilt),
        )
        self.assertTrue(items)
        verts = np.concatenate([np.asarray(i.mesh.vertices) for i in items])
        return np.ptp(self.strokes.ob_to_blender_points(verts, 10.0), axis=0)

    def test_dots_keep_spacing_independent_of_radius(self):
        # A 10x canvas stroke with diameter 0.8 m spaces Dots 0.25 m apart.
        pts = np.zeros((45, 3))
        pts[:, 0] = np.linspace(0, 8.1, 45)
        stroke = gp_tests._make_stroke(pts, brush="Dots")
        stroke.radius[:] = 0.4
        stroke.brush_scale = 10.0
        items = self.strokes._gp_stroke_items(
            stroke, "grid", gp_tests._make_cam(), gp_tests._make_settings(), 0)
        self.assertEqual(len(items), 1)
        mesh = items[0].mesh
        centers = np.asarray(mesh.normals)[::4]
        self.assertEqual(len(centers), 33)
        np.testing.assert_allclose(np.linalg.norm(np.diff(centers, axis=0), axis=1), 2.5, atol=1e-4)
        diagonals = np.linalg.norm(np.asarray(mesh.vertices)[::4] - centers, axis=1)
        np.testing.assert_allclose(diagonals, 8 / np.sqrt(2), atol=1e-4)

    def test_camera_moves_reuse_oriented_ribbons_and_particles(self):
        pts = np.zeros((16, 3))
        pts[:, 0] = np.linspace(0, 1, len(pts))
        for brush in ("Ink", "Dots"):
            stroke = gp_tests._make_stroke(pts, brush=brush)
            stroke.orient = np.tile([0., 0., 1., 1., 0., 0.], (len(pts), 1))
            st = gp_tests._make_settings()
            cam = gp_tests._make_cam()

            def mesh():
                return self.strokes._gp_stroke_items(stroke, "GP", cam, st, 0)[0].mesh

            first = mesh()
            cam.cam_pos_ob = np.array([0., 50., 0.])
            self.assertIs(mesh(), first)
            for name in ("gp_size_scale", "scene_scale", "seed", "boil_frame"):
                setattr(st, name, getattr(st, name) + 1)
                updated = mesh()
                self.assertIsNot(updated, first, name)
                first = updated

    def test_camera_facing_and_screen_width_strokes_follow_view(self):
        pts = np.zeros((16, 3))
        pts[:, 0] = np.linspace(0, 1, len(pts))
        stroke = gp_tests._make_stroke(pts)
        cam = gp_tests._make_cam()
        cam.is_ortho = True
        st = gp_tests._make_settings()

        def extent():
            mesh = self.strokes._gp_stroke_items(stroke, "GP", cam, st, 0)[0].mesh
            return np.ptp(np.asarray(mesh.vertices), axis=0)

        before = extent()
        cam.cam_back_ob = np.array([0., 1., 0.])
        self.assertFalse(np.allclose(before, extent()))
        stroke.screen = True
        stroke.radius[:] = 25.
        stroke.orient = np.tile([0., 0., 1., 1., 0., 0.], (len(pts), 1))
        before = extent()
        cam.world_per_px *= 2
        np.testing.assert_allclose(extent()[2], before[2] * 2, rtol=1e-5)

    def test_ribbon_lies_in_plane_of_given_normal(self):
        facing_z = self._ribbon((0, 0, 1))
        self.assertGreater(facing_z[1], 0.05)
        self.assertLess(facing_z[2], 1e-4)
        facing_y = self._ribbon((0, 1, 0))
        self.assertGreater(facing_y[2], 0.05)
        self.assertLess(facing_y[1], 1e-4)

    def test_up_is_optional(self):
        for brush in ("Ink", "Flat", "ThickPaint", "Splatter", "SquarePaper", "Icing"):
            extent = self._ribbon((0, 0, 1), brush=brush, up=(0, 0, 0))
            self.assertTrue(np.isfinite(extent).all(), brush)
            self.assertGreater(extent[1], 0.02, brush)

    def test_tilt_rotates_about_stroke(self):
        extent = self._ribbon((0, 0, 1), up=(0, 0, 0), tilt=np.pi / 2)
        self.assertGreater(extent[2], 0.05)
        self.assertLess(extent[1], 1e-4)

    def test_normals_need_every_point_and_follow_scale(self):
        sg = self.scene_graph
        orient = np.tile([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], (3, 1))
        self.assertTrue(sg._has_normals(orient))
        # A surface tilted 45 degrees, stretched along Z: its normal leans towards Y
        out = sg._transform_orient(orient, np.diag([1.0, 1.0, 2.0]))
        np.testing.assert_allclose(out[0, :3], [0.0, 1.0, 0.5])
        orient[1, :3] = 0.0
        self.assertFalse(sg._has_normals(orient))
        self.assertFalse(sg._has_normals(None))

    def test_sparse_stroke_is_subdivided_with_orientation(self):
        extent = self._ribbon((0, 0, 1), n=2)
        self.assertGreater(extent[1], 0.05)
        self.assertLess(extent[2], 1e-4)

    def test_without_orientation_faces_camera(self):
        extent = self._ribbon(None)  # camera looks along Y
        self.assertGreater(extent[2], 0.05)

    def test_orientation_survives_mixed_brush_split(self):
        n = 12
        pts = np.stack([np.linspace(0, 1, n), np.zeros(n), np.zeros(n)], axis=1)
        stroke = gp_tests._make_stroke(pts, point_brushes=("Ink",) * 6 + ("Flat",) * 6)
        stroke.orient = np.tile([0.0, 0.0, 1.0, 1.0, 0.0, 0.0], (n, 1))
        items = self.strokes._gp_stroke_items(stroke, "GP", gp_tests._make_cam(), gp_tests._make_settings(), 0)
        self.assertEqual({i.descriptor.durable_name for i in items}, {"Ink", "Flat"})
        for item in items:
            extent = np.ptp(self.strokes.ob_to_blender_points(item.mesh.vertices, 10.0), axis=0)
            self.assertGreater(extent[1], 0.05)
            self.assertLess(extent[2], 1e-4)


if __name__ == "__main__":
    unittest.main()
