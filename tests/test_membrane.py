"""Checks the membrane brushes. Needs numpy, but not Blender or wgpu: python tests/test_membrane.py"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.dont_write_bytecode = True

from openbrush.brushes.membrane import MembraneFill, _topology
from openbrush.catalog import BrushCatalog
from openbrush.replay import replay_stroke

NAMES = ("MatteMembrane", "ShinyMembrane", "DiamondMembrane", "OutlinedMembrane")


def twisted_loop():
    t = np.arange(96) * 2 * np.pi / 96
    return np.column_stack([np.sin(2 * t), np.cos(t), np.sin(3 * t)])


class MembraneTest(unittest.TestCase):
    """The first few follow Open Brush's own Assets/Editor/Tests/TestMembraneFill.cs."""

    def test_every_inner_edge_is_shared(self):
        fill, triangles = MembraneFill.create(twisted_loop()), _topology().triangles
        self.assertEqual((len(fill.boundary), len(fill.vertices), len(triangles)), (384, 1007, 1628))
        edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertEqual(((counts == 1).sum(), counts.max()), (384, 2))

    def test_closing_and_repeated_points_change_nothing(self):
        path = twisted_loop()
        repeated = np.concatenate([path[:12], path[11:], path[:1]])
        np.testing.assert_allclose(MembraneFill.create(repeated).vertices, MembraneFill.create(path).vertices, atol=1e-9)

    def test_thin_strokes_are_empty(self):
        def fill(*points):
            return MembraneFill.create(points, tolerance=0.00125)
        self.assertIsNone(fill((0, 0, 0), (0.002, 0, 0)))
        self.assertIsNone(fill((0, 0, 0), (0.002, 0, 0), (0.002, 0.00002, 0)))
        self.assertIsNotNone(fill((0, 0, 0), (0.002, 0, 0), (0.002, 0.00026, 0)))

    def test_flat_stroke_stays_flat(self):
        fill = MembraneFill.create([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
        self.assertEqual(abs(fill.vertices[:, 2]).max(), 0)
        np.testing.assert_allclose(fill.normals(), np.tile((0, 0, 1), (1007, 1)), atol=1e-9)

    def replay(self, name, point_colors=None):
        path = twisted_loop() * 3
        return replay_stroke(BrushCatalog.get_brush_by_name(name), path.tolist(), [(0, 0, 0, 1)] * 96, [1] * 96,
                             list(range(96)), size=0.5, scale=1, color=(1, 1, 1, 1), seed=1, point_colors=point_colors)

    def test_strokes(self):
        for name in NAMES:
            with self.subTest(name):
                mesh = self.replay(name)
                outline = name == "OutlinedMembrane"
                self.assertEqual((mesh.num_verts, mesh.num_tris), (8174, 9400) if outline else (2014, 3256))
                self.assertTrue(np.isfinite(mesh.normals).all())
                self.assertLess(mesh.triangles.max(), mesh.num_verts)

    def test_point_colors_blend(self):
        colors = np.zeros((96, 3))
        colors[:48, 0] = colors[48:, 2] = 1
        for name in NAMES:
            with self.subTest(name):
                fill = self.replay(name, colors).colors[:2014]
                self.assertTrue(((fill[:, 0] > 0.3) & (fill[:, 2] > 0.3)).any())


if __name__ == "__main__":
    unittest.main()
