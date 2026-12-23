"""Pure-Python unit tests for Grease Pencil vertex-group brush selection."""

from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _install_bpy_stub():
    saved = sys.modules.get("bpy")
    bpy_mod = types.ModuleType("bpy")
    bpy_mod.app = SimpleNamespace(version=(5, 3, 0))
    bpy_mod.types = SimpleNamespace(
        MaterialGPencilStyle=SimpleNamespace(bl_rna=SimpleNamespace(properties={})),
        Material=type("Material", (), {}),
        NodeTree=type("NodeTree", (), {}),
        Library=type("Library", (), {}),
    )
    sys.modules["bpy"] = bpy_mod
    return saved


def _load_pkg():
    pkg_name = ROOT.name
    parent = str(ROOT.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        pkg = importlib.import_module(pkg_name)
    except (ModuleNotFoundError, ImportError):
        # Fallback when parent directory is not readable (e.g. sandboxed test run)
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(ROOT / "__init__.py"),
            submodule_search_locations=[str(ROOT)],
        )
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = pkg
        spec.loader.exec_module(pkg)
    return pkg


def _make_cam():
    return SimpleNamespace(
        view_b=np.eye(4, dtype=np.float64),
        is_ortho=False,
        cam_pos_b=np.array([0.0, -5.0, 0.0], dtype=np.float64),
        cam_back_b=np.array([0.0, -1.0, 0.0], dtype=np.float64),
        cam_pos_ob=np.array([0.0, 0.0, -50.0], dtype=np.float64),
        cam_back_ob=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        world_per_px=0.002,
        scene_scale=10.0,
    )


def _make_settings(gp_brush="Ink"):
    return SimpleNamespace(
        seed=0,
        boil_frame=0,
        gp_brush=gp_brush,
        gp_size_scale=1.0,
        scene_scale=10.0,
    )


def _make_mat(brush="SCENE", size_scale=1.0, use_color=False, color_override=None):
    return SimpleNamespace(
        brush=brush,
        size_scale=size_scale,
        use_color=use_color,
        color_override=color_override,
        stroke_holdout=False,
        fill_holdout=False,
    )


def _make_stroke(pts, *, brush=None, point_brushes=None, cyclic=False, alpha=1.0, mat=None):
    p = np.asarray(pts, dtype=np.float64)
    n = len(p)
    return SimpleNamespace(
        mat=mat if mat is not None else _make_mat(),
        P=p,
        radius=np.full(n, 0.05, dtype=np.float64),
        alpha=np.full(n, alpha, dtype=np.float64) if np.isscalar(alpha) else np.asarray(alpha, dtype=np.float64),
        color=np.array([0.8, 0.2, 0.1], dtype=np.float64),
        screen=False,
        cyclic=cyclic,
        show_stroke=True,
        show_fill=False,
        fill_group=0,
        fill_color=np.array([0.5, 0.5, 0.5], dtype=np.float64),
        fill_alpha=0.0,
        brush=brush,
        point_brushes=point_brushes,
    )


class TestGPVertexGroupBrushes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_bpy = _install_bpy_stub()
        pkg_name = ROOT.name
        parent = str(ROOT.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        spec_sg = importlib.util.spec_from_file_location(f"{pkg_name}.scene_graph", str(ROOT / "scene_graph.py"))
        spec_st = importlib.util.spec_from_file_location(f"{pkg_name}.strokes", str(ROOT / "strokes.py"))
        # Register lightweight parent package so relative imports work without gpu/gpu_extras
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(ROOT)]
        cls._saved_pkg = sys.modules.get(pkg_name)
        sys.modules[pkg_name] = pkg
        cls.scene_graph = importlib.util.module_from_spec(spec_sg)
        sys.modules[f"{pkg_name}.scene_graph"] = cls.scene_graph
        spec_sg.loader.exec_module(cls.scene_graph)
        cls.strokes = importlib.util.module_from_spec(spec_st)
        sys.modules[f"{pkg_name}.strokes"] = cls.strokes
        spec_st.loader.exec_module(cls.strokes)

    @classmethod
    def tearDownClass(cls) -> None:
        pkg_name = ROOT.name
        for name in (f"{pkg_name}.strokes", f"{pkg_name}.scene_graph"):
            sys.modules.pop(name, None)
        if cls._saved_pkg is None:
            sys.modules.pop(pkg_name, None)
        else:
            sys.modules[pkg_name] = cls._saved_pkg
        if cls._saved_bpy is None:
            sys.modules.pop("bpy", None)
        else:
            sys.modules["bpy"] = cls._saved_bpy

    def test_match_brush_name(self) -> None:
        m = self.strokes.match_brush_name
        self.assertEqual(m("OilPaint"), "OilPaint")
        self.assertEqual(m("oilpaint"), "OilPaint")
        self.assertEqual(m("Oil Paint"), "OilPaint")
        self.assertEqual(m("  plasma "), "Plasma")
        self.assertEqual(m("3D Printing Brush"), "3D Printing Brush")
        self.assertEqual(m("3dprintingbrush"), "3D Printing Brush")
        self.assertIsNone(m(""))
        self.assertIsNone(m(None))
        self.assertIsNone(m("NotABrushGroup"))
        self.assertIsNone(m("ArmatureBone_L"))

    def test_whole_stroke_override_beats_scene_and_material(self) -> None:
        pts = [[i * 0.2, 0.0, 0.0] for i in range(6)]
        mat = _make_mat(brush="Wire")
        stroke = _make_stroke(pts, brush="Plasma", mat=mat)
        items = self.strokes._gp_stroke_items(stroke, "GP", _make_cam(), _make_settings("Ink"), 0)
        self.assertTrue(items)
        self.assertEqual({it.descriptor.durable_name for it in items}, {"Plasma"})

    def test_partial_stroke_split_with_midpoint_continuity(self) -> None:
        pts = np.array([[float(i), 0.0, 0.0] for i in range(6)], dtype=np.float64)
        rad = np.linspace(0.02, 0.07, 6)
        alpha = np.linspace(0.5, 1.0, 6)
        pbrushes = ("OilPaint", "OilPaint", "Plasma", "Plasma", None, None)

        runs = self.strokes._split_stroke_by_brush(pts, rad, alpha, pbrushes, "Ink", cyclic=False)
        self.assertEqual([r[3] for r in runs], ["OilPaint", "Plasma", "Ink"])
        self.assertTrue(all(not r[4] for r in runs))
        # Adjacent runs share exact midpoint coordinates (no gap!)
        np.testing.assert_allclose(runs[0][0][-1], runs[1][0][0])
        np.testing.assert_allclose(runs[0][0][-1], [1.5, 0.0, 0.0])
        np.testing.assert_allclose(runs[1][0][-1], runs[2][0][0])
        np.testing.assert_allclose(runs[1][0][-1], [3.5, 0.0, 0.0])

        stroke = _make_stroke(pts, point_brushes=pbrushes)
        items = self.strokes._gp_stroke_items(stroke, "GP", _make_cam(), _make_settings("Ink"), 0)
        names = [it.descriptor.durable_name for it in items]
        self.assertEqual(names, ["OilPaint", "Plasma", "Ink"])

        # bake_stroke_meshes shares _gp_stroke_items and produces non-empty geometry
        cap = SimpleNamespace(meshes=[], curves=[], gpencil=[SimpleNamespace(name="GP", in_front=False, layers=[[stroke]])])
        baked = self.strokes.bake_stroke_meshes(cap, _make_cam(), _make_settings("Ink"))
        self.assertEqual(len(baked), 1)
        self.assertGreater(len(baked[0].triangles), 0)

    def test_single_vertex_brush_runs(self) -> None:
        pts = np.array([[float(i), 0.0, 0.0] for i in range(5)], dtype=np.float64)
        pbrushes = ("Plasma", None, "OilPaint", None, "Wire")
        stroke = _make_stroke(pts, point_brushes=pbrushes)
        runs = self.strokes._split_stroke_by_brush(stroke.P, stroke.radius, stroke.alpha, pbrushes, "Ink", cyclic=False)
        self.assertEqual([r[3] for r in runs], ["Plasma", "Ink", "OilPaint", "Ink", "Wire"])
        for r in runs:
            self.assertGreaterEqual(len(r[0]), 2)
        items = self.strokes._gp_stroke_items(stroke, "GP", _make_cam(), _make_settings("Ink"), 0)
        self.assertEqual([it.descriptor.durable_name for it in items], ["Plasma", "Ink", "OilPaint", "Ink", "Wire"])

    def test_two_point_stroke_with_two_brushes(self) -> None:
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        pbrushes = ("OilPaint", "Plasma")
        runs = self.strokes._split_stroke_by_brush(pts, np.array([0.05, 0.05]), np.array([1.0, 1.0]), pbrushes, "Ink", False)
        self.assertEqual(len(runs), 2)
        np.testing.assert_allclose(runs[0][0], [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        np.testing.assert_allclose(runs[1][0], [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
        items = self.strokes._gp_stroke_items(_make_stroke(pts, point_brushes=pbrushes), "GP", _make_cam(), _make_settings("Ink"), 0)
        self.assertEqual([it.descriptor.durable_name for it in items], ["OilPaint", "Plasma"])

    def test_cyclic_mixed_and_uniform_strokes(self) -> None:
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rad = np.full(4, 0.05)
        alpha = np.full(4, 1.0)
        # Wrapped run: indices 3 and 0 are OilPaint, 1 and 2 are Plasma
        runs = self.strokes._split_stroke_by_brush(
            pts, rad, alpha, ("OilPaint", "Plasma", "Plasma", "OilPaint"), "Ink", cyclic=True
        )
        self.assertEqual([r[3] for r in runs], ["Plasma", "OilPaint"])
        # Closed loop continuity on both boundaries
        np.testing.assert_allclose(runs[0][0][-1], runs[1][0][0])
        np.testing.assert_allclose(runs[1][0][-1], runs[0][0][0])

        # Uniform cyclic stroke stays unsplit and cyclic=True
        u_runs = self.strokes._split_stroke_by_brush(
            pts, rad, alpha, ("OilPaint",) * 4, "Ink", cyclic=True
        )
        self.assertEqual(len(u_runs), 1)
        self.assertEqual(u_runs[0][3], "OilPaint")
        self.assertTrue(u_runs[0][4])

    def test_unassigned_matching_default_does_not_split(self) -> None:
        pts = np.array([[float(i), 0.0, 0.0] for i in range(4)], dtype=np.float64)
        runs = self.strokes._split_stroke_by_brush(
            pts, np.full(4, 0.05), np.full(4, 1.0), (None, "Ink", None, "Ink"), "Ink", cyclic=True
        )
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0][3], "Ink")
        self.assertTrue(runs[0][4])

    def test_resample_point_brushes_curve_types(self) -> None:
        sg = self.scene_graph
        vg = {0: "OilPaint", 1: "Plasma"}
        bidx = np.array([0, 0, 1, 1], dtype=np.int32)

        # POLY
        b, pb = sg._resample_point_brushes(bidx, sg.POLY, False, 1, 4, vg)
        self.assertIsNone(b)
        self.assertEqual(pb, ("OilPaint", "OilPaint", "Plasma", "Plasma"))

        # CATMULL_ROM open (3 segments * res=4 + 1 = 13)
        b, pb = sg._resample_point_brushes(bidx, sg.CATMULL_ROM, False, 4, 13, vg)
        self.assertIsNone(b)
        self.assertEqual(len(pb), 13)
        self.assertEqual(pb[:6], ("OilPaint",) * 6)
        self.assertEqual(pb[6:], ("Plasma",) * 7)

        # BEZIER cyclic (4 segments * res=4 = 16)
        b, pb = sg._resample_point_brushes(bidx, sg.BEZIER, True, 4, 16, vg)
        self.assertIsNone(b)
        self.assertEqual(len(pb), 16)
        self.assertEqual(pb[0], "OilPaint")
        self.assertEqual(pb[8], "Plasma")

        # NURBS open
        b, pb = sg._resample_point_brushes(bidx, sg.NURBS, False, 3, 10, vg)
        self.assertIsNone(b)
        self.assertEqual(len(pb), 10)
        self.assertEqual(pb[0], "OilPaint")
        self.assertEqual(pb[-1], "Plasma")

        # Uniform fast path
        b, pb = sg._resample_point_brushes(np.array([1, 1, 1], dtype=np.int32), sg.CATMULL_ROM, False, 8, 17, vg)
        self.assertEqual(b, "Plasma")
        self.assertIsNone(pb)


if __name__ == "__main__":
    unittest.main()
