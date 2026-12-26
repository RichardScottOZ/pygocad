"""Pure synthetic unit tests for all pygocad readers and open-format exporters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pygocad
from pygocad import GocadSGReader, PLine, SGrid, TSurf, VSet, Voxet, check_gocad_ts, read_gocad_ts, read_sg_grid


def test_tsurf_vrtx_pvrtx_atom_and_exporters(tmp_path: Path):
    ts = tmp_path / "fault.ts"
    ts.write_text(
        """GOCAD TSurf 1
HEADER {
name:Fault_A
*solid*color:0.9 0.2 0.1 1
}
GOCAD_ORIGINAL_COORDINATE_SYSTEM
NAME MGA50
AXIS_NAME "X" "Y" "Z"
AXIS_UNIT "m" "m" "m"
ZPOSITIVE Elevation
END_ORIGINAL_COORDINATE_SYSTEM
PROPERTIES dip
NO_DATA_VALUES -99999
TFACE
PVRTX 10 100.0 200.0 -10.0 45.0
PVRTX 11 110.0 200.0 -12.0 46.5
PVRTX 12 105.0 210.0 -15.0 -99999
ATOM 13 10
TRGL 13 11 12
END
""",
        encoding="utf-8",
    )

    surf = pygocad.read(ts)
    assert isinstance(surf, TSurf)
    assert surf.name == "Fault_A"
    assert surf.color == pytest.approx((0.9, 0.2, 0.1))
    assert surf.crs["NAME"] == "MGA50"
    assert surf.vertices.shape == (3, 3)
    assert surf.triangles.tolist() == [[0, 1, 2]]
    assert np.isnan(surf.point_data["dip"][2])
    assert surf.point_data["dip"][0] == pytest.approx(45.0)

    # Backwards-compatible functions
    v, t = read_gocad_ts(ts)
    assert v.shape == (3, 3)
    assert t.tolist() == [[1, 2, 3]]
    meta = check_gocad_ts(ts)
    assert meta["PVRTX"] == 3 and meta["ATOM"] == 1 and meta["TRGL"] == 1

    pv = pytest.importorskip("pyvista")
    mesh = surf.to_pyvista()
    assert mesh.n_points == 3 and mesh.n_cells == 1
    vtp = surf.to_vtk(tmp_path / "fault.vtp")
    assert pv.read(vtp).n_cells == 1

    geoh5py = pytest.importorskip("geoh5py")
    g5 = surf.to_geoh5(tmp_path / "fault.geoh5")
    with geoh5py.Workspace(g5, mode="r") as ws:
        assert len(ws.objects) == 1
        assert ws.objects[0].n_vertices == 3


def test_voxet_3d_binary_and_exporters(tmp_path: Path):
    nx, ny, nz = 3, 4, 2
    dens = np.arange(nx * ny * nz, dtype=np.float32).reshape((nx, ny, nz), order="F")
    dens[0, 0, 0] = -99999.0
    (tmp_path / "model_dens@@").write_bytes(dens.astype(">f4").ravel(order="F").tobytes())

    lith = np.ones((nx, ny, nz), dtype=np.int16) * 5
    lith[2, 3, 1] = -9999
    (tmp_path / "model_lith@@").write_bytes(lith.astype(">i2").ravel(order="F").tobytes())

    vo = tmp_path / "model.vo"
    vo.write_text(
        """GOCAD Voxet 1
HEADER {
name:TestVoxet
}
AXIS_O 1000 2000 -500
AXIS_U 200 0 0
AXIS_V 0 300 0
AXIS_W 0 0 100
AXIS_N 3 4 2
PROPERTY 1 "density"
PROP_FILE 1 model_dens@@
PROP_ESIZE 1 4
PROP_ETYPE 1 IEEE
PROP_NO_DATA_VALUE 1 -99999
PROPERTY 2 "lithology"
PROP_FILE 2 model_lith@@
PROP_ESIZE 2 2
PROP_ETYPE 2 IEEE
PROP_NO_DATA_VALUE 2 -9999
END
""",
        encoding="utf-8",
    )

    vox = pygocad.read(vo)
    assert isinstance(vox, Voxet)
    assert vox.shape == (3, 4, 2)
    assert vox.spacing == pytest.approx((100.0, 100.0, 100.0))
    d = vox.read_property("density")
    assert d.shape == (3, 4, 2)
    assert np.isnan(d[0, 0, 0])
    assert d[1, 0, 0] == pytest.approx(1.0)
    l_arr = vox.read_property("lithology")
    assert np.isnan(l_arr[2, 3, 1]) and l_arr[0, 0, 0] == pytest.approx(5.0)

    pv = pytest.importorskip("pyvista")
    img = vox.to_pyvista()
    assert isinstance(img, pv.ImageData)
    assert img.n_points == 24

    xr = pytest.importorskip("xarray")
    ds = vox.to_xarray()
    assert ds["density"].shape == (2, 4, 3)  # (z, y, x)
    nc = vox.to_netcdf(tmp_path / "model.nc")
    with xr.open_dataset(nc) as ds_nc:
        assert np.allclose(ds_nc["density"].values, ds["density"].values, equal_nan=True)

    geoh5py = pytest.importorskip("geoh5py")
    g5 = vox.to_geoh5(tmp_path / "model.geoh5")
    with geoh5py.Workspace(g5, mode="r") as ws:
        assert ws.objects[0].shape == (3, 4, 2)


def test_sgrid_curvilinear_and_rectilinear(tmp_path: Path):
    # Curvilinear SGrid with POINTS_FILE
    nx, ny, nz = 2, 3, 2
    xs = np.array([0.0, 10.0])
    ys = np.array([0.0, 20.0, 40.0])
    zs = np.array([-10.0, 0.0])
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z + 0.1 * X], axis=-1).astype(">f4")  # tilted Z
    (tmp_path / "curv_pts@@").write_bytes(pts.ravel(order="F").tobytes())
    prop = np.linspace(1.0, 12.0, nx * ny * nz, dtype=">f4")
    (tmp_path / "curv_res@@").write_bytes(prop.tobytes())

    sg = tmp_path / "curv.sg"
    sg.write_text(
        """GOCAD SGrid 1
HEADER {
name:CurvGrid
}
AXIS_N 2 3 2
POINTS_FILE curv_pts@@
PROPERTY 1 "resistivity"
PROP_FILE 1 curv_res@@
PROP_ESIZE 1 4
END
""",
        encoding="utf-8",
    )

    grid_obj = pygocad.read(sg)
    assert isinstance(grid_obj, SGrid)
    assert isinstance(GocadSGReader(sg), SGrid)
    pv = pytest.importorskip("pyvista")
    sgrid_pv = read_sg_grid(sg, return_pyvista=True)
    assert isinstance(sgrid_pv, pv.StructuredGrid)
    assert sgrid_pv.n_points == 12
    assert "resistivity" in sgrid_pv.point_data


def test_vset_and_pline_roundtrip(tmp_path: Path):
    vs = tmp_path / "pts.vs"
    vs.write_text(
        """GOCAD VSet 1
HEADER {
name:InversionPts
}
PROPERTIES density
PVRTX 1 10.0 20.0 -5.0 2.75
PVRTX 2 15.0 25.0 -8.0 2.90
END
""",
        encoding="utf-8",
    )
    vset = pygocad.read(vs)
    assert isinstance(vset, VSet)
    assert vset.points.shape == (2, 3)
    assert vset.point_data["density"].tolist() == pytest.approx([2.75, 2.90])

    pl = tmp_path / "line.pl"
    pl.write_text(
        """GOCAD PLine 1
HEADER {
name:SeismicLine
}
ILINE
VRTX 1 0.0 0.0 0.0
VRTX 2 100.0 0.0 0.0
VRTX 3 200.0 50.0 0.0
SEG 1 2
SEG 2 3
END
""",
        encoding="utf-8",
    )
    pline = pygocad.read(pl)
    assert isinstance(pline, PLine)
    assert pline.segments.tolist() == [[0, 1], [1, 2]]

    pv = pytest.importorskip("pyvista")
    assert vset.to_pyvista().n_points == 2
    assert pline.to_pyvista().n_cells == 2

    geoh5py = pytest.importorskip("geoh5py")
    g5_p = vset.to_geoh5(tmp_path / "pts.geoh5")
    g5_l = pline.to_geoh5(tmp_path / "line.geoh5")
    with geoh5py.Workspace(g5_p, mode="r") as ws:
        assert ws.objects[0].n_vertices == 2
    with geoh5py.Workspace(g5_l, mode="r") as ws:
        assert ws.objects[0].n_cells == 2


def test_voxet_axis_min_max_scaled_and_cropped(tmp_path: Path):
    """Regression: unit-vector AXIS_U/V/W scaled by AXIS_MIN/AXIS_MAX (e.g. degree grids) and non-zero AXIS_MIN."""
    # Case 1: unit-vector axes with AXIS_MAX giving 0.5, 0.5, 0.05 spacing and last X node at 165.0
    nx, ny, nz = 131, 5, 3
    vals = np.linspace(1.0, 10.0, nx * ny * nz, dtype=">f4")
    (tmp_path / "scaled_prop").write_bytes(vals.tobytes())  # raw binary WITHOUT @@ and WITHOUT PROP_FORMAT

    vo = tmp_path / "scaled.vo"
    vo.write_text(
        f"""GOCAD Voxet 1
HEADER {{
name:ScaledDegreeVoxet
}}
AXIS_O 100.0 -45.0 0.0
AXIS_U 1.0 0.0 0.0
AXIS_V 0.0 1.0 0.0
AXIS_W 0.0 0.0 1.0
AXIS_MIN 0.0 0.0 0.0
AXIS_MAX 65.0 2.0 0.1
AXIS_N {nx} {ny} {nz}
PROPERTY 1 "velocity"
PROP_FILE 1 scaled_prop
PROP_ESIZE 1 4
PROP_ETYPE 1 IEEE
END
""",
        encoding="utf-8",
    )

    vox = pygocad.read(vo)
    assert vox.origin.tolist() == pytest.approx([100.0, -45.0, 0.0])
    assert vox.spacing == pytest.approx((0.5, 0.5, 0.05))
    last_x = float(vox.origin[0] + (nx - 1) * vox.du_vec[0])
    assert last_x == pytest.approx(165.0)
    arr = vox.read_property("velocity")
    assert arr.shape == (nx, ny, nz)
    assert arr[0, 0, 0] == pytest.approx(1.0)
    assert arr[-1, -1, -1] == pytest.approx(10.0)

    xr = pytest.importorskip("xarray")
    ds = vox.to_xarray()
    assert float(ds.coords["x"][0]) == pytest.approx(100.0)
    assert float(ds.coords["x"][-1]) == pytest.approx(165.0)
    assert float(ds.coords["z"][-1]) == pytest.approx(0.1)

    pv = pytest.importorskip("pyvista")
    img = vox.to_pyvista()
    assert isinstance(img, pv.ImageData)
    assert img.bounds == pytest.approx((100.0, 165.0, -45.0, -43.0, 0.0, 0.1))

    # Case 2: cropped sub-voxet with non-zero AXIS_MIN
    vo_crop = tmp_path / "cropped.vo"
    (tmp_path / "crop_prop@@").write_bytes(np.ones(2 * 2 * 2, dtype=">f4").tobytes())
    vo_crop.write_text(
        """GOCAD Voxet 1
HEADER {
name:CroppedVoxet
}
AXIS_O 1000.0 2000.0 -500.0
AXIS_U 100.0 0.0 0.0
AXIS_V 0.0 200.0 0.0
AXIS_W 0.0 0.0 50.0
AXIS_MIN 0.25 0.5 0.2
AXIS_MAX 0.75 1.0 0.8
AXIS_N 2 2 2
PROPERTY 1 "flag"
PROP_FILE 1 crop_prop@@
PROP_ESIZE 1 4
END
""",
        encoding="utf-8",
    )
    vc = pygocad.read(vo_crop)
    assert vc.origin.tolist() == pytest.approx([1025.0, 2100.0, -490.0])
    assert vc.spacing == pytest.approx((50.0, 100.0, 30.0))


def test_sgrid_rectilinear_axis_min_max(tmp_path: Path):
    """Regression: rectilinear SGrid must also respect AXIS_MIN and AXIS_MAX."""
    nx, ny, nz = 5, 3, 2
    vals = np.arange(nx * ny * nz, dtype=">f4")
    (tmp_path / "rect_prop@@").write_bytes(vals.tobytes())
    sg = tmp_path / "rect.sg"
    sg.write_text(
        f"""GOCAD SGrid 1
HEADER {{
name:RectSGrid
}}
AXIS_O 100.0 -40.0 0.0
AXIS_U 1.0 0.0 0.0
AXIS_V 0.0 1.0 0.0
AXIS_W 0.0 0.0 1.0
AXIS_MIN 10.0 0.0 0.0
AXIS_MAX 30.0 4.0 0.5
AXIS_N {nx} {ny} {nz}
PROPERTY 1 "vp"
PROP_FILE 1 rect_prop@@
PROP_ESIZE 1 4
END
""",
        encoding="utf-8",
    )
    grid = pygocad.read(sg)
    assert isinstance(grid, SGrid)
    assert grid.origin == pytest.approx((110.0, -40.0, 0.0))
    assert grid.spacing == pytest.approx((5.0, 2.0, 0.5))

    ds = grid.to_xarray()
    assert float(ds.coords["x"][0]) == pytest.approx(110.0)
    assert float(ds.coords["x"][-1]) == pytest.approx(130.0)
    assert float(ds.coords["y"][-1]) == pytest.approx(-36.0)
    assert float(ds.coords["z"][-1]) == pytest.approx(0.5)


def test_property_missing_prop_format_ascii_and_raw_without_at(tmp_path: Path):
    """Missing PROP_FORMAT without @@ must detect ASCII numeric text vs raw binary cleanly."""
    nx, ny, nz = 2, 2, 2
    expected = np.array([1.5, 2.5, 3.5, -999.0, 5.5, 6.5, 7.5, 8.5], dtype=np.float64)

    # 1. ASCII sidecar without @@ and without PROP_FORMAT
    (tmp_path / "ascii_vals.dat").write_text("\n".join(str(x) for x in expected) + "\n", encoding="utf-8")
    # 2. RAW binary sidecar without @@ and without PROP_FORMAT
    (tmp_path / "raw_vals.bin").write_bytes(expected.astype(">f4").tobytes())

    vo = tmp_path / "mixed_fmt.vo"
    vo.write_text(
        f"""GOCAD Voxet 1
HEADER {{
name:MixedFmt
}}
AXIS_O 0 0 0
AXIS_U 10 0 0
AXIS_V 0 10 0
AXIS_W 0 0 10
AXIS_N {nx} {ny} {nz}
PROPERTY 1 "ascii_no_fmt"
PROP_FILE 1 ascii_vals.dat
PROP_NO_DATA_VALUE 1 -999
PROPERTY 2 "raw_no_at_no_fmt"
PROP_FILE 2 raw_vals.bin
PROP_ESIZE 2 4
PROP_ETYPE 2 IEEE
PROP_NO_DATA_VALUE 2 -999
END
""",
        encoding="utf-8",
    )
    vox = pygocad.read(vo)
    a_ascii = vox.read_property("ascii_no_fmt").ravel(order="F")
    a_raw = vox.read_property("raw_no_at_no_fmt").ravel(order="F")
    assert np.isnan(a_ascii[3]) and np.isnan(a_raw[3])
    assert a_ascii[0] == pytest.approx(1.5) and a_ascii[-1] == pytest.approx(8.5)
    assert np.allclose(a_ascii, a_raw, equal_nan=True)


def test_byteorder_auto_detection_and_explicit_override(tmp_path: Path):
    """Auto-detect little-endian and big-endian IEEE floats (Voxet & SGrid POINTS_FILE); ties stay big-endian."""
    nx, ny, nz = 3, 3, 2
    vals = np.linspace(2.1, 3.8, nx * ny * nz, dtype=np.float32)
    vals[0] = -99999.0
    (tmp_path / "le_f4@@").write_bytes(vals.astype("<f4").tobytes())
    (tmp_path / "be_f4@@").write_bytes(vals.astype(">f4").tobytes())
    (tmp_path / "le_f8@@").write_bytes(vals.astype("<f8").tobytes())
    # Integer data: ties stay big-endian by default, explicit '<' overrides
    ints = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], dtype=np.int16)
    (tmp_path / "be_i2@@").write_bytes(ints.astype(">i2").tobytes())
    (tmp_path / "le_i2@@").write_bytes(ints.astype("<i2").tobytes())

    vo = tmp_path / "endian.vo"
    vo.write_text(
        f"""GOCAD Voxet 1
HEADER {{
name:EndianTest
}}
AXIS_O 0 0 0
AXIS_U 20 0 0
AXIS_V 0 20 0
AXIS_W 0 0 10
AXIS_N {nx} {ny} {nz}
PROPERTY 1 "le_float32"
PROP_FILE 1 le_f4@@
PROP_ESIZE 1 4
PROP_ETYPE 1 IEEE
PROP_NO_DATA_VALUE 1 -99999
PROPERTY 2 "be_float32"
PROP_FILE 2 be_f4@@
PROP_ESIZE 2 4
PROP_ETYPE 2 IEEE
PROP_NO_DATA_VALUE 2 -99999
PROPERTY 3 "le_float64"
PROP_FILE 3 le_f8@@
PROP_ESIZE 3 8
PROP_ETYPE 3 IEEE
PROP_NO_DATA_VALUE 3 -99999
PROPERTY 4 "be_int16"
PROP_FILE 4 be_i2@@
PROP_ESIZE 4 2
PROP_ETYPE 4 IEEE
PROPERTY 5 "le_int16"
PROP_FILE 5 le_i2@@
PROP_ESIZE 5 2
PROP_ETYPE 5 IEEE
END
""",
        encoding="utf-8",
    )
    vox = pygocad.read(vo)  # default byteorder="auto"
    le4 = vox.read_property("le_float32").ravel(order="F")
    be4 = vox.read_property("be_float32").ravel(order="F")
    le8 = vox.read_property("le_float64").ravel(order="F")
    assert np.isnan(le4[0]) and np.isnan(be4[0]) and np.isnan(le8[0])
    assert np.allclose(le4[1:], vals[1:], rtol=1e-5)
    assert np.allclose(be4[1:], vals[1:], rtol=1e-5)
    assert np.allclose(le8[1:], vals[1:], rtol=1e-5)
    # Integer tie defaults to big-endian; explicit '<' reads little-endian int16
    assert vox.read_property("be_int16").ravel(order="F").tolist() == ints.tolist()
    vox_le = pygocad.read(vo, byteorder="<")
    assert vox_le.read_property("le_int16").ravel(order="F").tolist() == ints.tolist()

    # Curvilinear SGrid with little-endian POINTS_FILE
    xs = np.array([500000.0, 500100.0])
    ys = np.array([6500000.0, 6500100.0])
    zs = np.array([-200.0, -100.0])
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).astype("<f4")
    (tmp_path / "le_pts@@").write_bytes(pts.ravel(order="F").tobytes())
    sg = tmp_path / "curv_le.sg"
    sg.write_text(
        """GOCAD SGrid 1
HEADER {
name:CurvLE
}
AXIS_N 2 2 2
POINTS_FILE le_pts@@
END
""",
        encoding="utf-8",
    )
    sg_obj = pygocad.read(sg)
    pts_read = sg_obj.read_points()
    assert pts_read.shape == (2, 2, 2, 3)
    assert np.allclose(pts_read, pts.astype(np.float64), rtol=1e-5)
