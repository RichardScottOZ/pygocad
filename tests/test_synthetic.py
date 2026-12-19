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
