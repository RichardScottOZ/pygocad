"""Optional integration tests against real GSWA Sandstone 3D and GNS Pukekohe GOCAD datasets.

Set the ``PYGOCAD_TEST_DATA`` environment variable to the directory containing unpacked
``sandstone_gocad/`` and/or ``gns_pukekohe_gocad/`` folders to enable these tests.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import pygocad

_DATA_DIR = os.environ.get("PYGOCAD_TEST_DATA")
SAMPLE_ROOT = Path(_DATA_DIR) if _DATA_DIR else None


def test_optional_sandstone_gocad_ts_vo_vs(tmp_path: Path):
    if SAMPLE_ROOT is None:
        pytest.skip("Set PYGOCAD_TEST_DATA to run optional real-file integration tests")
    root = SAMPLE_ROOT / "sandstone_gocad"
    if not root.exists():
        pytest.skip("Optional GSWA Sandstone GOCAD dataset not present under PYGOCAD_TEST_DATA")

    # 1. All 45 .ts surfaces parse cleanly (including ATOM/PATOM aliases!)
    ts_files = sorted(root.rglob("*.ts"))
    assert len(ts_files) == 45
    for tf in ts_files:
        surf = pygocad.read(tf)
        assert surf.vertices.ndim == 2 and surf.vertices.shape[1] == 3
        assert surf.triangles.ndim == 2 and surf.triangles.shape[1] == 3
        assert int(surf.triangles.min()) >= 0
        assert int(surf.triangles.max()) < len(surf.vertices)

    # 2. 3D Voxet (3D_geology.vo: 103x175x103, float32 + int16 properties)
    vo_path = next(root.rglob("3D_geology.vo"))
    vox = pygocad.read(vo_path)
    assert vox.shape == (103, 175, 103)
    assert {"Lithology", "VPmg_density", "VPmg_susceptibility"}.issubset(set(vox.property_names))
    dens = vox.read_property("VPmg_density")
    assert dens.shape == (103, 175, 103)
    assert np.isfinite(dens).sum() > 1_000_000

    # 3. 2D Geophysical Voxets (Sandstone_grav_boug_grid.vo & Sandstone_TMI_grid.vo)
    grav = pygocad.read(next(root.rglob("Sandstone_grav_boug_grid.vo")))
    assert grav.shape == (117, 199, 1)
    xr = pytest.importorskip("xarray")
    ds_g = grav.to_xarray()
    assert ds_g["grav"].shape == (199, 117)

    # 4. 3D VSet point clouds
    vs_files = sorted(root.rglob("*.vs"))
    assert len(vs_files) == 3
    for vf in vs_files:
        vset = pygocad.read(vf)
        assert len(vset.points) > 0


def test_optional_pukekohe_gocad_ts():
    if SAMPLE_ROOT is None:
        pytest.skip("Set PYGOCAD_TEST_DATA to run optional real-file integration tests")
    root = SAMPLE_ROOT / "gns_pukekohe_gocad"
    if not root.exists():
        pytest.skip("Optional GNS Pukekohe GOCAD dataset not present under PYGOCAD_TEST_DATA")
    ts_files = sorted(root.rglob("*.ts"))
    assert len(ts_files) > 0
    for tf in ts_files:
        surf = pygocad.read(tf)
        assert len(surf.vertices) > 0 and len(surf.triangles) > 0
