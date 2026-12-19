# `pygocad` — Unified Pure-Python GOCAD Reader & Open-Format Converter

[![CI](https://github.com/RichardScottOZ/pygocad/actions/workflows/ci.yml/badge.svg)](https://github.com/RichardScottOZ/pygocad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`pygocad` unifies and modernizes [`GOCAD_TS-Surface-Reader`](https://github.com/RichardScottOZ/GOCAD_TS-Surface-Reader) and [`GOCAD_SG_Grid_Reader`](https://github.com/RichardScottOZ/GOCAD_SG_Grid_Reader) into a single pure-Python package covering the core GOCAD geological modeling formats, exporting cleanly to **PyVista** (`PolyData`, `ImageData`, `StructuredGrid`), **VTK**, **`xarray` / NetCDF / Zarr**, and **GeoH5 (`.geoh5`)**.

Companion to [`pylfread`](https://github.com/RichardScottOZ/pylfread) (Leapfrog) and [`pygdb`](https://github.com/jcapriot/pygdb) (Geosoft GDB).

---

## Supported GOCAD Formats

| Extension | Class | Supported Features | Export Targets |
| :--- | :--- | :--- | :--- |
| **`.ts`** | `TSurf` | `VRTX`, `PVRTX` (per-vertex properties), `ATOM`/`PATOM` aliases, `TRGL`, `TFACE`, CRS & RGB header | PyVista `PolyData`, VTK `.vtp`, GeoH5 `Surface` |
| **`.vo`** | `Voxet` | 2D & 3D regular and rotated grids (`AXIS_O/U/V/W/N`), big-endian `@@` binary sidecars (`float32`/`float64`/`int16`/`int32`/`uint8`), `PROP_NO_DATA_VALUE` masking | PyVista `ImageData`/`StructuredGrid`, `xarray` / NetCDF / Zarr, GeoH5 `BlockModel` / `Grid2D` |
| **`.sg`** | `SGrid` | Curvilinear binary `POINTS_FILE` grids and rectilinear `AXIS_*` grids; binary `@@` & ASCII property sidecars | PyVista `StructuredGrid`/`ImageData`, `xarray` / NetCDF / Zarr, GeoH5 `BlockModel` / `Points` |
| **`.vs`** | `VSet` | 3D point clouds (`VRTX`/`PVRTX` + properties) | PyVista `PolyData`, VTK `.vtp`, GeoH5 `Points` |
| **`.pl`** | `PLine` | 3D polylines (`VRTX`/`PVRTX`/`SEG`) | PyVista `PolyData`, VTK `.vtp`, GeoH5 `Curve` |

---

## Installation

```bash
pip install -e ".[all,dev]"
```

Core parsing requires only `numpy>=1.24`. Optional extras: `[pyvista]`, `[geoh5]`, `[xarray]`, `[all]`.

---

## Quickstart

```python
import pygocad

# Auto-detect by extension (.ts, .vo, .sg, .vs, .pl)
surf = pygocad.read("F1_Youanmi_Shear_Zone.ts")
mesh = surf.to_pyvista()
surf.to_geoh5("youanmi.geoh5")

# 3D GOCAD Voxet -> PyVista ImageData, xarray / NetCDF / Zarr, and GeoH5 BlockModel
vox = pygocad.read("3D_geology.vo")
print(vox.info())
ds = vox.to_xarray()
ds.to_netcdf("3D_geology.nc")
vox.to_geoh5("3D_geology.geoh5")

# Curvilinear or rectilinear SGrid (modern pv.StructuredGrid / pv.ImageData)
sg = pygocad.read("stratigraphic_model.sg")
grid = sg.to_pyvista()
```

### Backwards-Compatible Helpers
Drop-in functions from `GOCAD_TS-Surface-Reader` and `GOCAD_SG_Grid_Reader` are preserved at top level:
```python
from pygocad import read_gocad_ts, check_gocad_ts, GocadSGReader, read_sg_grid
```

### CLI
```bash
pygocad info 3D_geology.vo
pygocad convert 3D_geology.vo --to netcdf --out 3D_geology.nc
pygocad convert F1_Youanmi_Shear_Zone.ts --to geoh5 --out youanmi.geoh5
```
