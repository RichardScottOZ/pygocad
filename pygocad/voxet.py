"""GOCAD Voxet (.vo) 2D & 3D regular/rotated voxel grid reader and converters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pygocad._header import (
    compute_gocad_axis_geometry,
    native_array,
    parse_gocad_common_header,
    read_gocad_binary_property,
    require_geoh5py,
    require_pyvista,
    require_xarray,
)


class Voxet:
    """Reader for GOCAD Voxet (.vo) 2D and 3D regular/rotated grids."""

    def __init__(self, path: str | Path, byteorder: str = "auto"):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GOCAD Voxet file not found: {self.path}")

        self.byteorder = byteorder
        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        meta = parse_gocad_common_header(lines)

        self.name: str = meta["name"] or self.path.stem
        self.header: dict[str, str] = meta["header"]
        self.crs: dict[str, Any] = meta["crs"]
        self.axis: dict[str, Any] = meta["axis"]
        self.properties: dict[str, dict[str, Any]] = meta["properties"]

        if "N" not in self.axis:
            raise ValueError(f"{self.path.name}: missing AXIS_N")
        self.shape: tuple[int, int, int] = self.axis["N"]  # (nx, ny, nz)
        geom = compute_gocad_axis_geometry(self.axis)
        self.origin: np.ndarray = geom["origin"]
        self.u_vec: np.ndarray = geom["u_vec"]
        self.v_vec: np.ndarray = geom["v_vec"]
        self.w_vec: np.ndarray = geom["w_vec"]
        self.axis_min: np.ndarray = geom["axis_min"]
        self.axis_max: np.ndarray = geom["axis_max"]
        self.du_vec: np.ndarray = geom["du_vec"]
        self.dv_vec: np.ndarray = geom["dv_vec"]
        self.dw_vec: np.ndarray = geom["dw_vec"]
        self.spacing: tuple[float, float, float] = geom["spacing"]
        self.is_axis_aligned: bool = geom["is_axis_aligned"]
        self._prop_by_name: dict[str, str] = {p["name"]: pid for pid, p in self.properties.items()}

    @property
    def property_names(self) -> list[str]:
        return [p["name"] for p in self.properties.values()]

    def _resolve_prop_id(self, name_or_id: str) -> str:
        if name_or_id in self.properties:
            return name_or_id
        if name_or_id in self._prop_by_name:
            return self._prop_by_name[name_or_id]
        raise KeyError(f"Property {name_or_id!r} not found. Available: {self.property_names}")

    def read_property(self, name_or_id: str, mask_nodata: bool = True) -> np.ndarray:
        """Read a single property reshaped to (nx, ny, nz) in Fortran order."""
        pid = self._resolve_prop_id(name_or_id)
        pinfo = self.properties[pid]
        if not pinfo.get("file"):
            raise ValueError(f"Property {pinfo['name']!r} has no PROP_FILE")
        fpath = self.path.parent / pinfo["file"]
        expected = int(np.prod(self.shape))
        flat = read_gocad_binary_property(
            fpath, pinfo, expected_count=expected, byteorder=self.byteorder, mask_nodata=mask_nodata
        )
        return flat.reshape(self.shape, order="F")

    def read_all_properties(self, mask_nodata: bool = True) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for pinfo in self.properties.values():
            if pinfo.get("file") and (self.path.parent / pinfo["file"]).exists():
                out[pinfo["name"]] = self.read_property(pinfo["id"], mask_nodata=mask_nodata)
        return out

    def to_pyvista(self, properties: list[str] | None = None, mask_nodata: bool = True):
        """Convert Voxet to modern pyvista.ImageData (or StructuredGrid if rotated/non-orthogonal)."""
        pv = require_pyvista()
        nx, ny, nz = self.shape
        prop_names = self.property_names if properties is None else properties

        if self.is_axis_aligned:
            dx, dy, dz = self.spacing
            grid = pv.ImageData(
                dimensions=(nx, ny, nz),
                spacing=(dx if nx > 1 else 1.0, dy if ny > 1 else 1.0, dz if nz > 1 else 1.0),
                origin=tuple(float(v) for v in self.origin),
            )
        else:
            ii, jj, kk = np.meshgrid(
                np.arange(nx, dtype=np.float64),
                np.arange(ny, dtype=np.float64),
                np.arange(nz, dtype=np.float64),
                indexing="ij",
            )
            pts = (
                self.origin[None, None, None, :]
                + ii[..., None] * self.du_vec[None, None, None, :]
                + jj[..., None] * self.dv_vec[None, None, None, :]
                + kk[..., None] * self.dw_vec[None, None, None, :]
            )
            grid = pv.StructuredGrid(pts[..., 0], pts[..., 1], pts[..., 2])

        for pname in prop_names:
            arr = self.read_property(pname, mask_nodata=mask_nodata)
            grid.point_data[pname] = native_array(arr.ravel(order="F"))
        return grid

    def to_xarray(self, properties: list[str] | None = None, mask_nodata: bool = True):
        """Convert axis-aligned Voxet to an xarray.Dataset with (z, y, x) or (y, x) coordinates."""
        xr = require_xarray()
        nx, ny, nz = self.shape
        prop_names = self.property_names if properties is None else properties
        xs = self.origin[0] + np.arange(nx, dtype=np.float64) * self.du_vec[0]
        ys = self.origin[1] + np.arange(ny, dtype=np.float64) * self.dv_vec[1]
        zs = self.origin[2] + np.arange(nz, dtype=np.float64) * self.dw_vec[2]

        data_vars = {}
        for pname in prop_names:
            arr = self.read_property(pname, mask_nodata=mask_nodata)
            if nz == 1:
                data_vars[pname] = (("y", "x"), arr[:, :, 0].T.copy())
            else:
                data_vars[pname] = (("z", "y", "x"), arr.transpose(2, 1, 0).copy())

        coords = {"y": ("y", ys), "x": ("x", xs)} if nz == 1 else {"z": ("z", zs), "y": ("y", ys), "x": ("x", xs)}
        return xr.Dataset(
            data_vars=data_vars,
            coords=coords,
            attrs={"name": self.name, "source_format": "GOCAD Voxet", "spacing": list(self.spacing)},
        )

    def to_netcdf(self, out_nc: str | Path, properties: list[str] | None = None) -> Path:
        out = Path(out_nc)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_xarray(properties=properties).to_netcdf(out)
        return out

    def to_zarr(self, out_zarr: str | Path, properties: list[str] | None = None, mode: str = "w") -> Path:
        out = Path(out_zarr)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_xarray(properties=properties).to_zarr(out, mode=mode)
        return out

    def to_geoh5(self, out_geoh5: str | Path, properties: list[str] | None = None) -> Path:
        """Export Voxet into a Geoscience ANALYST .geoh5 BlockModel (3D) or Grid2D (2D)."""
        Workspace, _, _, _, BlockModel, Grid2D = require_geoh5py()
        out = Path(out_geoh5)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()

        nx, ny, nz = self.shape
        dx, dy, dz = self.spacing
        prop_names = self.property_names if properties is None else properties

        with Workspace.create(out) as ws:
            if nz == 1:
                ent = Grid2D.create(
                    ws,
                    name=self.name,
                    origin=[float(self.origin[0] - dx / 2.0), float(self.origin[1] - dy / 2.0), float(self.origin[2])],
                    u_count=nx,
                    v_count=ny,
                    u_cell_size=dx,
                    v_cell_size=dy,
                )
                payload = {
                    pn: {"association": "CELL", "values": self.read_property(pn)[:, :, 0].T.ravel(order="C").astype(np.float32)}
                    for pn in prop_names
                }
                if payload:
                    ent.add_data(payload)
            else:
                bm = BlockModel.create(
                    ws,
                    name=self.name,
                    origin=[
                        float(self.origin[0] - dx / 2.0),
                        float(self.origin[1] - dy / 2.0),
                        float(self.origin[2] - dz / 2.0),
                    ],
                    u_cell_delimiters=np.arange(nx + 1, dtype=np.float64) * dx,
                    v_cell_delimiters=np.arange(ny + 1, dtype=np.float64) * dy,
                    z_cell_delimiters=np.arange(nz + 1, dtype=np.float64) * dz,
                )
                payload = {
                    pn: {
                        "association": "CELL",
                        "values": self.read_property(pn).transpose(1, 0, 2).ravel(order="C").astype(np.float32),
                    }
                    for pn in prop_names
                }
                if payload:
                    bm.add_data(payload)
        return out

    def info(self) -> str:
        return "\n".join(
            [
                f"GOCAD Voxet: {self.name} ({self.path.name})",
                f"  Shape      : {self.shape[0]} x {self.shape[1]} x {self.shape[2]} ({int(np.prod(self.shape)):,} cells)",
                f"  Origin     : {self.origin.tolist()}",
                f"  Spacing    : {self.spacing}",
                f"  Properties : {self.property_names}",
            ]
        )
