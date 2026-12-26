"""GOCAD SGrid (.sg) stratigraphic/structured grid reader (ASCII, binary curvilinear & rectilinear)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pygocad._header import (
    compute_gocad_axis_geometry,
    detect_float_byteorder,
    native_array,
    parse_gocad_common_header,
    read_gocad_binary_property,
    require_geoh5py,
    require_pyvista,
    require_xarray,
)


class SGrid:
    """Unified reader for GOCAD SGrid (.sg) files.

    Supports:
    - Curvilinear SGrids with binary ``POINTS_FILE`` (IEEE float32/float64 XYZ triples) -> ``pyvista.StructuredGrid``
    - Rectilinear SGrids with ``AXIS_O / U / V / W / MIN / MAX / N`` -> ``pyvista.ImageData`` / ``StructuredGrid`` & ``xarray.Dataset``
    - Both binary (``@@``/RAW) and ASCII property sidecars, with ``PROP_ESIZE``/``PROP_ETYPE``/``NO_DATA_VALUE`` & byte-order handling.
    """

    def __init__(self, path: str | Path, byteorder: str = "auto"):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GOCAD SG file not found: {self.path}")

        self.byteorder = byteorder
        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        meta = parse_gocad_common_header(lines)

        self.name: str = meta["name"] or self.path.stem
        self.header: dict[str, str] = meta["header"]
        self.crs: dict[str, Any] = meta["crs"]
        self.axis: dict[str, Any] = meta["axis"]
        self.properties: dict[str, dict[str, Any]] = meta["properties"]
        self.points_file: str | None = meta["points_file"]
        self.points_offset: int = meta["points_offset"]
        self.flags_file: str | None = meta["flags_file"]

        self.dimensions: tuple[int, int, int] | None = self.axis.get("N")
        self.origin: tuple[float, float, float] | None = None
        self.spacing: tuple[float, float, float] | None = None
        self.du_vec: np.ndarray | None = None
        self.dv_vec: np.ndarray | None = None
        self.dw_vec: np.ndarray | None = None
        self.axis_min: np.ndarray | None = None
        self.axis_max: np.ndarray | None = None
        self.is_axis_aligned: bool = True

        if "U" in self.axis and self.dimensions is not None:
            geom = compute_gocad_axis_geometry(self.axis)
            self.origin = tuple(float(x) for x in geom["origin"])
            self.du_vec = geom["du_vec"]
            self.dv_vec = geom["dv_vec"]
            self.dw_vec = geom["dw_vec"]
            self.axis_min = geom["axis_min"]
            self.axis_max = geom["axis_max"]
            self.spacing = geom["spacing"]
            self.is_axis_aligned = geom["is_axis_aligned"]
        elif "O" in self.axis:
            self.origin = tuple(float(x) for x in self.axis["O"])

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

    def read_points(self) -> np.ndarray | None:
        """Read curvilinear XYZ node coordinates from POINTS_FILE as shape (nx, ny, nz, 3)."""
        if not self.points_file:
            return None
        ppath = self.path.parent / self.points_file
        if not ppath.exists():
            raise FileNotFoundError(f"SGrid POINTS_FILE not found: {ppath}")
        if self.dimensions is None:
            raise ValueError(f"{self.path.name}: AXIS_N is required to reshape POINTS_FILE")
        nx, ny, nz = self.dimensions
        n_pts = nx * ny * nz
        raw = ppath.read_bytes()
        payload = len(raw) - self.points_offset
        esize = 8 if payload == n_pts * 3 * 8 else 4
        bo = (
            detect_float_byteorder(raw, offset=self.points_offset, esize=esize, count=n_pts * 3)
            if self.byteorder == "auto"
            else self.byteorder
        )
        dt = np.dtype(f"{bo}f{esize}")
        arr = np.frombuffer(raw, dtype=dt, count=n_pts * 3, offset=self.points_offset).astype(np.float64)
        return arr.reshape((nx, ny, nz, 3), order="F")

    def read_property(self, name_or_id: str, mask_nodata: bool = True) -> np.ndarray:
        """Read a property array (1D flat in Fortran order, or reshaped if dimensions match)."""
        pid = self._resolve_prop_id(name_or_id)
        pinfo = self.properties[pid]
        if not pinfo.get("file"):
            raise ValueError(f"Property {pinfo['name']!r} has no PROP_FILE")
        fpath = self.path.parent / pinfo["file"]
        expected = int(np.prod(self.dimensions)) if self.dimensions else None
        return read_gocad_binary_property(
            fpath, pinfo, expected_count=expected, byteorder=self.byteorder, mask_nodata=mask_nodata
        )

    def read_all_properties(self, mask_nodata: bool = True) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for pinfo in self.properties.values():
            if pinfo.get("file") and (self.path.parent / pinfo["file"]).exists():
                out[pinfo["name"]] = self.read_property(pinfo["id"], mask_nodata=mask_nodata)
        return out

    def to_pyvista(self, properties_to_load: list[str] | None = None, mask_nodata: bool = True):
        """Convert SGrid to modern pyvista.StructuredGrid (if POINTS_FILE) or pyvista.ImageData."""
        pv = require_pyvista()
        if self.dimensions is None:
            raise ValueError("Grid dimensions (AXIS_N) not defined")
        nx, ny, nz = self.dimensions

        if self.points_file and (self.path.parent / self.points_file).exists():
            pts = self.read_points()
            grid = pv.StructuredGrid(pts[..., 0], pts[..., 1], pts[..., 2])
        elif self.du_vec is not None and not self.is_axis_aligned:
            ii, jj, kk = np.meshgrid(
                np.arange(nx, dtype=np.float64),
                np.arange(ny, dtype=np.float64),
                np.arange(nz, dtype=np.float64),
                indexing="ij",
            )
            orig = np.asarray(self.origin or (0.0, 0.0, 0.0), dtype=np.float64)
            pts = (
                orig[None, None, None, :]
                + ii[..., None] * self.du_vec[None, None, None, :]
                + jj[..., None] * self.dv_vec[None, None, None, :]
                + kk[..., None] * self.dw_vec[None, None, None, :]
            )
            grid = pv.StructuredGrid(pts[..., 0], pts[..., 1], pts[..., 2])
        else:
            dx, dy, dz = self.spacing or (1.0, 1.0, 1.0)
            grid = pv.ImageData(
                dimensions=(nx, ny, nz),
                spacing=(dx if nx > 1 else 1.0, dy if ny > 1 else 1.0, dz if nz > 1 else 1.0),
                origin=self.origin or (0.0, 0.0, 0.0),
            )

        prop_ids = list(self.properties.keys()) if properties_to_load is None else [
            self._resolve_prop_id(p) for p in properties_to_load
        ]
        n_pts = nx * ny * nz
        n_cells = max(nx - 1, 1) * max(ny - 1, 1) * max(nz - 1, 1)
        for pid in prop_ids:
            pinfo = self.properties[pid]
            if not pinfo.get("file") or not (self.path.parent / pinfo["file"]).exists():
                continue
            data = self.read_property(pid, mask_nodata=mask_nodata)
            pname = pinfo["name"]
            if len(data) == n_pts:
                grid.point_data[pname] = native_array(data)
            elif len(data) == n_cells:
                grid.cell_data[pname] = native_array(data)
        return grid

    def to_xarray(self, properties: list[str] | None = None, mask_nodata: bool = True):
        """Convert rectilinear SGrid into an xarray.Dataset with (z, y, x) coordinates."""
        xr = require_xarray()
        if self.dimensions is None:
            raise ValueError("Grid dimensions (AXIS_N) not defined")
        nx, ny, nz = self.dimensions
        ox, oy, oz = self.origin or (0.0, 0.0, 0.0)
        if self.du_vec is not None and self.dv_vec is not None and self.dw_vec is not None:
            xs = ox + np.arange(nx, dtype=np.float64) * self.du_vec[0]
            ys = oy + np.arange(ny, dtype=np.float64) * self.dv_vec[1]
            zs = oz + np.arange(nz, dtype=np.float64) * self.dw_vec[2]
        else:
            dx, dy, dz = self.spacing or (1.0, 1.0, 1.0)
            xs = ox + np.arange(nx, dtype=np.float64) * dx
            ys = oy + np.arange(ny, dtype=np.float64) * dy
            zs = oz + np.arange(nz, dtype=np.float64) * dz

        prop_ids = list(self.properties.keys()) if properties is None else [self._resolve_prop_id(p) for p in properties]
        data_vars = {}
        for pid in prop_ids:
            pinfo = self.properties[pid]
            if not pinfo.get("file") or not (self.path.parent / pinfo["file"]).exists():
                continue
            arr = self.read_property(pid, mask_nodata=mask_nodata)
            if len(arr) == nx * ny * nz:
                cube = arr.reshape((nx, ny, nz), order="F").transpose(2, 1, 0).copy()
                data_vars[pinfo["name"]] = (("z", "y", "x"), cube)
        return xr.Dataset(
            data_vars=data_vars,
            coords={"z": ("z", zs), "y": ("y", ys), "x": ("x", xs)},
            attrs={"name": self.name, "source_format": "GOCAD SGrid"},
        )

    def to_geoh5(self, out_geoh5: str | Path, properties: list[str] | None = None) -> Path:
        """Export rectilinear SGrid to GeoH5 BlockModel (or curvilinear SGrid nodes to Points)."""
        Workspace, _, _, Points, BlockModel, _ = require_geoh5py()
        out = Path(out_geoh5)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()

        if self.dimensions is None:
            raise ValueError("Grid dimensions (AXIS_N) not defined")
        nx, ny, nz = self.dimensions
        prop_ids = list(self.properties.keys()) if properties is None else [self._resolve_prop_id(p) for p in properties]

        with Workspace.create(out) as ws:
            if self.points_file and (self.path.parent / self.points_file).exists():
                pts_arr = self.read_points().reshape((-1, 3), order="F")
                ent = Points.create(ws, name=self.name, vertices=pts_arr)
                payload = {}
                for pid in prop_ids:
                    arr = self.read_property(pid)
                    if len(arr) == len(pts_arr):
                        payload[self.properties[pid]["name"]] = {"association": "VERTEX", "values": arr.astype(np.float32)}
                if payload:
                    ent.add_data(payload)
            else:
                ox, oy, oz = self.origin or (0.0, 0.0, 0.0)
                dx, dy, dz = self.spacing or (1.0, 1.0, 1.0)
                bm = BlockModel.create(
                    ws,
                    name=self.name,
                    origin=[ox - dx / 2.0, oy - dy / 2.0, oz - dz / 2.0],
                    u_cell_delimiters=np.arange(nx + 1, dtype=np.float64) * dx,
                    v_cell_delimiters=np.arange(ny + 1, dtype=np.float64) * dy,
                    z_cell_delimiters=np.arange(nz + 1, dtype=np.float64) * dz,
                )
                payload = {}
                for pid in prop_ids:
                    arr = self.read_property(pid)
                    if len(arr) == nx * ny * nz:
                        vals = arr.reshape((nx, ny, nz), order="F").transpose(1, 0, 2).ravel(order="C")
                        payload[self.properties[pid]["name"]] = {"association": "CELL", "values": vals.astype(np.float32)}
                if payload:
                    bm.add_data(payload)
        return out

    def info(self) -> str:
        kind = "Curvilinear (POINTS_FILE)" if self.points_file else "Rectilinear (AXIS)"
        return "\n".join(
            [
                f"GOCAD SGrid: {self.name} ({self.path.name}) [{kind}]",
                f"  Dimensions : {self.dimensions}",
                f"  Origin     : {self.origin}",
                f"  Spacing    : {self.spacing}",
                f"  Properties : {self.property_names}",
            ]
        )


# Backwards-compatible aliases matching GOCAD_SG_Grid_Reader
GocadSGReader = SGrid


def read_sg_grid(
    sg_file: str | Path,
    properties: list[str] | None = None,
    return_pyvista: bool = True,
    byteorder: str = "auto",
):
    """Backwards-compatible convenience function matching GOCAD_SG_Grid_Reader."""
    reader = SGrid(sg_file, byteorder=byteorder)
    return reader.to_pyvista(properties_to_load=properties) if return_pyvista else reader
