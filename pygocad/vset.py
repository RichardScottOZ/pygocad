"""GOCAD VSet (.vs) 3D point cloud and PLine (.pl) 3D polyline readers and converters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pygocad._header import native_array, parse_gocad_common_header, require_geoh5py, require_pyvista


def _parse_vertices_and_props(lines: list[str], prop_names: list[str], ndvs: list[float | None]):
    verts: list[tuple[float, float, float]] = []
    id_map: dict[int, int] = {}
    prop_cols: list[list[float]] = [[] for _ in prop_names]

    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        kw = parts[0]
        if kw in ("VRTX", "PVRTX") and len(parts) >= 5:
            vid = int(parts[1])
            id_map[vid] = len(verts)
            verts.append((float(parts[2]), float(parts[3]), float(parts[4])))
            for p_i in range(len(prop_names)):
                val_idx = 5 + p_i
                v = float(parts[val_idx]) if val_idx < len(parts) else float("nan")
                ndv = ndvs[p_i] if p_i < len(ndvs) else None
                if ndv is not None and abs(v - ndv) < 1e-4:
                    v = float("nan")
                prop_cols[p_i].append(v)
        elif kw in ("ATOM", "PATOM") and len(parts) >= 3:
            new_id, ref_id = int(parts[1]), int(parts[2])
            if ref_id in id_map:
                id_map[new_id] = id_map[ref_id]

    pts = np.asarray(verts, dtype=np.float64) if verts else np.empty((0, 3), dtype=np.float64)
    pdata = {
        pname: np.asarray(col, dtype=np.float64)
        for pname, col in zip(prop_names, prop_cols)
        if len(col) == len(verts)
    }
    return pts, id_map, pdata


class VSet:
    """Reader for GOCAD VSet (.vs) 3D point clouds (VRTX / PVRTX with properties)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GOCAD VSet file not found: {self.path}")
        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        meta = parse_gocad_common_header(lines)
        self.name: str = meta["name"] or self.path.stem
        self.header: dict[str, str] = meta["header"]
        self.crs: dict[str, Any] = meta["crs"]
        self.points, _, self.point_data = _parse_vertices_and_props(
            lines, meta["property_names"], meta["no_data_values"]
        )
        if len(self.points) == 0:
            raise ValueError(f"No vertices found in {self.path}")

    def to_pyvista(self):
        pv = require_pyvista()
        cloud = pv.PolyData(native_array(self.points))
        for k, v in self.point_data.items():
            cloud.point_data[k] = native_array(v)
        return cloud

    def to_vtk(self, out_vtp: str | Path) -> Path:
        out = Path(out_vtp)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_pyvista().save(str(out))
        return out

    def to_geoh5(self, out_geoh5: str | Path) -> Path:
        Workspace, _, _, Points, _, _ = require_geoh5py()
        out = Path(out_geoh5)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        with Workspace.create(out) as ws:
            ent = Points.create(ws, name=self.name, vertices=self.points)
            if self.point_data:
                ent.add_data(
                    {k: {"association": "VERTEX", "values": v.astype(np.float32)} for k, v in self.point_data.items()}
                )
        return out

    def info(self) -> str:
        return "\n".join(
            [
                f"GOCAD VSet: {self.name} ({self.path.name})",
                f"  Points    : {len(self.points):,}",
                f"  Properties: {list(self.point_data.keys())}",
            ]
        )


class PLine:
    """Reader for GOCAD PLine (.pl) 3D polylines (VRTX / PVRTX / SEG)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GOCAD PLine file not found: {self.path}")
        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        meta = parse_gocad_common_header(lines)
        self.name: str = meta["name"] or self.path.stem
        self.header: dict[str, str] = meta["header"]
        self.crs: dict[str, Any] = meta["crs"]
        self.vertices, id_map, self.point_data = _parse_vertices_and_props(
            lines, meta["property_names"], meta["no_data_values"]
        )
        segs: list[tuple[int, int]] = []
        for raw in lines:
            s = raw.strip()
            if s.startswith("SEG "):
                parts = s.split()
                if len(parts) >= 3:
                    a, b = int(parts[1]), int(parts[2])
                    if a in id_map and b in id_map:
                        segs.append((id_map[a], id_map[b]))
        self.segments: np.ndarray = np.asarray(segs, dtype=np.int32) if segs else np.empty((0, 2), dtype=np.int32)
        if len(self.vertices) == 0:
            raise ValueError(f"No vertices found in {self.path}")

    def to_pyvista(self):
        pv = require_pyvista()
        n = len(self.segments)
        vtk_lines = np.hstack([np.full((n, 1), 2, dtype=np.int32), self.segments]).ravel() if n else None
        mesh = pv.PolyData(native_array(self.vertices), lines=vtk_lines)
        for k, v in self.point_data.items():
            mesh.point_data[k] = native_array(v)
        return mesh

    def to_vtk(self, out_vtp: str | Path) -> Path:
        out = Path(out_vtp)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_pyvista().save(str(out))
        return out

    def to_geoh5(self, out_geoh5: str | Path) -> Path:
        Workspace, _, Curve, _, _, _ = require_geoh5py()
        out = Path(out_geoh5)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        with Workspace.create(out) as ws:
            ent = Curve.create(
                ws,
                name=self.name,
                vertices=self.vertices,
                cells=self.segments.astype(np.uint32),
            )
            if self.point_data:
                ent.add_data(
                    {k: {"association": "VERTEX", "values": v.astype(np.float32)} for k, v in self.point_data.items()}
                )
        return out

    def info(self) -> str:
        return "\n".join(
            [
                f"GOCAD PLine: {self.name} ({self.path.name})",
                f"  Vertices  : {len(self.vertices):,}",
                f"  Segments  : {len(self.segments):,}",
                f"  Properties: {list(self.point_data.keys())}",
            ]
        )
