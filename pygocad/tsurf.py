"""GOCAD TSurf (.ts) triangulated surface reader and converters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pygocad._header import native_array, parse_gocad_common_header, require_geoh5py, require_pyvista


class TSurf:
    """Reader for GOCAD Triangulated Surface (.ts) files.

    Supports VRTX, PVRTX (with per-vertex properties), ATOM/PATOM vertex aliases,
    TRGL triangles, TFACE boundaries, CRS metadata, and RGB color headers.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GOCAD TS file not found: {self.path}")

        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        meta = parse_gocad_common_header(lines)
        self.name: str = meta["name"] or self.path.stem
        self.header: dict[str, str] = meta["header"]
        self.crs: dict[str, Any] = meta["crs"]
        self.color: tuple[float, float, float] | None = meta["color"]
        prop_names: list[str] = meta["property_names"]
        ndvs: list[float | None] = meta["no_data_values"]

        verts: list[tuple[float, float, float]] = []
        tris: list[tuple[int, int, int]] = []
        id_map: dict[int, int] = {}
        prop_cols: list[list[float]] = [[] for _ in prop_names]
        tface_count = 0

        for raw in lines:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            kw = parts[0]
            if kw in ("VRTX", "PVRTX") and len(parts) >= 5:
                vid = int(parts[1])
                idx = len(verts)
                id_map[vid] = idx
                verts.append((float(parts[2]), float(parts[3]), float(parts[4])))
                if prop_names:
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
            elif kw == "TRGL" and len(parts) >= 4:
                a, b, c = int(parts[1]), int(parts[2]), int(parts[3])
                if a in id_map and b in id_map and c in id_map:
                    tris.append((id_map[a], id_map[b], id_map[c]))
            elif kw == "TFACE":
                tface_count += 1

        if not verts:
            raise ValueError(f"No vertices found in {self.path}")
        if not tris:
            raise ValueError(f"No triangles found in {self.path}")

        self.vertices: np.ndarray = np.asarray(verts, dtype=np.float64)
        self.triangles: np.ndarray = np.asarray(tris, dtype=np.int32)  # 0-based
        self.tface_count: int = tface_count
        self.point_data: dict[str, np.ndarray] = {
            pname: np.asarray(col, dtype=np.float64)
            for pname, col in zip(prop_names, prop_cols)
            if len(col) == len(verts)
        }

    def to_pyvista(self):
        """Convert surface to a pyvista.PolyData mesh."""
        pv = require_pyvista()
        n = len(self.triangles)
        faces = np.hstack([np.full((n, 1), 3, dtype=np.int32), self.triangles]).ravel()
        mesh = pv.PolyData(native_array(self.vertices), faces)
        for k, v in self.point_data.items():
            mesh.point_data[k] = native_array(v)
        return mesh

    def to_vtk(self, out_vtp: str | Path) -> Path:
        """Save surface to a VTK XML PolyData (.vtp) file via PyVista."""
        out = Path(out_vtp)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_pyvista().save(str(out))
        return out

    def to_geoh5(self, out_geoh5: str | Path) -> Path:
        """Export surface into a Geoscience ANALYST .geoh5 workspace."""
        Workspace, Surface, _, _, _, _ = require_geoh5py()
        out = Path(out_geoh5)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        with Workspace.create(out) as ws:
            surf = Surface.create(
                ws,
                name=self.name,
                vertices=self.vertices,
                cells=self.triangles.astype(np.uint32),
            )
            if self.point_data:
                surf.add_data(
                    {
                        k: {"association": "VERTEX", "values": v.astype(np.float32)}
                        for k, v in self.point_data.items()
                    }
                )
        return out

    def info(self) -> str:
        lines = [
            f"GOCAD TSurf: {self.name} ({self.path.name})",
            f"  Vertices  : {len(self.vertices):,}",
            f"  Triangles : {len(self.triangles):,} (TFACE={self.tface_count})",
            f"  Bounds    : min={self.vertices.min(axis=0).tolist()} max={self.vertices.max(axis=0).tolist()}",
        ]
        if self.point_data:
            lines.append(f"  Properties: {list(self.point_data.keys())}")
        if self.color:
            lines.append(f"  Color RGB : {self.color}")
        return "\n".join(lines)


def read_gocad_ts(tsfile: str | Path, zero_based: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Backwards-compatible function matching GOCAD_TS-Surface-Reader.

    By default returns 1-based triangle indices for drop-in compatibility with
    GOCAD_TS-Surface-Reader; pass ``zero_based=True`` for 0-based NumPy/VTK indexing.
    """
    surf = TSurf(tsfile)
    tris = surf.triangles.astype(np.int64) if zero_based else (surf.triangles.astype(np.int64) + 1)
    return surf.vertices, tris


def check_gocad_ts(tsfile: str | Path) -> dict[str, Any]:
    """Backwards-compatible metadata/element counter matching GOCAD_TS-Surface-Reader."""
    p = Path(tsfile)
    if not p.is_file():
        raise FileNotFoundError(f"GOCAD TS file not found: {p}")
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    meta = parse_gocad_common_header(lines)
    counts = {"COORD": 0, "TFACE": 0, "PVRTX": 0, "VRTX": 0, "TRGL": 0, "ATOM": 0}
    for raw in lines:
        s = raw.strip()
        if "COORDINATE_SYSTEM" in s:
            counts["COORD"] += 1
        if s.startswith("TFACE"):
            counts["TFACE"] += 1
        elif s.startswith("PVRTX"):
            counts["PVRTX"] += 1
        elif s.startswith("VRTX"):
            counts["VRTX"] += 1
        elif s.startswith("TRGL"):
            counts["TRGL"] += 1
        elif s.startswith(("ATOM", "PATOM")):
            counts["ATOM"] += 1
    return {
        "SURFACE": p.name,
        "NAME": meta["name"],
        **counts,
        "CRS": meta["crs"],
        "COLOR": list(meta["color"]) if meta["color"] is not None else None,
    }
