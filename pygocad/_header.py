"""Shared GOCAD header, coordinate system, property metadata, and binary (@@) readers."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import numpy as np


def native_array(arr: Any) -> np.ndarray:
    """Return a native-endian, C-contiguous, writable NumPy array (safe for PyVista/VTK)."""
    a = np.asarray(arr)
    return np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("="))


def _safe_split(line: str) -> list[str]:
    try:
        return shlex.split(line)
    except ValueError:
        return line.split()


def parse_gocad_common_header(lines: list[str]) -> dict[str, Any]:
    """Parse common GOCAD metadata: object type, HEADER{}, CRS, AXIS_*, and PROPERTY definitions."""
    info: dict[str, Any] = {
        "gocad_type": None,
        "header": {},
        "name": None,
        "color": None,
        "crs": {"NAME": None, "AXIS_NAME": None, "AXIS_UNIT": None, "ZPOSITIVE": None},
        "axis": {},
        "properties": {},  # id(str) -> dict
        "property_names": [],  # for inline PVRTX PROPERTIES line
        "no_data_values": [],  # for inline NO_DATA_VALUES line
        "points_file": None,
        "points_offset": 0,
        "flags_file": None,
        "flags_offset": 0,
        "ascii_data_file": None,
    }

    in_header = False
    in_crs = False
    brace_depth = 0
    in_prop_header = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("HEADER") and "{" in line:
            in_header = True
            brace_depth = line.count("{") - line.count("}")
            if brace_depth <= 0:
                in_header = False
            continue
        if in_header:
            brace_depth += line.count("{") - line.count("}")
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                info["header"][k] = v
                if k == "name" and info["name"] is None:
                    info["name"] = v
                elif k.endswith("color") and info["color"] is None:
                    try:
                        cparts = [float(x) for x in v.split()[:3]]
                        if len(cparts) == 3:
                            info["color"] = tuple(cparts)
                    except ValueError:
                        pass
            if brace_depth <= 0:
                in_header = False
            continue

        if line.startswith("PROPERTY_CLASS_HEADER") and "{" in line:
            in_prop_header = True
            brace_depth = line.count("{") - line.count("}")
            if brace_depth <= 0:
                in_prop_header = False
            continue
        if in_prop_header:
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0:
                in_prop_header = False
            continue

        if line.startswith("GOCAD_ORIGINAL_COORDINATE_SYSTEM"):
            in_crs = True
            continue
        if line.startswith("END_ORIGINAL_COORDINATE_SYSTEM"):
            in_crs = False
            continue
        if in_crs:
            parts = _safe_split(line)
            if not parts:
                continue
            kw = parts[0]
            if kw == "NAME" and len(parts) >= 2:
                info["crs"]["NAME"] = " ".join(parts[1:])
            elif kw == "AXIS_NAME":
                info["crs"]["AXIS_NAME"] = parts[1:]
            elif kw == "AXIS_UNIT":
                info["crs"]["AXIS_UNIT"] = parts[1:]
            elif kw == "ZPOSITIVE" and len(parts) >= 2:
                info["crs"]["ZPOSITIVE"] = parts[1]
            continue

        parts = _safe_split(line)
        if not parts:
            continue
        kw = parts[0]

        if kw == "GOCAD" and info["gocad_type"] is None:
            info["gocad_type"] = " ".join(parts[1:])
        elif kw == "AXIS_N" and len(parts) >= 4:
            info["axis"]["N"] = (int(parts[1]), int(parts[2]), int(parts[3]))
        elif kw == "AXIS_O" and len(parts) >= 4:
            info["axis"]["O"] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        elif kw == "AXIS_U" and len(parts) >= 4:
            info["axis"]["U"] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        elif kw == "AXIS_V" and len(parts) >= 4:
            info["axis"]["V"] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        elif kw == "AXIS_W" and len(parts) >= 4:
            info["axis"]["W"] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        elif kw == "AXIS_MIN" and len(parts) >= 4:
            info["axis"]["MIN"] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        elif kw == "AXIS_MAX" and len(parts) >= 4:
            info["axis"]["MAX"] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        elif kw == "PROPERTIES":
            info["property_names"] = parts[1:]
        elif kw == "NO_DATA_VALUES":
            ndvs = []
            for p in parts[1:]:
                try:
                    ndvs.append(float(p))
                except ValueError:
                    ndvs.append(None)
            info["no_data_values"] = ndvs
        elif kw == "POINTS_FILE" and len(parts) >= 2:
            info["points_file"] = parts[1]
        elif kw == "POINTS_OFFSET" and len(parts) >= 2:
            info["points_offset"] = int(parts[1])
        elif kw == "FLAGS_FILE" and len(parts) >= 2:
            info["flags_file"] = parts[1]
        elif kw == "FLAGS_OFFSET" and len(parts) >= 2:
            info["flags_offset"] = int(parts[1])
        elif kw == "ASCII_DATA_FILE" and len(parts) >= 2:
            info["ascii_data_file"] = parts[1]
        elif kw == "PROPERTY" and len(parts) >= 3:
            pid = parts[1]
            info["properties"][pid] = {
                "id": pid,
                "name": parts[2],
                "file": None,
                "esize": 4,
                "etype": "IEEE",
                "format": "RAW",
                "signed": True,
                "offset": 0,
                "no_data_value": None,
                "prop_class": None,
            }
        elif kw == "PROP_FILE" and len(parts) >= 3 and parts[1] in info["properties"]:
            info["properties"][parts[1]]["file"] = parts[2]
        elif kw == "PROP_NO_DATA_VALUE" and len(parts) >= 3 and parts[1] in info["properties"]:
            try:
                info["properties"][parts[1]]["no_data_value"] = float(parts[2])
            except ValueError:
                pass
        elif kw == "PROP_ESIZE" and len(parts) >= 3 and parts[1] in info["properties"]:
            try:
                info["properties"][parts[1]]["esize"] = int(parts[2])
            except ValueError:
                pass
        elif kw == "PROP_ETYPE" and len(parts) >= 3 and parts[1] in info["properties"]:
            info["properties"][parts[1]]["etype"] = parts[2].upper()
        elif kw == "PROP_FORMAT" and len(parts) >= 3 and parts[1] in info["properties"]:
            info["properties"][parts[1]]["format"] = parts[2].upper()
        elif kw == "PROP_SIGNED" and len(parts) >= 3 and parts[1] in info["properties"]:
            info["properties"][parts[1]]["signed"] = parts[2] not in ("0", "false", "False")
        elif kw == "PROP_OFFSET" and len(parts) >= 3 and parts[1] in info["properties"]:
            try:
                info["properties"][parts[1]]["offset"] = int(parts[2])
            except ValueError:
                pass
        elif kw == "PROPERTY_CLASS" and len(parts) >= 3 and parts[1] in info["properties"]:
            info["properties"][parts[1]]["prop_class"] = parts[2]

    return info


def resolve_property_dtype(prop_meta: dict[str, Any], file_size: int, expected_count: int | None, byteorder: str = ">") -> np.dtype:
    """Determine the exact NumPy dtype for a GOCAD binary property sidecar (@@)."""
    esize = prop_meta.get("esize", 4)
    etype = str(prop_meta.get("etype", "IEEE")).upper()
    signed = bool(prop_meta.get("signed", True))
    offset = int(prop_meta.get("offset", 0))
    payload = max(file_size - offset, 0)

    # Infer esize from exact file size if expected_count is known and matches cleanly
    if expected_count and expected_count > 0 and payload % expected_count == 0:
        inferred = payload // expected_count
        if inferred in (1, 2, 4, 8):
            esize = inferred

    if etype == "IEEE":
        if esize == 8:
            return np.dtype(f"{byteorder}f8")
        if esize == 4:
            return np.dtype(f"{byteorder}f4")
        if esize == 2:
            return np.dtype(f"{byteorder}i2" if signed else f"{byteorder}u2")
        if esize == 1:
            return np.dtype("i1" if signed else "u1")
    elif etype in ("IBM", "INTEGER", "INT"):
        code = "i" if signed else "u"
        return np.dtype(f"{byteorder}{code}{esize}" if esize > 1 else f"{code}1")

    return np.dtype(f"{byteorder}f4")


def read_gocad_binary_property(
    filepath: Path,
    prop_meta: dict[str, Any],
    expected_count: int | None = None,
    byteorder: str = ">",
    mask_nodata: bool = True,
) -> np.ndarray:
    """Read a GOCAD binary (@@) or ASCII sidecar property array and optionally mask NO_DATA_VALUE as NaN."""
    if not filepath.exists():
        raise FileNotFoundError(f"GOCAD property file not found: {filepath}")

    fmt = str(prop_meta.get("format", "RAW")).upper()
    is_binary = filepath.name.endswith("@@") or fmt == "RAW"
    if not is_binary or fmt == "ASCII":
        arr = np.loadtxt(filepath, dtype=np.float64).ravel()
    else:
        offset = int(prop_meta.get("offset", 0))
        dt = resolve_property_dtype(prop_meta, filepath.stat().st_size, expected_count, byteorder=byteorder)
        raw = filepath.read_bytes()
        count = expected_count if (expected_count and offset + expected_count * dt.itemsize <= len(raw)) else -1
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=offset).copy()

    ndv = prop_meta.get("no_data_value")
    if mask_nodata and ndv is not None:
        arr_f = arr.astype(np.float64, copy=False)
        if arr.dtype.kind == "f":
            arr = np.where(np.isclose(arr_f, ndv, rtol=1e-5, atol=1e-4), np.nan, arr_f)
        else:
            arr = np.where(arr == int(round(ndv)), np.nan, arr_f)
    return native_array(arr)


def require_pyvista():
    try:
        import pyvista as pv
        return pv
    except ImportError as exc:
        raise ImportError("pyvista is required. Install with: pip install pyvista") from exc


def require_xarray():
    try:
        import xarray as xr
        return xr
    except ImportError as exc:
        raise ImportError("xarray is required. Install with: pip install xarray h5netcdf zarr") from exc


def require_geoh5py():
    try:
        from geoh5py import Workspace
        from geoh5py.objects import BlockModel, Curve, Grid2D, Points, Surface
        return Workspace, Surface, Curve, Points, BlockModel, Grid2D
    except ImportError as exc:
        raise ImportError("geoh5py is required. Install with: pip install geoh5py") from exc
