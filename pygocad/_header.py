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
                "format": None,
                "signed": True,
                "offset": 0,
                "no_data_value": None,
                "prop_class": None,
                "sample_stats": None,
            }
        elif kw == "PROP_FILE" and len(parts) >= 3 and parts[1] in info["properties"]:
            info["properties"][parts[1]]["file"] = parts[2]
        elif kw == "PROP_NO_DATA_VALUE" and len(parts) >= 3 and parts[1] in info["properties"]:
            try:
                info["properties"][parts[1]]["no_data_value"] = float(parts[2])
            except ValueError:
                pass
        elif kw == "PROP_SAMPLE_STATS" and len(parts) >= 7 and parts[1] in info["properties"]:
            try:
                info["properties"][parts[1]]["sample_stats"] = (float(parts[5]), float(parts[6]))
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


def compute_gocad_axis_geometry(axis: dict[str, Any]) -> dict[str, Any]:
    """Compute effective origin, step vectors, spacing, and axis alignment from GOCAD AXIS_* metadata.

    In GOCAD Voxet and rectilinear SGrid files, grid nodes are parameterized over
    ``[AXIS_MIN, AXIS_MAX]`` (defaulting to ``[0, 1]`` on each axis):
        p(i, j, k) = O + (amin_u + i/(nx-1)*(amax_u - amin_u))*U + ...
    """
    nx, ny, nz = axis["N"]
    base_origin = np.asarray(axis.get("O", np.zeros(3, dtype=np.float64)), dtype=np.float64)
    u_vec = np.asarray(axis.get("U", np.array([1.0, 0.0, 0.0], dtype=np.float64)), dtype=np.float64)
    v_vec = np.asarray(axis.get("V", np.array([0.0, 1.0, 0.0], dtype=np.float64)), dtype=np.float64)
    w_vec = np.asarray(axis.get("W", np.array([0.0, 0.0, 1.0], dtype=np.float64)), dtype=np.float64)
    amin = np.asarray(axis.get("MIN", np.zeros(3, dtype=np.float64)), dtype=np.float64)
    amax = np.asarray(axis.get("MAX", np.ones(3, dtype=np.float64)), dtype=np.float64)

    origin = base_origin + u_vec * amin[0] + v_vec * amin[1] + w_vec * amin[2]
    du_vec = u_vec * (amax[0] - amin[0]) / max(nx - 1, 1)
    dv_vec = v_vec * (amax[1] - amin[1]) / max(ny - 1, 1)
    dw_vec = w_vec * (amax[2] - amin[2]) / max(nz - 1, 1)
    spacing = (
        float(np.linalg.norm(du_vec)),
        float(np.linalg.norm(dv_vec)),
        float(np.linalg.norm(dw_vec)),
    )
    is_axis_aligned = bool(
        abs(du_vec[1]) < 1e-6
        and abs(du_vec[2]) < 1e-6
        and du_vec[0] >= 0
        and abs(dv_vec[0]) < 1e-6
        and abs(dv_vec[2]) < 1e-6
        and dv_vec[1] >= 0
        and (nz == 1 or (abs(dw_vec[0]) < 1e-6 and abs(dw_vec[1]) < 1e-6 and dw_vec[2] >= 0))
    )
    return {
        "origin": origin,
        "u_vec": u_vec,
        "v_vec": v_vec,
        "w_vec": w_vec,
        "axis_min": amin,
        "axis_max": amax,
        "du_vec": du_vec,
        "dv_vec": dv_vec,
        "dw_vec": dw_vec,
        "spacing": spacing,
        "is_axis_aligned": is_axis_aligned,
    }


def _looks_like_ascii_numeric(raw: bytes, expected_count: int | None = None, esize: int = 4) -> bool:
    """Heuristically distinguish ASCII numeric property files from RAW binary files when PROP_FORMAT is omitted."""
    if not raw or b"\x00" in raw[:8192]:
        return False
    sample = raw[:8192]
    try:
        text = sample.decode("ascii")
    except UnicodeDecodeError:
        return False
    tokens: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        tokens.extend(s.replace(",", " ").split())
        if len(tokens) >= 64:
            break
    if not tokens:
        return False
    # If the last token may have been truncated at the 8192-byte slice boundary, drop it when checking
    check_tokens = tokens[:-1] if len(raw) > 8192 and len(tokens) > 1 else tokens
    try:
        for tok in check_tokens:
            float(tok)
    except ValueError:
        return False
    # Guard against tiny 1-byte raw binary files whose bytes happen to be printable digits with no whitespace
    if expected_count and expected_count > 1 and len(raw) == expected_count * esize and len(tokens) < min(expected_count, 2):
        return False
    return True


def detect_float_byteorder(
    raw: bytes,
    offset: int,
    esize: int,
    count: int = -1,
    no_data_value: float | None = None,
    sample_stats: tuple[float, float] | None = None,
) -> str:
    """Auto-detect big-endian ('>') vs little-endian ('<') for IEEE float32/float64 buffers.

    Uses nodata match, optional PROP_SAMPLE_STATS min/max range, and IEEE-754 finite/magnitude
    plausibility. Ties default to big-endian ('>'), matching the traditional GOCAD convention.
    """
    if esize not in (4, 8):
        return ">"
    payload = len(raw) - offset
    if payload < esize:
        return ">"
    n_avail = payload // esize
    n_use = min(n_avail, count) if count > 0 else n_avail
    n_sample = min(n_use, 4096)
    if n_sample <= 0:
        return ">"

    fcode = f"f{esize}"

    def _score(endian: str) -> tuple[int, int, int, float]:
        with np.errstate(all="ignore"):
            arr = np.frombuffer(raw, dtype=np.dtype(f"{endian}{fcode}"), count=n_sample, offset=offset).astype(
                np.float64, copy=False
            )
            finite = np.isfinite(arr)
        n_fin = int(finite.sum())
        if n_fin == 0:
            return (0, 0, 0, -1.0)
        vals = arr[finite]
        ndv_hits = 0
        if no_data_value is not None and np.isfinite(no_data_value):
            ndv_mask = np.isclose(vals, no_data_value, rtol=1e-5, atol=1e-4)
            ndv_hits = int(ndv_mask.sum())
            non_ndv = vals[~ndv_mask]
        else:
            non_ndv = vals

        stats_hits = 0
        if sample_stats is not None and len(non_ndv) > 0:
            lo, hi = sample_stats
            span = max(abs(hi - lo), abs(hi), abs(lo), 1.0)
            pad = 1e-4 * span
            stats_hits = int(((non_ndv >= lo - pad) & (non_ndv <= hi + pad)).sum())

        abs_v = np.abs(non_ndv)
        # Byte-swapped IEEE floats typically turn into subnormals (<1e-20) or astronomical (>1e12) values
        plausible = int(((abs_v == 0.0) | ((abs_v >= 1e-20) & (abs_v <= 1e12))).sum())
        # Smoothness / finiteness tie-breaker for plausible non-nodata floats
        plaus_frac = (plausible + ndv_hits) / float(n_sample)
        return (ndv_hits, stats_hits, plausible + n_fin, plaus_frac)

    score_be = _score(">")
    score_le = _score("<")
    # Strict '>' required for LE to override traditional GOCAD big-endian default (ties stay '>')
    return "<" if score_le > score_be else ">"


def resolve_property_dtype(
    prop_meta: dict[str, Any],
    file_size: int,
    expected_count: int | None,
    byteorder: str = ">",
) -> np.dtype:
    """Determine the exact NumPy dtype for a GOCAD binary property sidecar."""
    esize = prop_meta.get("esize", 4)
    etype = str(prop_meta.get("etype", "IEEE")).upper()
    signed = bool(prop_meta.get("signed", True))
    offset = int(prop_meta.get("offset", 0))
    payload = max(file_size - offset, 0)
    bo = ">" if byteorder == "auto" else byteorder

    # Infer esize from exact file size if expected_count is known and matches cleanly
    if expected_count and expected_count > 0 and payload % expected_count == 0:
        inferred = payload // expected_count
        if inferred in (1, 2, 4, 8):
            esize = inferred

    if etype == "IEEE":
        if esize == 8:
            return np.dtype(f"{bo}f8")
        if esize == 4:
            return np.dtype(f"{bo}f4")
        if esize == 2:
            return np.dtype(f"{bo}i2" if signed else f"{bo}u2")
        if esize == 1:
            return np.dtype("i1" if signed else "u1")
    elif etype in ("IBM", "INTEGER", "INT"):
        code = "i" if signed else "u"
        return np.dtype(f"{bo}{code}{esize}" if esize > 1 else f"{code}1")

    return np.dtype(f"{bo}f4")


def read_gocad_binary_property(
    filepath: Path,
    prop_meta: dict[str, Any],
    expected_count: int | None = None,
    byteorder: str = "auto",
    mask_nodata: bool = True,
) -> np.ndarray:
    """Read a GOCAD binary (@@/RAW) or ASCII sidecar property array and optionally mask NO_DATA_VALUE as NaN."""
    if not filepath.exists():
        raise FileNotFoundError(f"GOCAD property file not found: {filepath}")

    fmt_raw = prop_meta.get("format")
    fmt = str(fmt_raw).upper() if fmt_raw is not None else None
    offset = int(prop_meta.get("offset", 0))

    if fmt == "ASCII":
        is_ascii = True
    elif fmt in ("RAW", "BINARY") or filepath.name.endswith("@@"):
        is_ascii = False
    else:
        raw_head = filepath.read_bytes()
        payload = raw_head[offset:]
        esize = int(prop_meta.get("esize", 4))
        is_ascii = _looks_like_ascii_numeric(payload, expected_count=expected_count, esize=esize)

    if is_ascii:
        arr = np.loadtxt(filepath, dtype=np.float64).ravel()
    else:
        raw = filepath.read_bytes()
        dt = resolve_property_dtype(prop_meta, len(raw), expected_count, byteorder=byteorder)
        count = expected_count if (expected_count and offset + expected_count * dt.itemsize <= len(raw)) else -1
        if byteorder == "auto" and dt.kind == "f" and dt.itemsize in (4, 8):
            detected = detect_float_byteorder(
                raw,
                offset=offset,
                esize=dt.itemsize,
                count=count,
                no_data_value=prop_meta.get("no_data_value"),
                sample_stats=prop_meta.get("sample_stats"),
            )
            dt = dt.newbyteorder(detected)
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
