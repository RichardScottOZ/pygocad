"""pygocad — Unified pure-Python reader & converter for GOCAD files (.ts, .vo, .sg, .vs, .pl)."""

from __future__ import annotations

from pathlib import Path

from pygocad.sgrid import GocadSGReader, SGrid, read_sg_grid
from pygocad.tsurf import TSurf, check_gocad_ts, read_gocad_ts
from pygocad.voxet import Voxet
from pygocad.vset import PLine, VSet

__all__ = [
    "read",
    "TSurf",
    "Voxet",
    "SGrid",
    "VSet",
    "PLine",
    # Backwards-compatible helpers from GOCAD_TS-Surface-Reader & GOCAD_SG_Grid_Reader
    "read_gocad_ts",
    "check_gocad_ts",
    "GocadSGReader",
    "read_sg_grid",
]
__version__ = "0.1.1"


def read(path: str | Path, byteorder: str = "auto"):
    """Auto-detect GOCAD object type by extension (.ts, .vo, .sg, .vs, .pl) and return its reader."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".ts":
        return TSurf(p)
    if ext == ".vo":
        return Voxet(p, byteorder=byteorder)
    if ext == ".sg":
        return SGrid(p, byteorder=byteorder)
    if ext == ".vs":
        return VSet(p)
    if ext == ".pl":
        return PLine(p)
    raise ValueError(f"Unsupported GOCAD extension {ext!r} (supported: .ts, .vo, .sg, .vs, .pl)")
