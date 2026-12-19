"""CLI entrypoint for pygocad: inspect and convert GOCAD files (.ts, .vo, .sg, .vs, .pl)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pygocad


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect and convert GOCAD files (.ts, .vo, .sg, .vs, .pl)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Print metadata, geometry bounds, and properties")
    p_info.add_argument("file", type=Path)

    p_conv = sub.add_parser("convert", help="Convert GOCAD object to VTK, GeoH5, NetCDF, or Zarr")
    p_conv.add_argument("file", type=Path)
    p_conv.add_argument("--to", choices=["vtk", "geoh5", "netcdf", "zarr"], required=True)
    p_conv.add_argument("--out", type=Path, required=True)

    args = p.parse_args()
    obj = pygocad.read(args.file)

    if args.cmd == "info":
        print(obj.info())
        return

    if args.to == "vtk":
        if hasattr(obj, "to_vtk"):
            obj.to_vtk(args.out)
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            obj.to_pyvista().save(str(args.out))
    elif args.to == "geoh5":
        obj.to_geoh5(args.out)
    elif args.to == "netcdf":
        if not hasattr(obj, "to_netcdf"):
            obj.to_xarray().to_netcdf(args.out)
        else:
            obj.to_netcdf(args.out)
    elif args.to == "zarr":
        if not hasattr(obj, "to_zarr"):
            obj.to_xarray().to_zarr(args.out, mode="w")
        else:
            obj.to_zarr(args.out)
    print(f"Converted {args.file.name} -> {args.out}")


if __name__ == "__main__":
    main()
