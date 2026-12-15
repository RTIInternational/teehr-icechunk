"""CRS, spatial dims and GeoZarr attributes of source datasets.

Needs the ``[ingest]`` extra (rioxarray, pyproj).
"""
import logging

import numpy as np
import rioxarray  # noqa: F401 (rio accessor)
import xarray as xr
from pyproj import CRS as PyprojCRS

from teehr_icechunk.grid_utils import spatial_transform

logger = logging.getLogger(__name__)

# GeoTIFF geokey value for a user-defined CRS, i.e. one without an EPSG code
_GEOTIFF_USER_DEFINED = 32767


def assign_geotiff_coords(ds: xr.Dataset, fallback_crs: str | None = None) -> xr.Dataset:
    """Add x/y pixel-centre coords, the CRS, and units from the GeoTIFF tags VirtualTIFF keeps as attrs.

    Assumes a north-up grid (no rotation) with a single tiepoint. ``fallback_crs`` is used, with a
    warning, when the file's CRS has no EPSG code; without one, such a file raises.
    """
    attrs = next(ds[v].attrs for v in ds.data_vars if {"x", "y"} <= set(ds[v].dims))
    _, _, _, x0, y0, _ = attrs["model_tiepoint"]
    dx, dy, _ = attrs["model_pixel_scale"]
    # PixelIsPoint (raster_type 2) tiepoints are already pixel centres
    half = 0.0 if attrs.get("raster_type") == 2 else 0.5
    ds = ds.assign_coords(
        x=x0 + (np.arange(ds.sizes["x"]) + half) * dx,
        y=y0 - (np.arange(ds.sizes["y"]) + half) * dy,
    )
    # model_type 2 is geographic; a projected CRS may also carry its base geographic code
    epsg = attrs.get("geographic_type" if attrs.get("model_type") == 2 else "projected_type")
    if epsg not in (None, _GEOTIFF_USER_DEFINED):
        ds = ds.rio.write_crs(f"EPSG:{epsg}")
    elif fallback_crs is not None:
        logger.warning(
            f"GeoTIFF CRS has no EPSG code ({attrs.get('citation')!r}); applying fallback_source_crs {fallback_crs}."
        )
        ds = ds.rio.write_crs(fallback_crs)
    else:
        raise ValueError(
            f"GeoTIFF CRS has no EPSG code ({attrs.get('citation')!r}) and no fallback_source_crs was provided."
        )
    for var in ds.data_vars:
        if "UNITTYPE" in ds[var].attrs:
            ds[var].attrs.setdefault("units", ds[var].attrs["UNITTYPE"])
    return ds


def standardize_and_inject_geozarr(
    ds: xr.Dataset,
    fallback_crs: str | None = None,
    x_dim: str | None = None,
    y_dim: str | None = None,
) -> xr.Dataset:
    """Write CF-1.11 and GeoZarr metadata to a dataset before writing to IceChunk.

    Resolves spatial dimensions and CRS, then writes:
    - A scalar ``spatial_ref`` coordinate with CF grid mapping attrs and WKT strings.
    - CF axis/standard_name attrs on the x/y coordinate variables.
    - ``grid_mapping``, ``proj:wkt2`` (and ``proj:code`` for an EPSG CRS), and ``spatial:dimensions`` on each
      spatial data var.
    - The same, plus ``spatial:transform`` (regular grids) and ``Conventions``, on the dataset itself.
    """

    # --- Resolve spatial dimensions ---
    if x_dim and y_dim and x_dim in ds.dims and y_dim in ds.dims:
        ds = ds.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim)
        x_name, y_name = x_dim, y_dim
    else:
        try:
            x_name, y_name = ds.rio.x_dim, ds.rio.y_dim
        except Exception:
            x_name = x_dim if x_dim in ds.dims else None
            y_name = y_dim if y_dim in ds.dims else None

    if x_name is None or y_name is None:
        raise ValueError(
            "Unable to determine spatial dimensions. "
            "Provide valid x_dim/y_dim or ensure the dataset has discoverable spatial dims."
        )

    # --- Resolve CRS ---
    crs_obj = ds.rio.crs
    if crs_obj is None:
        if fallback_crs is None:
            raise ValueError("Dataset has no CRS and no fallback_source_crs was provided.")
        logger.warning(f"No CRS found in the source data; applying fallback_source_crs {fallback_crs}.")
        ds = ds.rio.write_crs(fallback_crs)
        crs_obj = ds.rio.crs

    wkt_string = crs_obj.to_wkt()
    pyproj_crs = PyprojCRS.from_user_input(crs_obj)

    # --- Build grid mapping coordinate attrs ---
    # Use full CF params when available (enables cf-xarray grid_mappings detection).
    # Some projected CRS (e.g. EPSG:3857 Web Mercator) don't produce a grid_mapping_name
    # from pyproj.to_cf() in all versions. grid_mapping_name must be present for
    # cf-xarray to identify the coordinate as a grid mapping variable; crs_wkt is then
    # the authoritative source that CRS.from_cf() will use to reconstruct the CRS.
    cf_params = pyproj_crs.to_cf()
    if cf_params.get("grid_mapping_name") is None:
        cf_params["grid_mapping_name"] = "mercator"
        logger.warning(
            f"CRS {pyproj_crs.to_string()} produced no CF grid_mapping_name; "
            "defaulting to 'mercator'. CRS will be reconstructed from crs_wkt."
        )
    grid_mapping_attrs = {**cf_params, "crs_wkt": wkt_string, "spatial_ref": wkt_string}

    # Reuse an existing CRS coordinate if present, otherwise use "spatial_ref".
    gm_coord = next(
        (
            c for c in ds.coords
            if any(k in ds[c].attrs for k in ("grid_mapping_name", "crs_wkt", "spatial_ref"))
        ),
        "spatial_ref",
    )
    ds = ds.assign_coords({gm_coord: xr.DataArray(0, attrs=grid_mapping_attrs)})

    # --- x/y coordinate attrs ---
    is_geographic = crs_obj.is_geographic
    if x_name in ds.coords:
        ds[x_name].attrs["axis"] = "X"
        ds[x_name].attrs.setdefault(
            "standard_name", "longitude" if is_geographic else "projection_x_coordinate"
        )
    if y_name in ds.coords:
        ds[y_name].attrs["axis"] = "Y"
        ds[y_name].attrs.setdefault(
            "standard_name", "latitude" if is_geographic else "projection_y_coordinate"
        )

    # --- Time coordinate attrs; cf_xarray (e.g. xpublish-edr) finds the T axis by them ---
    for name in ds.dims:
        if name in ds.coords and np.issubdtype(ds[name].dtype, np.datetime64):
            ds[name].attrs.setdefault("standard_name", "time")
            ds[name].attrs.setdefault("axis", "T")

    # --- Dataset-level attrs ---
    conventions = ds.attrs.get("Conventions")
    if conventions is None:
        ds.attrs["Conventions"] = "CF-1.11"
    elif "CF-" not in str(conventions):
        ds.attrs["Conventions"] = f"{conventions} CF-1.11"
    epsg = pyproj_crs.to_epsg()
    proj = {"proj:wkt2": wkt_string, **({"proj:code": f"EPSG:{epsg}"} if epsg else {})}
    ds.attrs.update(proj)
    ds.attrs["spatial:dimensions"] = [y_name, x_name]
    if ds.sizes[x_name] > 1 and ds.sizes[y_name] > 1:
        ds.attrs["spatial:transform"] = spatial_transform(ds)

    # --- Per-variable attrs for spatial data vars ---
    for var in ds.data_vars:
        if {x_name, y_name} <= set(ds[var].dims):
            ds[var].attrs["grid_mapping"] = gm_coord
            ds[var].attrs.update(proj)
            ds[var].attrs["spatial:dimensions"] = [y_name, x_name]

    return ds
