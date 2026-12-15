"""AORC v1.1 1 km forcing, read in place from NOAA's yearly Zarr stores (needs the ``[ingest]`` extra).

Each year is its own store (``s3://noaa-nws-aorc-v1-1-1km/<YYYY>.zarr``, chunks of 144 hours), so readers open one
year at a time.
"""
import logging

import numpy as np
import obstore
import rioxarray  # noqa: F401 (rio accessor)
import xarray as xr
from obstore.store import S3Store
from zarr.storage import ObjectStore

from teehr_icechunk.vocabulary import MM_PER_S, RAINRATE_HOURLY_MEAN, TeehrMapping

logger = logging.getLogger(__name__)

AORC_BUCKET = "noaa-nws-aorc-v1-1-1km"
AORC_REGION = "us-east-1"
AORC_CRS = "EPSG:4326"
FIRST_YEAR = 1979
TEEHR_MAPPINGS = {
    # Hourly totals; 1 kg m-2 of water is 1 mm deep
    "APCP_surface": TeehrMapping(MM_PER_S, RAINRATE_HOURLY_MEAN, scale=1 / 3600, source_units="kg/m^2"),
}


def _year_store(year: int) -> S3Store:
    return S3Store(AORC_BUCKET, prefix=f"{year}.zarr", region=AORC_REGION, skip_signature=True)


def open_aorc_year(year: int, variable: str) -> xr.DataArray:
    """One year of an AORC variable, lazily opened and CF-decoded to float32, with its CRS."""
    ds = xr.open_zarr(
        ObjectStore(_year_store(year), read_only=True), zarr_format=2, consolidated=True, chunks=None,
        decode_cf=False,
    )[[variable]]
    # The packing attrs come as Python floats, which would decode the int16 values to float64
    for name in ("scale_factor", "add_offset"):
        if name in ds[variable].attrs:
            ds[variable].attrs[name] = np.float32(ds[variable].attrs[name])
    return (
        xr.decode_cf(ds)[variable]
        .rio.write_crs(AORC_CRS)
        .rio.set_spatial_dims(x_dim="longitude", y_dim="latitude")
    )


def available_years(start_year: int, end_year: int) -> list[int]:
    """Years in start..end with a store, logging each store's last change so source rewrites can be traced."""
    years = []
    for year in range(max(start_year, FIRST_YEAR), end_year + 1):
        try:
            meta = obstore.head(_year_store(year), ".zmetadata")
        except FileNotFoundError:
            logger.info(f"No AORC store for {year}.")
            continue
        logger.info(f"AORC {year}: .zmetadata last modified {meta['last_modified']}.")
        years.append(year)
    return years
