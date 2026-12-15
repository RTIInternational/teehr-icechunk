"""dynamical.org Icechunk collections (e.g. GEFS), read in place (needs ``rioxarray``, in ``[ingest]`` or ``[mean-areal]``).

A repo is found through its STAC record, as dynamical asks (hrefs move between versions), and opened anonymously.
Its layout (append dim, fixed dims, renames) is stated by the caller, not inferred.
"""
import json
import logging
import time
import urllib.request

import icechunk as ic
import rioxarray  # noqa: F401 (rio accessor)
import xarray as xr

from teehr_icechunk import grid_utils as gu
from teehr_icechunk import repo_const as rc
from teehr_icechunk.grid_spec import GridSpec, open_grid_dataset, read_grid_spec
from teehr_icechunk.vocabulary import MM_PER_S, TeehrMapping, Variable

logger = logging.getLogger(__name__)

# dynamical.org's forecast dim names -> canonical names
FORECAST_RENAMES = {"init_time": rc.REFERENCE_TIME, "ensemble_member": rc.MEMBER, "valid_time": rc.VALUE_TIME}
TEEHR_MAPPINGS = {
    # The average rate since the previous forecast step (equivalent to mm/s), so named by that interval: GEFS
    # steps 3-hourly to 240 h, then 6-hourly
    "precipitation_surface": TeehrMapping(MM_PER_S, source_units="kg m-2 s-1", variables_by_interval={
        3: Variable(name="rainrate_3hr_mean", long_name="3-Hour Mean Rainfall Rate"),
        6: Variable(name="rainrate_6hr_mean", long_name="6-Hour Mean Rainfall Rate"),
    }),
}


def resolve_stac_icechunk(
    stac_collection_url: str, asset: str = "icechunk", retries: int = 2, retry_delay_seconds: float = 10
) -> tuple[str, str]:
    """The bucket and prefix of a STAC collection's Icechunk asset."""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(stac_collection_url, timeout=30) as response:
                collection = json.load(response)
            break
        except OSError:
            if attempt == retries:
                raise
            time.sleep(retry_delay_seconds)
    href = collection["assets"][asset]["href"]
    if not href.startswith("s3://"):
        raise ValueError(f"Asset '{asset}' of {stac_collection_url} isn't an s3:// href: {href}")
    bucket, _, prefix = href.removeprefix("s3://").partition("/")
    logger.info(f"Reading {href} (license {collection.get('license', 'unknown')}).")
    return bucket, prefix.rstrip("/")


def open_dynamical_grid(
    stac_collection_url: str,
    variable: str,
    *,
    asset: str = "icechunk",
    region: str = "us-west-2",
    endpoint_url: str | None = None,
    branch: str = "main",
    append_dim: str = rc.REFERENCE_TIME,
    fixed_dims: tuple[str, ...] = (rc.MEMBER, rc.LEAD_TIME),
    renames: dict[str, str] | None = None,
    x_dim: str = "longitude",
    y_dim: str = "latitude",
) -> tuple[xr.DataArray, GridSpec]:
    """The collection's variable, lazily opened with canonical dims, and its grid spec.

    ``append_dim`` and ``fixed_dims`` are named after ``renames`` (default ``FORECAST_RENAMES``).
    """
    bucket, prefix = resolve_stac_icechunk(stac_collection_url, asset)
    storage = ic.s3_storage(bucket=bucket, prefix=prefix, region=region, anonymous=True, endpoint_url=endpoint_url)
    # Virtual collections reference public source buckets; their containers are authorized anonymously
    session = gu.open_repo_for_reading(storage).readonly_session(branch=branch)
    logger.info(f"Opened {bucket}/{prefix} at snapshot {session.snapshot_id}.")
    spec = read_grid_spec(session.store, override={
        rc.APPEND_DIM_ATTR: append_dim,
        rc.FIXED_DIMS_ATTR: list(fixed_dims),
        rc.DATA_GROUP_ATTR: "/",
        "renames": FORECAST_RENAMES if renames is None else renames,
    })
    da = open_grid_dataset(session.store, spec)[variable]
    return da.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim), spec
