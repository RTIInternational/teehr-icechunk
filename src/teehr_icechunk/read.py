"""Reading gridded Icechunk repos: the one reader for this package, TEEHR's services and notebooks.

Readers take a repo's shape from its root attributes (``spec/gridded-repo-contract.md``), never from dimension
names. Storage and its credentials are the caller's: these functions take an Icechunk ``Storage`` or a session's
store. Base install only.
"""
from dataclasses import dataclass
from typing import Optional

import icechunk as ic
import numpy as np
import xarray as xr
import zarr

from teehr_icechunk import time_grid as tg
from teehr_icechunk.grid_spec import KNOWN_LAYOUT_VERSIONS, GridSpec, read_grid_spec
from teehr_icechunk.grid_utils import read_data_group, virtual_chunk_credentials
from teehr_icechunk.repo_const import (
    CELL_METHODS_ATTR,
    OVERVIEW_GROUP_PATH,
    STATUS_COORD,
    TIME_STEP_ATTR,
)
from teehr_icechunk.vocabulary import TeehrMapping, mapping_from_attrs

__all__ = [
    "KNOWN_LAYOUT_VERSIONS",
    "GridSpec",
    "RepoInfo",
    "RepoVariable",
    "drop_unwritten",
    "open_data",
    "open_repo",
    "overview_groups",
    "read_data_group",
    "read_grid_spec",
    "repo_info",
    "virtual_chunk_credentials",
    "written_coord_values",
    "written_mask",
]


def open_repo(storage: ic.storage.Storage, virtual_credentials: Optional[dict] = None) -> ic.Repository:
    """Open a repo able to read its virtual chunks (``/references`` data still in the source files).

    Sources are read anonymously, as public buckets allow, unless ``virtual_credentials`` gives the credentials
    arguments for their object stores (e.g. ``access_key_id``, ``secret_access_key``).
    """
    config = ic.Repository.fetch_config(storage)
    containers = (config.virtual_chunk_containers if config else None) or {}
    authorize = {
        prefix: virtual_chunk_credentials(prefix, virtual_credentials or {"anonymous": True}) for prefix in containers
    }
    return ic.Repository.open(storage, authorize_virtual_chunk_access=authorize)


def written_mask(ds: xr.Dataset, dim: str) -> Optional[np.ndarray]:
    """Which slots along ``dim`` hold data: a forecast cycle does if any of its steps does. None without status."""
    status = ds.coords.get(STATUS_COORD)
    if status is None or dim not in status.dims:
        return None
    written = status >= 0
    others = [d for d in status.dims if d != dim]
    return (written.any(others) if others else written).values


def written_coord_values(ds: xr.Dataset, coord_name: str) -> np.ndarray:
    """A coordinate's values without the time-grid slots not yet written; all of them for repos without status."""
    values = ds.coords[coord_name].values
    mask = written_mask(ds, coord_name)
    return values if mask is None else values[mask]


def drop_unwritten(ds: xr.Dataset, dim: str) -> xr.Dataset:
    """``ds`` without the slots along ``dim`` that hold no data (a repo's time grid has one for every step)."""
    mask = written_mask(ds, dim)
    return ds if mask is None else ds.isel({dim: mask})


def open_data(store: ic.IcechunkStore, group: Optional[str] = None, written_only: bool = False,
              **open_kwargs) -> xr.Dataset:
    """The repo's data group (or ``group``) as a lazy Dataset, as stored.

    ``open_kwargs`` go to ``xarray.open_dataset`` (zarr engine, unconsolidated), e.g. ``chunks="auto"`` for dask.
    ``written_only`` keeps only the slots along the append axis that hold data.
    """
    ds = xr.open_dataset(store, group=group or read_data_group(store), **{"engine": "zarr", "consolidated": False,
                                                                           **open_kwargs})
    return drop_unwritten(ds, read_grid_spec(store).append_dim) if written_only else ds


def overview_groups(store: ic.IcechunkStore) -> dict[str, str]:
    """The repo's overview levels, coarsest last: block size (e.g. ``"2"``) -> group path. Empty before any is built."""
    try:
        group = zarr.open_group(store, path=OVERVIEW_GROUP_PATH.strip("/"), mode="r", zarr_format=3)
    except (zarr.errors.GroupNotFoundError, FileNotFoundError):
        return {}
    names = sorted((name for name, _ in group.groups()), key=int)
    return {name: f"{OVERVIEW_GROUP_PATH}/{name}" for name in names}


@dataclass(frozen=True)
class RepoVariable:
    """A data variable as the repo stores it, with its TEEHR mapping when ingest recorded one."""

    name: str
    dims: tuple[str, ...]
    units: Optional[str] = None
    long_name: Optional[str] = None
    cell_methods: Optional[str] = None
    teehr: Optional[TeehrMapping] = None


@dataclass(frozen=True)
class RepoInfo:
    """What a catalog of repos needs to know about one: its grid, shape, variables and the span it holds."""

    spec: GridSpec
    time_step: Optional[str]
    variables: tuple[RepoVariable, ...]
    # The first and last written slots along the append axis; None when nothing is written
    first: Optional[np.datetime64]
    last: Optional[np.datetime64]


def repo_info(store: ic.IcechunkStore) -> RepoInfo:
    """Describe a repo from its metadata and coordinates (no data values are read)."""
    spec = read_grid_spec(store)
    ds = open_data(store, spec.data_group, chunks=None)
    variables = tuple(
        RepoVariable(
            name=str(name), dims=tuple(map(str, var.dims)), units=var.attrs.get("units"),
            long_name=var.attrs.get("long_name"), cell_methods=var.attrs.get(CELL_METHODS_ATTR),
            teehr=mapping_from_attrs(var.attrs),
        )
        for name, var in sorted(ds.data_vars.items())
        if spec.append_dim in var.dims
    )
    written = written_coord_values(ds, spec.append_dim) if spec.append_dim in ds.coords else np.array([])
    return RepoInfo(
        spec=spec,
        time_step=tg.read_root_attrs(store).get(TIME_STEP_ATTR),
        variables=variables,
        first=written.min() if written.size else None,
        last=written.max() if written.size else None,
    )
