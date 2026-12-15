"""Virtual datasets of source files: opening them through VirtualiZarr, and their chunk references.

Needs the ``[ingest]`` extra.
"""
import base64
import logging
import struct
import time
import warnings
from typing import Callable

import obstore
import virtualizarr as vz
import xarray as xr
import zarr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import from_url
from virtualizarr import open_virtual_dataset
from virtualizarr.manifests import ChunkManifest, ManifestArray
from virtualizarr.manifests.manifest import MISSING_CHUNK_PATH
from zarr.core.metadata import ArrayV3Metadata

from teehr_icechunk.concurrency import map_blocking, resolve_budget, run_sync, use_process_pool

logger = logging.getLogger(__name__)

# Memory one reference-building worker process may use
REFERENCE_WORKER_MEMORY = 2000 * 1024**2

# Fewest files worth the ~3s per worker startup; measured break-even.
REFERENCE_BUILD_MIN_ITEMS = 32

# Store kwargs whose values are kept out of logs
_SECRET_KWARGS = {"access_key_id", "secret_access_key", "session_token", "service_account_key", "bearer_token"}

def create_objectstore_registry(bucket: str, **kwargs) -> ObjectStoreRegistry:
    """Create an ObjectStoreRegistry for a given bucket.

    Parameters
    ----------
    bucket : str
        The name of the bucket. Must contain the trailing slash (e.g., "s3://my-bucket/"),
        will be added if missing.
    **kwargs : dict
        Additional keyword arguments to pass to from_url.
    """
    bucket_key = bucket if bucket.endswith("/") else f"{bucket}/"
    logged = {k: "<redacted>" if k in _SECRET_KWARGS else v for k, v in kwargs.items()}
    logger.info(f"Creating ObjectStoreRegistry for bucket: {bucket_key} and kwargs: {logged}")
    store = from_url(bucket_key, **kwargs)
    registry = ObjectStoreRegistry({bucket_key: store})
    return registry


def _is_missing(registry: ObjectStoreRegistry, url: str) -> bool:
    """True only if the store confirms the object doesn't exist."""
    store, path = registry.resolve(url)
    try:
        obstore.head(store, path)
    except FileNotFoundError:
        return True
    except Exception:
        return False
    return False


def _open_virtual_safe(
    url: str,
    registry: ObjectStoreRegistry,
    parser: vz.parsers,
    ignore_missing_file: bool,
    ignore_unreadable_file: bool = True,
) -> tuple[xr.Dataset | None, str | None]:
    """Open a virtual dataset, skipping a missing or unreadable file; returns it or the reason it was skipped.

    Runs in worker processes, whose logs don't reach the caller's, so the caller logs the reason.
    """
    try:
        return open_virtual_dataset(url, registry=registry, parser=parser), None
    except Exception as e:
        # Some parsers (e.g. VirtualTIFF) wrap a missing object in their own error, so ask the store
        if isinstance(e, FileNotFoundError) or _is_missing(registry, url):
            if not ignore_missing_file:
                raise
            return None, f"Missing file skipped: {url}"
        if not ignore_unreadable_file:
            raise
        return None, f"Corrupt or unreadable file skipped: {url} ({e})"


# Parsing a file declares each of its variables in Zarr v3 terms; byte strings (e.g. NWM's one-character `crs`)
# warn that their type has no settled v3 spec, once per file. Ingests keep only gridded variables, so none is
# ever stored. Set at import, so the parse workers (which import this module) skip it too.
warnings.filterwarnings("ignore", message=r"The data type \(NullTerminatedBytes", category=zarr.errors.UnstableSpecificationWarning)

# open_virtual_datasets' error when every file was skipped
NO_VIRTUAL_DATASETS = "No virtual datasets were created"


def open_virtual_datasets(
    file_list: list,
    registry: ObjectStoreRegistry,
    parser: vz.parsers,
    ignore_missing_file: bool = True,
    ignore_unreadable_file: bool = True,
    preprocess: Callable[[xr.Dataset, str], xr.Dataset] | None = None,
) -> dict[str, xr.Dataset]:
    """Each file's virtual dataset by URL; files skipped as missing or unreadable are left out.

    Parameters
    ----------
    file_list : list
        A list of file paths to open.
    registry : ObjectStoreRegistry
        The object store registry to use for accessing the files.
    parser : vz.parsers
        The parser to use for reading the files.
    ignore_missing_file : bool, optional
        Whether to skip files that don't exist. Default is True.
    ignore_unreadable_file : bool, optional
        Whether to skip files that exist but can't be opened, including after a network error.
        Default is True; with False, such a file fails the run before anything is written.
    preprocess : Callable[[xr.Dataset, str], xr.Dataset], optional
        Applied to each file's virtual dataset, with its URL.
    """
    # HDF5 parsing holds a global lock, so threads parse one file at a time; big jobs use processes
    budget = resolve_budget(memory_per_process=REFERENCE_WORKER_MEMORY)
    processes = budget.processes if use_process_pool(len(file_list), budget.processes, REFERENCE_BUILD_MIN_ITEMS) else 0
    logger.info(f"Parsing {len(file_list)} file(s) in {processes or budget.io} {'processes' if processes else 'threads'}.")
    started = time.perf_counter()
    done = 0

    def on_complete(_: int, result: tuple[xr.Dataset | None, str | None]) -> None:
        nonlocal done
        done += 1
        if result[1]:
            logger.warning(result[1])
        if done % max(1, len(file_list) // 10) == 0 or done == len(file_list):
            elapsed = time.perf_counter() - started
            logger.info(f"Parsed {done} of {len(file_list)} file(s) in {elapsed:.1f}s ({done / elapsed:.2f} files/s).")

    opened = run_sync(map_blocking(
        _open_virtual_safe,
        file_list,
        workers=budget.io,
        args=(registry, parser, ignore_missing_file, ignore_unreadable_file),
        processes=processes,
        on_complete=on_complete,
    ))
    # Preprocessing runs here, since a source's preprocess may not pickle
    virtual_datasets = {
        url: preprocess(ds, url) if preprocess else ds for (ds, _), url in zip(opened, file_list) if ds is not None
    }
    if len(virtual_datasets) == 0:
        raise ValueError(f"{NO_VIRTUAL_DATASETS}. Check the file list and registry of the source data.")
    logger.info(f"Found {len(virtual_datasets)} virtual datasets from {len(file_list)} files.")
    return virtual_datasets


def create_virtual_xarray_dataset(
    file_list: list,
    registry: ObjectStoreRegistry,
    parser: vz.parsers,
    concat_dim: str,
    ignore_missing_file: bool = True,
    ignore_unreadable_file: bool = True,
    preprocess: Callable[[xr.Dataset, str], xr.Dataset] | None = None,
    **kwargs
) -> xr.Dataset:
    """Create a virtual xarray dataset from a list of files, concatenated along ``concat_dim``.

    See ``open_virtual_datasets`` for the parameters; ``**kwargs`` are passed to xr.concat.
    """
    virtual_datasets = open_virtual_datasets(
        file_list, registry, parser, ignore_missing_file, ignore_unreadable_file, preprocess
    )
    return xr.concat(list(virtual_datasets.values()), dim=concat_dim, **kwargs)


def _without_empty_refs(manifest: ChunkManifest) -> ChunkManifest:
    """``manifest`` with zero-length references marked missing.

    A sparse GeoTIFF doesn't store tiles that hold only nodata, and VirtualTIFF refers to them with length 0. Icechunk
    refuses zero-length chunks, so they are left out and read as the fill value, as GDAL reads them as nodata.
    """
    empty = (manifest._lengths == 0) & (manifest._paths != MISSING_CHUNK_PATH)
    if not empty.any():
        return manifest
    paths = manifest._paths.copy()
    paths[empty] = MISSING_CHUNK_PATH
    return ChunkManifest.from_arrays(
        paths=paths, offsets=manifest._offsets, lengths=manifest._lengths, inlined=manifest._inlined
    )


def align_virtual_fill_values(virtual_ds: xr.Dataset) -> xr.Dataset:
    """Make chunks absent from each virtual data variable's manifest read as its CF _FillValue.

    VirtualiZarr's HDF parser carries HDF5's storage fill (e.g. 0) into fill_value while the
    CF attribute holds the real missing marker (e.g. -999999), so chunks absent from the
    manifest would read as valid data. Mirrors teehr's ``_fix_fill_values`` for kerchunk refs.
    Zero-length references (unstored GeoTIFF tiles) become absent chunks too.
    """
    virtual_ds = virtual_ds.copy()
    for name, var in virtual_ds.data_vars.items():
        if not isinstance(var.data, ManifestArray) or var.dtype.kind not in "fiu":
            continue
        metadata = var.data.metadata.to_dict()
        cf_fill = var.attrs.get("_FillValue", var.attrs.get("missing_value"))
        if cf_fill is not None:
            if isinstance(cf_fill, str):  # float fill attrs are base64-encoded little-endian doubles
                cf_fill = struct.unpack("<d", base64.b64decode(cf_fill))[0]
            metadata["fill_value"] = cf_fill
        virtual_ds[name] = var.copy(data=ManifestArray(
            metadata=ArrayV3Metadata.from_dict(metadata),
            chunkmanifest=_without_empty_refs(var.data.manifest),
        ))
    return virtual_ds
