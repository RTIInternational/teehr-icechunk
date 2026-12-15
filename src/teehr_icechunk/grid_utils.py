import xarray as xr
import icechunk as ic
import zarr
import logging
import os


from teehr_icechunk.repo_const import DATA_GROUP_ATTR, DATA_GROUP_PATH

logger = logging.getLogger(__name__)


# Object store config for each virtual chunk container URL scheme
_VIRTUAL_STORES = {
    "http": ic.storage.http_store,
    "https": ic.storage.http_store,
    "s3": ic.storage.s3_store,
    "gs": ic.storage.gcs_store,
    "gcs": ic.storage.gcs_store,
}


def build_icechunk_s3_storage(bucket: str, prefix: str, **kwargs) -> ic.storage.Storage:
    """Build an IceChunk S3 storage object, injecting local S3 connection options from the environment when present.

    Parameters
    ----------
    bucket : str
        The S3 bucket name.
    prefix : str
        The key prefix within the bucket.
    **kwargs : dict
        Additional keyword arguments passed to ``ic.s3_storage``. If ``endpoint_url`` is
        not provided and ``REMOTE_CATALOG_S3_ENDPOINT`` is set, that value is used along
        with ``allow_http=True`` and ``force_path_style=True``.
    """
    # Inject the local S3 endpoint from env when not explicitly provided
    endpoint = os.environ.get("REMOTE_CATALOG_S3_ENDPOINT")
    if "endpoint_url" not in kwargs and endpoint:
        kwargs.setdefault("endpoint_url", endpoint)
        kwargs.setdefault("allow_http", True)
        kwargs.setdefault("force_path_style", True)
    return ic.s3_storage(bucket=bucket, prefix=prefix, **kwargs)


def _resolve_virtual_chunk_credentials(
    url_prefix: str,
    credentials_kwargs: dict = {"anonymous": True}
) -> ic.Credentials | None:
    """Resolve credentials for a virtual chunk container based on the URL prefix.

    Pass credentials_kwargs to override s3 or gcs defaults. Current defaults are anonymous
    access for both s3 and gcs. These give the Icechunk repo access to the source
    data virtually.
    """
    scheme = url_prefix.split("://", 1)[0]
    if scheme in ("http", "https"):
        return ic.credentials.HttpAccess
    if scheme == "file":
        return ic.credentials.LocalFileSystemAccess
    if scheme in ("gs", "gcs"):
        return ic.Credentials.Gcs(ic.credentials.gcs_credentials(**credentials_kwargs))
    if scheme == "s3":
        return ic.Credentials.S3(ic.credentials.s3_credentials(**credentials_kwargs))
    return None


def _virtual_chunk_store(url_prefix: str, **kwargs) -> ic.storage.ObjectStoreConfig:
    """Return the object store config for a virtual chunk container, from the URL scheme."""
    scheme = url_prefix.split("://", 1)[0]
    if scheme not in _VIRTUAL_STORES:
        raise ValueError(f"Unsupported source URL scheme '{scheme}' in {url_prefix}")
    return _VIRTUAL_STORES[scheme](**kwargs)


def configure_icechunk_s3_repo(
    source_bucket: str,
    dest_bucket: str,
    prefix: str,
    vc_credentials_kwargs: dict | None = None,
    vc_store_kwargs: dict | None = None,
    manifest_split: tuple[str, int] | None = None,
    **kwargs
) -> ic.repository.Repository:
    """Configure an IceChunk S3 repository with a virtual chunk container.

    The virtual chunk container allows virtualized writes to the repo (ie., VirtualiZarr)

    Parameters
    ----------
    source_bucket : str
        The source bucket or base URL for the virtual chunk container (e.g., "https://climate.arizona.edu").
    dest_bucket : str
        The destination S3 bucket for the IceChunk repository (e.g., "warehouse").
    prefix : str
        The prefix within the destination bucket where the data is stored.
    vc_credentials_kwargs : dict, optional
        Credentials for reading the source (e.g., access_key_id, secret_access_key). Anonymous if empty.
        Given only when opening the repository; never saved in its config.
    vc_store_kwargs : dict, optional
        Options for the source's object store config (e.g., region).
    manifest_split : tuple[str, int], optional
        (dimension, steps): split every array's manifests every ``steps`` along ``dimension``, so a commit
        rewrites only the manifests it touches. Applies only when the repository is created.
    **kwargs : dict
        Additional keyword arguments to pass to the s3_storage function.
    """

    storage = build_icechunk_s3_storage(
        bucket=dest_bucket,
        prefix=prefix,
        **kwargs
    )
    logger.info(
        f"Configuring IceChunk S3 repository for bucket: {dest_bucket}, prefix: {prefix}"
    )
    if ic.Repository.exists(storage):
        config = ic.Repository.fetch_config(storage)
        if config is None:
            config = ic.config.RepositoryConfig.default()
    else:
        config = ic.config.RepositoryConfig.default()

    url_prefix = source_bucket if source_bucket.endswith("/") else f"{source_bucket}/"
    container = ic.virtual.VirtualChunkContainer(
        url_prefix=url_prefix,
        store=_virtual_chunk_store(url_prefix, **(vc_store_kwargs or {}))
    )
    config.set_virtual_chunk_container(container)
    vc_credentials = _resolve_virtual_chunk_credentials(url_prefix, vc_credentials_kwargs or {"anonymous": True})

    if ic.Repository.exists(storage):
        logger.info(f"Existing IceChunk repository found at bucket: {dest_bucket}, prefix: {prefix}. Opening repository.")
        repo = ic.Repository.open(
            storage,
            config=config,
            authorize_virtual_chunk_access={url_prefix: vc_credentials}
        )
    else:
        logger.info(f"No existing IceChunk repository found at bucket: {dest_bucket}, prefix: {prefix}. Creating new repository.")
        if manifest_split is not None:
            dim, steps = manifest_split
            config.manifest = ic.ManifestConfig(splitting=ic.ManifestSplittingConfig.from_dict(
                {ic.ManifestSplitCondition.AnyArray(): {ic.ManifestSplitDimCondition.DimensionName(dim): steps}}
            ))
        repo = ic.Repository.create(
            storage,
            config=config,
            authorize_virtual_chunk_access={url_prefix: vc_credentials}
        )
    repo.save_config()
    logger.info(f"IceChunk repository configured at bucket: {dest_bucket}, prefix: {prefix}")
    return repo


def write_data_group(store: ic.IcechunkStore, group_path: str) -> bool:
    """Record ``group_path`` as the repo's data group, for readers; True if that changed it."""
    root = zarr.open_group(store, mode="a", zarr_format=3)
    if root.attrs.get(DATA_GROUP_ATTR) == group_path:
        return False
    root.attrs[DATA_GROUP_ATTR] = group_path
    return True


def read_data_group(store: ic.IcechunkStore) -> str:
    """The repo's data group: ``/references`` or ``/data`` (repos built before it was recorded)."""
    try:
        attrs = zarr.open_group(store, mode="r", zarr_format=3).attrs
    except (zarr.errors.GroupNotFoundError, FileNotFoundError):
        return DATA_GROUP_PATH
    return attrs.get(DATA_GROUP_ATTR, DATA_GROUP_PATH)


def open_repo_for_reading(storage: ic.storage.Storage, vc_credentials_kwargs: dict | None = None) -> ic.Repository:
    """Open a repo with read access to its virtual chunk containers, anonymous unless credentials are given."""
    config = ic.Repository.fetch_config(storage)
    containers = config.virtual_chunk_containers if config else {}
    authorize = {
        prefix: _resolve_virtual_chunk_credentials(prefix, vc_credentials_kwargs or {"anonymous": True})
        for prefix in (containers or {})
    }
    return ic.Repository.open(storage, authorize_virtual_chunk_access=authorize)


def create_encoding_config(
    dataset: xr.Dataset,
    append_dim: str,
    chunk_size: int = 512,
    num_shard_chunks: int = 30,
    time_chunk_size: int = 1,
    compression: str = "zstd",
    compression_level: int = 3,
    shuffle: str = "shuffle",
    fixed_dims: tuple[str, ...] = (),
) -> dict:
    """Create an encoding configuration for writing a dataset to IceChunk.

    Data variables receive chunk/shard/compression encoding.  Non-dimension
    coordinates (e.g. ``spatial_ref`` / CRS grids) are written unchunked.

    Datasets are written numpy-backed (no dask), so this encoding is the only
    thing that determines the on-disk chunk layout — there is no separate
    re-chunking step to keep in sync.  Note it applies only on the initial
    write; appends reuse the existing array metadata.

    Parameters
    ----------
    dataset : xr.Dataset
        The dataset to create encoding for.
    append_dim : str
        The dimension used for appending (e.g. "time").  Inner chunks along
        this dimension hold ``time_chunk_size`` steps; shards pack ``num_shard_chunks`` of them.
    chunk_size : int
        Inner chunk size for all spatial dimensions (default 512).
    num_shard_chunks : int
        Number of inner chunks to group into a single shard along ``append_dim``, or along the
        lead axis for forecasts (default 30).
    time_chunk_size : int
        Steps per inner chunk along ``append_dim``, or leads per inner chunk for forecasts (default 1).
    compression : str
        Compression algorithm to use (default "zstd").
    compression_level : int
        Compression level (default 3).
    shuffle : str
        Whether to apply the byte-shuffle filter before compression (default "shuffle").
    fixed_dims : tuple[str, ...]
        A forecast's axes after ``append_dim``, e.g. ``("member", "lead_time")``. Each shard then
        holds one cycle and member and a block of leads (the last fixed dim), so a cycle's writes
        never touch another cycle's shards.
    """
    # Steps are chunked and sharded along the append axis, or along the lead axis for forecasts
    step_dim = fixed_dims[-1] if fixed_dims else append_dim
    single = {append_dim, *fixed_dims} - {step_dim}
    encoding_config = {}
    for var in dataset.data_vars:
        dims = dataset[var].dims
        chunks = tuple(time_chunk_size if d == step_dim else 1 if d in single else chunk_size for d in dims)
        shards = tuple(time_chunk_size * num_shard_chunks if d == step_dim else 1 if d in single else chunk_size for d in dims)
        encoding_config[var] = {
            "chunks": chunks,
            "shards": shards,
            "compressors": {
                "name": "blosc",
                "configuration": {
                    "cname": compression,
                    "clevel": compression_level,
                    "shuffle": shuffle
                }
            }
        }
    # Non-dimension coordinates (e.g. spatial_ref/CRS) are written unchunked
    for coord in dataset.coords:
        if coord not in dataset.dims:
            encoding_config[coord] = {"chunks": None}

    return encoding_config


def spatial_transform(ds: xr.Dataset) -> list[float]:
    """GeoZarr ``spatial:transform`` of a regular grid: pixel size and the outer corner of the first pixel.

    Its dims come from the ``spatial:dimensions`` attr (``[y, x]``) that ingest writes.
    """
    y_dim, x_dim = ds.attrs["spatial:dimensions"]
    x, y = ds[x_dim].values, ds[y_dim].values
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    return [dx, 0.0, float(x[0]) - dx / 2, 0.0, dy, float(y[0]) - dy / 2]


def restore_grid_mapping_attrs(ds: xr.Dataset) -> xr.Dataset:
    """Move each variable's ``grid_mapping`` from encoding back to attrs.

    Opening with ``decode_coords="all"`` moves it into encoding, which an explicit write encoding
    replaces, so a copy would lose its link to the CRS coordinate.
    """
    for var in ds.data_vars:
        if "grid_mapping" in ds[var].encoding:
            ds[var].attrs["grid_mapping"] = ds[var].encoding.pop("grid_mapping")
    return ds


def open_zarr_group(
    store: ic.storage.ObjectStoreConfig,
    group_path: str,
    decode_coords: str = "all",
    consolidated: bool = False
) -> xr.Dataset:
    """Open a Zarr group from the IceChunk repository.

    Parameters
    ----------
    store : ic.storage.ObjectStoreConfig
        The IceChunk storage configuration.
    group_path : str
        The group path in the IceChunk repository to open.
    decode_coords : str, optional
        Controls which variables are set as coordinate variables.
    consolidated : bool, optional
        Whether to use consolidated metadata (default is False).

    Returns
    -------
    xr.Dataset
        The opened Xarray dataset.
    """
    logger.info(
        f"Opening Zarr group at {group_path} from IceChunk repository with decode_coords={decode_coords} and consolidated={consolidated}."
    )
    return xr.open_zarr(
        store=store,
        group=group_path,
        consolidated=consolidated,
        decode_coords=decode_coords
    )
