"""Parsing GeoTIFFs."""
import icechunk as ic
import numpy as np
import pytest
import xarray as xr

pytest.importorskip("virtual_tiff")


def test_sparse_geotiff_tiles_read_as_nodata(tmp_path):
    """A sparse GeoTIFF leaves out tiles holding only nodata; Icechunk refuses their zero-length references."""
    import rasterio
    from obspec_utils.registry import ObjectStoreRegistry
    from obstore.store import LocalStore
    from rasterio.transform import from_origin
    from virtual_tiff import VirtualTIFF

    from teehr_icechunk import virtual_datasets as vd

    src = tmp_path / "src"
    src.mkdir()
    values = np.full((32, 32), -9999, "f4")
    values[:16, :16] = 1.5
    profile = dict(driver="GTiff", width=32, height=32, count=1, dtype="float32", nodata=-9999, crs="EPSG:4326",
                   transform=from_origin(0, 32, 1, 1), tiled=True, blockxsize=16, blockysize=16, sparse_ok=True)
    with rasterio.open(src / "f.tif", "w", **profile) as dst:
        dst.write(values, 1)

    prefix = f"file://{src}/"
    registry = ObjectStoreRegistry({prefix: LocalStore(str(src))})
    [ds] = vd.open_virtual_datasets([f"{prefix}f.tif"], registry, VirtualTIFF(ifd=0)).values()
    ds = vd.align_virtual_fill_values(ds)

    config = ic.RepositoryConfig.default()
    config.set_virtual_chunk_container(ic.VirtualChunkContainer(prefix, ic.local_filesystem_store(str(src))))
    repo = ic.Repository.create(ic.local_filesystem_storage(str(tmp_path / "repo")), config=config,
                                authorize_virtual_chunk_access={prefix: ic.credentials.LocalFileSystemAccess})
    session = repo.writable_session("main")
    ds.vz.to_icechunk(session.store)
    session.commit("sparse tiff")

    read = xr.open_zarr(repo.readonly_session("main").store, consolidated=False)
    [name] = read.data_vars
    got = read[name].values.squeeze()
    assert np.all(got[:16, :16] == 1.5)
    assert np.isnan(got[16:, :]).all() and np.isnan(got[:, 16:]).all()
