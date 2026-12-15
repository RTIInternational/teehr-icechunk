"""AORC and dynamical.org openers, on local stand-ins for their sources."""
import io
import json

import icechunk as ic
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from obstore.store import LocalStore

from teehr_icechunk import repo_const as rc
from teehr_icechunk.sources import aorc, dynamical


@pytest.fixture
def aorc_year(tmp_path, monkeypatch):
    """A 2021 store laid out like NOAA's: Zarr v2, int16 with a scale_factor, chunked in time."""
    raw = np.arange(10 * 4 * 5, dtype="int16").reshape(10, 4, 5)
    ds = xr.Dataset(
        {"APCP_surface": (("time", "latitude", "longitude"), raw,
                          {"scale_factor": 0.1, "units": "kg/m^2", "long_name": "Total Precipitation"})},
        coords={
            "time": pd.date_range("2021-01-01", periods=10, freq="h"),
            "latitude": np.linspace(25.0, 25.03, 4), "longitude": np.linspace(-125.0, -124.96, 5),
        },
    )
    ds.APCP_surface.encoding = {"chunks": (6, 2, 5), "dtype": "int16"}
    ds.to_zarr(tmp_path / "2021.zarr", zarr_format=2, consolidated=True)
    # An empty directory for missing years, so a head reports the object missing as S3 does
    monkeypatch.setattr(aorc, "_year_store", lambda year: LocalStore(tmp_path / f"{year}.zarr", mkdir=True))
    return raw


def test_aorc_year_decodes_lazily_to_float32_with_crs(aorc_year):
    da = aorc.open_aorc_year(2021, "APCP_surface")
    assert da.dtype == np.float32
    assert da.encoding["chunks"] == (6, 2, 5)  # the read plan follows the stored chunks
    assert da.rio.crs.to_epsg() == 4326
    np.testing.assert_allclose(da.isel(time=7).values, aorc_year[7] * 0.1, rtol=1e-6)


def test_aorc_available_years_skip_missing_stores(aorc_year):
    assert aorc.available_years(2020, 2022) == [2021]


def test_aorc_mapping_matches_stored_units(aorc_year):
    da = aorc.open_aorc_year(2021, "APCP_surface")
    aorc.TEEHR_MAPPINGS["APCP_surface"].check_units("APCP_surface", da.attrs["units"])


def test_stac_asset_resolves_to_bucket_and_prefix(monkeypatch):
    collection = {"license": "CC-BY-4.0", "assets": {"icechunk": {"href": "s3://bucket/some/prefix/"}}}
    monkeypatch.setattr(dynamical.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(json.dumps(collection).encode()))
    assert dynamical.resolve_stac_icechunk("https://example.org/collection.json") == ("bucket", "some/prefix")


def test_stac_lookup_retries(monkeypatch):
    calls = []

    def flaky(url, timeout):
        calls.append(url)
        if len(calls) < 2:
            raise OSError("reset")
        return io.BytesIO(json.dumps({"assets": {"icechunk": {"href": "s3://b/p"}}}).encode())

    monkeypatch.setattr(dynamical.urllib.request, "urlopen", flaky)
    assert dynamical.resolve_stac_icechunk("https://example.org/c.json", retry_delay_seconds=0) == ("b", "p")
    assert len(calls) == 2


def test_dynamical_repo_opens_with_canonical_dims(tmp_path, monkeypatch):
    """A GEFS-like repo (init_time, ensemble_member, timedelta lead_time) opens with canonical forecast dims."""
    shape = (2, 3, 4, 3, 5)
    ds = xr.Dataset(
        {"precipitation_surface": (("init_time", "ensemble_member", "lead_time", "latitude", "longitude"),
                                   np.random.default_rng(0).random(shape).astype("float32"), {"units": "kg m-2 s-1"})},
        coords={
            "init_time": pd.date_range("2026-10-01", periods=2, freq="D"),
            "ensemble_member": np.arange(3),
            "lead_time": pd.to_timedelta([0, 3, 6, 9], unit="h"),
            "latitude": [40.0, 39.75, 39.5], "longitude": np.linspace(-100.0, -99.0, 5),
        },
    ).rio.write_crs("EPSG:4326")
    repo = ic.Repository.create(ic.local_filesystem_storage(str(tmp_path / "repo")))
    session = repo.writable_session("main")
    ds.precipitation_surface.encoding["chunks"] = (1, 3, 2, 3, 5)
    ds.to_zarr(session.store, zarr_format=3, consolidated=False)
    session.commit("gefs-like")

    monkeypatch.setattr(dynamical, "resolve_stac_icechunk", lambda url, asset: ("bucket", "prefix"))
    monkeypatch.setattr(dynamical.ic, "s3_storage", lambda **kwargs: ic.local_filesystem_storage(str(tmp_path / "repo")))
    da, spec = dynamical.open_dynamical_grid("https://example.org/collection.json", "precipitation_surface")
    assert da.dims == (rc.REFERENCE_TIME, rc.MEMBER, rc.LEAD_TIME, "latitude", "longitude")
    assert spec.fixed_dims == (rc.MEMBER, rc.LEAD_TIME) and spec.data_group == "/"
    assert da[rc.LEAD_TIME].values.tolist() == [0, 3, 6, 9]
    assert da.encoding["chunks"] == (1, 3, 2, 3, 5)
    assert da.rio.crs.to_epsg() == 4326
    dynamical.TEEHR_MAPPINGS["precipitation_surface"].check_units("precipitation_surface", da.attrs["units"])
