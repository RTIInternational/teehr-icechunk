"""The snow sources' listings, credentials and preprocessing, without network access."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from teehr_icechunk import time_grid as tg
from teehr_icechunk.repo_const import STATUS_COORD, STATUS_MEANINGS
from teehr_icechunk.sources import snow


def _ua_row(day: str, status: str, modified: str) -> str:
    name = f"UA_SWE_Depth_4km_v1_{day}_{status}.nc"
    return f'<a href="{name}">{name}</a></td><td align="right">{modified} </td>\n'


@pytest.fixture
def ua(monkeypatch):
    """UA SWANN whose water-year directories are the given HTML; a missing year reads as unpublished."""
    pages = {}
    monkeypatch.setattr(snow.UASwan4km, "_directory", lambda self, wy: pages.get(wy))
    return pages


def test_ua_lists_the_most_final_variant_of_each_day(ua):
    ua[2025] = "".join([
        _ua_row("20250101", "early", "2025-01-02 06:00"),
        _ua_row("20250101", "stable", "2025-06-01 06:00"),
        _ua_row("20250101", "provisional", "2025-02-01 06:00"),
        _ua_row("20250102", "early", "2025-01-03 06:00"),
        _ua_row("20250103", "provisional", "2025-02-02 06:00"),
        _ua_row("20250110", "stable", "2025-06-01 06:00"),  # past the range
    ])
    listing = snow.UASwan4km().list_files(datetime(2025, 1, 1), datetime(2025, 1, 5))
    assert list(listing.index) == list(pd.date_range("2025-01-01", periods=3))
    assert list(listing[STATUS_COORD]) == ["stable", "early", "provisional"]
    assert listing["url"].iloc[0].endswith("/DailyData_4km/WY2025/UA_SWE_Depth_4km_v1_20250101_stable.nc")
    assert listing["last_modified"].iloc[0] == pd.Timestamp("2025-06-01 06:00")

    # Only the allowed variants; a water year not published yet is skipped
    listing = snow.UASwan4km(status=["stable"]).list_files(datetime(2025, 1, 1), datetime(2025, 10, 5))
    assert list(listing.index) == [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-10")]


def test_ua_status_upgrade_is_picked_up_by_upsert(ua):
    """A day stored as provisional is rewritten under upsert once its stable file appears, and kept under append."""
    day = pd.Timestamp("2025-01-01")
    stored = pd.DataFrame(
        {STATUS_COORD: [STATUS_MEANINGS.index("provisional")], "source_last_modified": [pd.Timestamp("2025-02-01 06:00")]},
        index=pd.DatetimeIndex([day], name="time"),
    )
    ua[2025] = _ua_row("20250101", "provisional", "2025-02-01 06:00")
    listing = snow.UASwan4km().list_files(day, day)
    assert tg.select_source_steps(listing, stored, "upsert").empty

    ua[2025] += _ua_row("20250101", "stable", "2025-06-01 06:00")
    listing = snow.UASwan4km().list_files(day, day)
    assert tg.select_source_steps(listing, stored, "append").empty
    assert list(tg.select_source_steps(listing, stored, "upsert")[STATUS_COORD]) == ["stable"]


def test_ua_preprocess_records_the_files_status():
    ds = xr.Dataset({"SWE": (("time",), [1.0])}, coords={"time": [pd.Timestamp("2025-01-01")]})
    out = snow.UASwan4km().preprocess(ds, "https://x/WY2025/UA_SWE_Depth_4km_v1_20250101_provisional.nc")
    assert int(out[STATUS_COORD].values[0]) == STATUS_MEANINGS.index("provisional")


@pytest.fixture
def local_bucket(tmp_path, monkeypatch):
    """Point a source class at a local folder, without keys; returns touch(path)."""
    def point(cls):
        monkeypatch.setattr(cls, "source_bucket", f"file://{tmp_path}")
        monkeypatch.setattr(cls, "store_kwargs", {})
        monkeypatch.setattr(cls, "credentials", lambda self: {})

    def touch(path):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(b"")

    return point, touch


def test_isnobal_lists_its_domains_files_by_water_year(local_bucket):
    point, touch = local_bucket
    point(snow.ISnobal)
    for path in (
        "nrcs/shared/boise/wy2024/run20240930/specific_mass_2024-09-30T23:00:00.tif",
        "nrcs/shared/boise/wy2025/run20241001/specific_mass_2024-10-01T23:00:00.tif",
        "nrcs/shared/boise/wy2025/run20241001/thickness_2024-10-01T23:00:00.tif",  # another variable
        "nrcs/shared/tuolumne/wy2023/run20230101/specific_mass_2023-01-01T23:00:00.tif",  # another domain
    ):
        touch(path)
    source = snow.ISnobal(domain="boise")
    listing = source.list_files(datetime(2024, 9, 30), datetime(2024, 10, 1))
    assert list(listing.index) == [pd.Timestamp("2024-09-30T23:00"), pd.Timestamp("2024-10-01T23:00")]
    assert listing["url"].iloc[1].endswith("/boise/wy2025/run20241001/specific_mass_2024-10-01T23:00:00.tif")
    assert (listing[STATUS_COORD] == "stable").all() and listing["last_modified"].dt.tz is None
    assert source.time_origin() == pd.Timestamp("2023-10-01T23:00")
    assert source.repo_name() == "isnobal_boise"
    with pytest.raises(ValueError, match="No water years"):
        snow.ISnobal(domain="missing").time_origin()


def test_cu_swe_lists_its_daily_files(local_bucket):
    point, touch = local_bucket
    point(snow.CUSwe)
    with pytest.raises(ValueError, match="No CU-SWE files"):
        snow.CUSwe().time_origin()
    for day in ("20260301", "20260302", "20260305"):
        touch(f"NRT/WW_phvrcn_{day}_fscamsk_clp.tif")
    touch("NRT/README.txt")
    source = snow.CUSwe()
    listing = source.list_files(datetime(2026, 3, 2), datetime(2026, 3, 10))
    assert list(listing.index) == [pd.Timestamp("2026-03-02"), pd.Timestamp("2026-03-05")]
    assert source.time_origin() == pd.Timestamp("2026-03-01")


@pytest.mark.parametrize("cls, kwargs, url, time", [
    (snow.ISnobal, {"domain": "boise"}, "s3://b/boise/wy2025/run20241001/specific_mass_2024-10-01T23:00:00.tif",
     "2024-10-01T23:00"),
    (snow.CUSwe, {}, "s3://b/NRT/WW_phvrcn_20260301_fscamsk_clp.tif", "2026-03-01"),
])
def test_geotiff_preprocess_names_the_band_and_its_time(cls, kwargs, url, time):
    source = cls(**kwargs)
    ds = xr.Dataset({"0": (("y", "x"), np.ones((2, 3), "float32"))})
    out = source.preprocess(ds, url)
    var = source.ingest_variables()[0]
    assert list(out.data_vars) == [var] and list(out.time.to_index()) == [pd.Timestamp(time)]
    assert out[var].attrs["units"] == source.teehr_mappings()[var].source_units
    assert int(out[STATUS_COORD].values[0]) == STATUS_MEANINGS.index("stable")


def test_status_must_be_known():
    with pytest.raises(ValueError, match="status must be one of"):
        snow.CUSwe(status="final")


def test_teehr_mappings():
    ua = snow.UASwan4km().teehr_mappings()
    assert (ua["SWE"].variable.name, ua["DEPTH"].variable.name, ua["SWE"].unit.name) == (
        "swe_daily_inst", "depth_daily_inst", "mm"
    )
    cu = snow.CUSwe().teehr_mappings()["SWE"]
    assert (cu.scale, cu.source_units) == (1000.0, "m")
    assert snow.ISnobal(domain="boise").teehr_mappings()["specific_mass"].source_units == "kg m-2"


def test_private_sources_read_keys_from_the_environment(monkeypatch):
    monkeypatch.delenv("CU_SWE_AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.setenv("CU_SWE_AWS_SECRET_ACCESS_KEY", "secret")
    with pytest.raises(KeyError, match="CU_SWE_AWS_ACCESS_KEY_ID"):
        snow.CUSwe().credentials()
    monkeypatch.setenv("CU_SWE_AWS_ACCESS_KEY_ID", "id")
    assert snow.CUSwe().credentials() == {"access_key_id": "id", "secret_access_key": "secret"}
    monkeypatch.setenv("M3WORKS_AWS_ACCESS_KEY_ID", "m3")
    monkeypatch.setenv("M3WORKS_AWS_SECRET_ACCESS_KEY", "m3s")
    assert snow.ISnobal(domain="boise").credentials()["access_key_id"] == "m3"
