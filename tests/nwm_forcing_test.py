"""NWM catalog and forcing source: configurations, listings, time grid and version checks."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from teehr_icechunk import repo_const as rc
from teehr_icechunk.sources.nwm import catalog
from teehr_icechunk.sources.nwm.forcing import NWMForcing, from_url
from teehr_icechunk.grid_utils import _virtual_chunk_store

GCS, S3 = "gs://national-water-model", "s3://noaa-nwm-pds"


def _stub_listing(monkeypatch, keys, bucket=GCS, modified=pd.Timestamp("2026-09-22T03:00")):
    """Stub the bucket's day listings with ``keys``, recording the days asked."""
    asked = {}

    def list_days(self, record, first, last):
        asked.update(first=first, last=last)
        return {f"{bucket}/{key}": modified for key in keys}

    monkeypatch.setattr(NWMForcing, "_list_days", list_days)
    return asked


def _analysis_keys(cycles, tm=2, name="forcing_analysis_assim", domain="conus"):
    return [f"nwm.{c:%Y%m%d}/{name}/nwm.t{c:%H}z.analysis_assim.forcing.tm{tm:02d}.{domain}.nc" for c in cycles]


# --- Catalog ---

def test_versions_follow_each_other():
    assert catalog.version_end("nwm30") == catalog.VERSIONS["nwm31"].first_cycle
    assert catalog.version_end("nwm21") == catalog.version_end("nwm22") == catalog.VERSIONS["nwm30"].first_cycle
    assert catalog.version_end("nwm31") is None


def test_configurations_by_version():
    assert catalog.configuration("nwm31", "forcing_medium_range_blend").leads == tuple(range(1, 241))
    assert catalog.configuration("nwm12", "forcing_short_range").cycle_hours == tuple(range(24))
    assert catalog.configuration("nwm22", "forcing_analysis_assim_extend").cycle_hours == (16,)
    for version, name in [("nwm22", "forcing_medium_range_blend"), ("nwm20", "forcing_analysis_assim_alaska"),
                          ("nwm31", "short_range"), ("nwm31", "medium_range_mem1"), ("nwm40", "forcing_short_range")]:
        with pytest.raises(ValueError):
            catalog.configuration(version, name)


@pytest.mark.parametrize("name, file", [
    ("forcing_analysis_assim_hawaii", "nwm.t05z.analysis_assim.forcing.tm02.hawaii.nc"),
    ("forcing_medium_range_blend", "nwm.t06z.medium_range_blend.forcing.f240.conus.nc"),
])
def test_file_pattern_matches_the_buckets_names(name, file):
    match = catalog.configuration("nwm31", name).file_pattern.search(f"{GCS}/nwm.20261210/{name}/{file}")
    assert match is not None and match.group(1) == "20261210"
    assert catalog.configuration("nwm31", "forcing_analysis_assim").file_pattern.search(
        f"{GCS}/nwm.20261210/{name}/{file}") is None


def test_cycles_must_be_the_versions():
    record = catalog.configuration("nwm30", "forcing_analysis_assim_hawaii")
    catalog.check_cycles(record, datetime(2023, 9, 19, 12), datetime(2026, 8, 17, 23))
    with pytest.raises(ValueError, match="aren't all nwm30"):
        catalog.check_cycles(record, datetime(2023, 9, 19, 11), datetime(2023, 9, 20))
    with pytest.raises(ValueError, match="aren't all nwm30"):
        catalog.check_cycles(record, datetime(2026, 8, 17), datetime(2026, 8, 18))
    with pytest.raises(ValueError, match="before the start"):
        catalog.check_cycles(record, datetime(2024, 1, 2), datetime(2024, 1, 1))


def test_mixed_cycles_are_refused():
    """CONUS forcing analyses mix v2.2 reruns into v3.0's first cycles; after them the version reads cleanly."""
    record = catalog.configuration("nwm30", "forcing_analysis_assim")
    with pytest.raises(ValueError, match="start after 2023-09-20 05:00"):
        catalog.check_cycles(record, datetime(2023, 9, 19, 12), datetime(2023, 9, 21))
    with pytest.raises(ValueError, match="reruns"):
        catalog.check_cycles(record, datetime(2023, 9, 20, 5), datetime(2023, 9, 21))
    catalog.check_cycles(record, datetime(2023, 9, 20, 6), datetime(2023, 9, 21))


def test_file_versions():
    url = f"{GCS}/nwm.20260818/forcing_analysis_assim/nwm.t03z.analysis_assim.forcing.tm02.conus.nc"
    catalog.check_file_version("nwm31", {"NWM_version_number": "v3.1"}, url)
    catalog.check_file_version("nwm12", {}, url)  # v1.2 forcing files carry no version
    catalog.check_file_version("nwm12", {"model_version": "NWM 1.2"}, url)
    # A v3.0 rerun in v3.1's first day is kept; a day later, or another version, it isn't
    catalog.check_file_version("nwm31", {"NWM_version_number": "v3.0"}, url)
    with pytest.raises(ValueError, match="is NWM v3.0, not nwm31"):
        catalog.check_file_version("nwm31", {"NWM_version_number": "v3.0"}, url.replace("20260818", "20260819"))
    with pytest.raises(ValueError, match="is NWM v2.2, not nwm31"):
        catalog.check_file_version("nwm31", {"NWM_version_number": "v2.2"}, url)
    # v2.2 reruns in v3.0's first day are the outgoing version (v2.1 and v2.2 are one)
    catalog.check_file_version("nwm30", {"NWM_version_number": "v2.2"}, url.replace("20260818", "20230919").replace("t03z", "t14z"))
    catalog.check_file_version("nwm22", {"NWM_version_number": "v2.1"}, url)


# --- Source ---

def test_analysis_listing_valid_times(monkeypatch):
    """Valid time is the file's cycle hour minus its tm hour, in the chosen bucket; duplicate valid times raise."""
    for bucket in (GCS, S3):
        keys = _analysis_keys(pd.date_range("2026-09-22", periods=2, freq="h"), tm=0)
        _stub_listing(monkeypatch, keys, bucket)
        listing = NWMForcing(bucket=bucket, t_minus_hours=[0]).list_files(
            pd.Timestamp("2026-09-22"), pd.Timestamp("2026-09-22T01:00"))
        assert list(listing.index) == [pd.Timestamp("2026-09-22T00:00"), pd.Timestamp("2026-09-22T01:00")]
        assert list(listing["url"]) == [f"{bucket}/{key}" for key in keys]
        assert (listing["status"] == "stable").all()
        assert (listing["last_modified"] == pd.Timestamp("2026-09-22T03:00")).all()

    # tm01 of the 01z cycle is the same valid time as tm00 of the 00z cycle
    keys = [*_analysis_keys([pd.Timestamp("2026-09-22T00")], tm=0), *_analysis_keys([pd.Timestamp("2026-09-22T01")], tm=1)]
    _stub_listing(monkeypatch, keys)
    with pytest.raises(ValueError, match="more than one file"):
        NWMForcing(t_minus_hours=[0, 1]).list_files(pd.Timestamp("2026-09-22"), pd.Timestamp("2026-09-22T01:00"))


def test_analysis_listing_window_is_in_valid_times(monkeypatch):
    """The range is valid times: tm02 files come from cycles 2 h later, other lookbacks and cycles outside are dropped,
    so segments of consecutive ranges list every hour once."""
    start, end = pd.Timestamp("2026-10-16T18:00"), pd.Timestamp("2026-10-16T21:00")
    cycles = pd.date_range(start - pd.Timedelta("1h"), end + pd.Timedelta("3h"), freq="h")
    asked = _stub_listing(monkeypatch, _analysis_keys(cycles) + _analysis_keys(cycles, tm=1))
    listing = NWMForcing().list_files(start, end)
    assert (asked["first"], asked["last"]) == (start + pd.Timedelta("2h"), end + pd.Timedelta("2h"))
    assert list(listing.index) == list(pd.date_range(start, end, freq="h"))
    assert listing["url"].str.contains("tm02").all()


def test_listing_refuses_unexpected_names_and_empty_ranges(monkeypatch):
    _stub_listing(monkeypatch, ["nwm.20260922/forcing_analysis_assim/nwm.t00z.analysis_assim.forcing.tm02.conus.nc.json"])
    with pytest.raises(ValueError, match="Unexpected NWM file name"):
        NWMForcing().list_files(pd.Timestamp("2026-09-21T22:00"), pd.Timestamp("2026-09-21T23:00"))
    _stub_listing(monkeypatch, [])
    with pytest.raises(ValueError, match="No nwm31_forcing_analysis_assim files"):
        NWMForcing().list_files(pd.Timestamp("2026-09-21T22:00"), pd.Timestamp("2026-09-21T23:00"))


def test_listing_checks_the_version_and_bucket(monkeypatch):
    _stub_listing(monkeypatch, [])
    with pytest.raises(ValueError, match="aren't all nwm31"):
        NWMForcing().list_files(pd.Timestamp("2026-08-17T20:00"), pd.Timestamp("2026-08-18T20:00"))
    with pytest.raises(ValueError, match="2025-01-01 onward"):
        NWMForcing(nwm_version="nwm30", bucket=S3).list_files(pd.Timestamp("2024-12-31"), pd.Timestamp("2025-01-01"))


def test_day_listing_keeps_the_configurations_output(monkeypatch):
    """One listing per day of the configuration's directory; a day without files raises unless missing files are
    ignored."""
    listed = {
        "nwm.20260922/forcing_analysis_assim/": ["nwm.t00z.analysis_assim.forcing.tm02.conus.nc", "README"],
        "nwm.20260923/forcing_analysis_assim/": [],
    }

    def fake_list(store, prefix):
        modified = pd.Timestamp("2026-09-22T03:00", tz="UTC")
        return [[{"path": f"{prefix}{name}", "last_modified": modified} for name in listed[prefix]]]

    monkeypatch.setattr("teehr_icechunk.sources.nwm.forcing.obstore.list", fake_list)
    source = NWMForcing()
    found = source._list_days(source._record, pd.Timestamp("2026-09-22T02:00"), pd.Timestamp("2026-09-23T01:00"))
    assert found == {f"{GCS}/nwm.20260922/forcing_analysis_assim/nwm.t00z.analysis_assim.forcing.tm02.conus.nc":
                     pd.Timestamp("2026-09-22T03:00")}
    with pytest.raises(FileNotFoundError):
        NWMForcing(ignore_missing_file=False)._list_days(
            source._record, pd.Timestamp("2026-09-22T02:00"), pd.Timestamp("2026-09-23T01:00"))


def test_forecast_shape_and_listing_by_step(monkeypatch):
    short = NWMForcing(nwm_configuration="forcing_short_range", bucket=S3)
    medium = NWMForcing(nwm_configuration="forcing_medium_range")
    assert short.time_step == pd.Timedelta("1h") and medium.time_step == pd.Timedelta("6h")
    assert short.fixed_axes() == {rc.LEAD_TIME: list(range(1, 19))} and len(medium.lead_times()) == 240
    assert short.append_dim() == rc.REFERENCE_TIME and short.repo_name() == "nwm31_forcing_short_range"
    assert short.grid_name() == "nwm30_conus_forcing" and medium.manifest_split_steps == 120
    analysis = NWMForcing()
    assert analysis.fixed_axes() == {} and analysis.append_dim() == "time" and analysis.manifest_split_steps == 720

    keys = [f"nwm.20260922/forcing_short_range/nwm.t{h:02d}z.short_range.forcing.f{lead:03d}.conus.nc"
            for h in (0, 1, 2) for lead in (1, 2)]
    _stub_listing(monkeypatch, keys, S3)
    listing = short.list_files(pd.Timestamp("2026-09-22"), pd.Timestamp("2026-09-22T01:00"))
    assert listing.index.names == [rc.REFERENCE_TIME, rc.LEAD_TIME]
    assert list(listing.index) == [(pd.Timestamp("2026-09-22T00:00"), 1), (pd.Timestamp("2026-09-22T00:00"), 2),
                                   (pd.Timestamp("2026-09-22T01:00"), 1), (pd.Timestamp("2026-09-22T01:00"), 2)]
    assert listing["url"].iloc[0] == f"{S3}/{keys[0]}"


def test_time_origin():
    """Analyses start at the earliest valid time of the version's first cycle, so tm02 files stay on the grid;
    forecasts at the version's first cycle of the configuration."""
    start = pd.Timestamp(catalog.VERSIONS["nwm31"].first_cycle)
    assert NWMForcing(t_minus_hours=[0]).time_origin() == start
    assert NWMForcing().t_minus_hours == [2] and NWMForcing().time_origin() == start - pd.Timedelta("2h")
    # The origins of existing repos
    assert NWMForcing(nwm_version="nwm30").time_origin() == pd.Timestamp("2023-09-19T10:00")
    assert NWMForcing(nwm_version="nwm22", nwm_configuration="forcing_analysis_assim_hawaii").time_origin() == (
        pd.Timestamp("2021-04-20T12:00"))
    assert NWMForcing(nwm_configuration="forcing_medium_range", nwm_version="nwm30").time_origin() == (
        pd.Timestamp("2023-09-19T12:00"))
    assert NWMForcing(nwm_configuration="forcing_medium_range", nwm_version="nwm20").time_origin() == (
        pd.Timestamp("2019-06-19T18:00"))


def test_buckets_read_in_region_or_over_ipv6():
    """The AWS bucket's stores are in us-east-1; GCS stores keep DNS order so they stay on IPv6."""
    aws, gcs = NWMForcing(bucket=S3), NWMForcing()
    assert aws.source_bucket == S3 and gcs.source_bucket == GCS
    assert aws.store_kwargs["region"] == aws.virtual_store_kwargs["region"] == "us-east-1"
    assert aws.store_kwargs["skip_signature"] and gcs.store_kwargs["skip_signature"]
    assert "region" not in gcs.store_kwargs and "client_options" not in aws.store_kwargs
    assert gcs.store_kwargs["client_options"] == {"randomize_addresses": False}
    assert gcs.virtual_store_kwargs == {"opts": {"randomize_addresses": "false"}}
    assert not aws.materialize_by_default and gcs.materialize_by_default
    # The stores accept the options
    from_url(f"{gcs.source_bucket}/", **gcs.store_kwargs)
    _virtual_chunk_store(f"{gcs.source_bucket}/", **gcs.virtual_store_kwargs)
    with pytest.raises(ValueError):
        NWMForcing(bucket="s3://some-other-bucket")


@pytest.mark.parametrize("kwargs", [
    {"output_type": "land"}, {"variable_name": "streamflow"}, {"t_minus_hours": [3]},
    {"nwm_configuration": "forcing_short_range", "nwm_version": "nwm40"},
])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        NWMForcing(**kwargs)


@pytest.mark.parametrize("version, units", [
    ("nwm20", "mm s-1"), ("nwm22", "mm s^-1"), ("nwm30", "mm s^-1"), ("nwm31", "mm s^-1"),
])
def test_rainrate_units_by_version(version, units):
    """The units string the files store: NWM changed it at 2.1, the first nwm22 cycle."""
    source = NWMForcing(nwm_version=version)
    assert source.overview_encoding()["RAINRATE"].units == units
    assert source.teehr_mappings()["RAINRATE"].source_units == units


def test_preprocess_checks_versions_and_makes_forecast_steps():
    cycle = pd.Timestamp("2026-09-22T01:00")
    url = f"{S3}/nwm.20260922/forcing_short_range/nwm.t01z.short_range.forcing.f003.conus.nc"
    ds = xr.Dataset(
        {"RAINRATE": (("time", "y", "x"), np.zeros((1, 2, 3), "float32")), "crs": ((), np.array(b"", "S1"))},
        coords={"time": [cycle + pd.Timedelta("3h")], "reference_time": [cycle]},
        attrs={"NWM_version_number": "v3.1"},
    )
    out = NWMForcing(nwm_configuration="forcing_short_range").preprocess(ds, url)
    assert out["RAINRATE"].dims == (rc.REFERENCE_TIME, rc.LEAD_TIME, "y", "x") and out["crs"].dims == ()
    assert out[rc.REFERENCE_TIME].values[0] == np.datetime64(cycle) and out[rc.LEAD_TIME].values[0] == 3
    with pytest.raises(ValueError, match="is NWM v3.0, not nwm31"):
        NWMForcing().preprocess(ds.assign_attrs(NWM_version_number="v3.0"), url.replace("20260922", "20261022"))


def test_catalog_matches_legacy_teehr():
    """The catalog agrees with legacy teehr's forcing configurations, versions and analysis lookbacks."""
    pytest.importorskip("teehr")
    import importlib

    from teehr.fetching import const

    analysis = {"nwm12": const.NWM12_ANALYSIS_CONFIG, "nwm20": const.NWM20_ANALYSIS_CONFIG,
                "nwm21": const.NWM22_ANALYSIS_CONFIG, "nwm22": const.NWM22_ANALYSIS_CONFIG,
                "nwm30": const.NWM30_ANALYSIS_CONFIG, "nwm31": const.NWM30_ANALYSIS_CONFIG}
    models = {"nwm12": "nwm12", "nwm20": "nwm20", "nwm21": "nwm22", "nwm22": "nwm22", "nwm30": "nwm30", "nwm31": "nwm31"}
    starts = {"nwm12": const.NWM12_START_DATE, "nwm20": const.NWM20_START_DATE, "nwm21": const.NWM21_START_DATE,
              "nwm22": const.NWM21_START_DATE, "nwm30": const.NWM30_START_DATE, "nwm31": const.NWM31_START_DATE}
    for version in catalog.VERSIONS:
        assert catalog.VERSIONS[version].first_cycle == starts[version]
        assert catalog.VERSIONS[version].file_versions == const.NWM_VERSION_ATTR_VALUES[version]
        enum = importlib.import_module(f"teehr.fetching.models.{models[version]}_grid").GridConfigurationModel
        names = set(enum.model_fields["configuration"].annotation.__members__)
        ours = {name for v, name in catalog.CONFIGURATIONS if v == version}
        # Every configuration of ours is one of teehr's; teehr's other forcing ones aren't catalogued yet
        assert ours <= names, ours - names
        for name in ours:
            record = catalog.configuration(version, name)
            if record.is_forecast:
                continue
            legacy = analysis[version][name]
            assert (record.domain, record.file_name, record.lookback_hours) == (
                legacy["domain"], legacy["configuration_name_in_filepath"], legacy["num_lookback_hrs"])
            assert record.cycle_hours == tuple(int(h) for h in legacy["cycle_z_hours"])
        # teehr's forcing analyses are all catalogued
        assert {n for n in names if n.startswith("forcing_analysis")} <= ours
