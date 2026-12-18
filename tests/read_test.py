"""The shared reader: opening repos, written-only data, overview levels and what a catalog needs to know."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

ic = pytest.importorskip("icechunk")

from teehr_icechunk import grid_utils as gu  # noqa: E402
from teehr_icechunk import read  # noqa: E402
from teehr_icechunk import time_grid as tg  # noqa: E402
from teehr_icechunk.repo_const import (  # noqa: E402
    APPEND_DIM_ATTR, GRID_NAME_ATTR, STATUS_COORD, TIME_ORIGIN_ATTR, TIME_STEP_ATTR,
)
from teehr_icechunk.vocabulary import MM, SWE_DAILY_INST, TeehrMapping, teehr_attrs  # noqa: E402

ORIGIN, DAY = pd.Timestamp("2000-01-01"), pd.Timedelta("1D")
DAYS = pd.date_range(ORIGIN, periods=6, freq="D")
MAPPING = TeehrMapping(unit=MM, variable=SWE_DAILY_INST)


@pytest.fixture
def store():
    """An analysis repo whose time grid has six daily slots, of which days 2 to 4 are written."""
    repo = ic.Repository.create(ic.in_memory_storage())
    session = repo.writable_session("main")
    written = DAYS[2:5]
    attrs = {"units": "mm", "long_name": "snow water equivalent", **teehr_attrs(MAPPING)}
    ds = xr.Dataset(
        {"SWE": (("time", "y", "x"), np.ones((3, 2, 2), "float32"), attrs)},
        coords={"time": written, "y": [0.0, 1.0], "x": [0.0, 1.0]},
    )
    tg.create_group(session, "data", ds, ORIGIN, DAY, "time", DAYS[-1])
    stored = tg.read_step_metadata(session.store, "data", "time")
    part = tg.with_step_metadata(ds, "time", np.full(3, 2), np.full(3, np.datetime64("2026-01-01", "ms")),
                                 tg.utc_now(), stored)
    tg.region_write(session, "data", part, "time")
    tg.write_grid_attrs(session.store, {APPEND_DIM_ATTR: "time", TIME_ORIGIN_ATTR: ORIGIN.isoformat(),
                                        TIME_STEP_ATTR: DAY.isoformat(), GRID_NAME_ATTR: "test_grid"})
    gu.write_data_group(session.store, "/data")
    session.commit("build")
    return repo.readonly_session("main").store


def test_data_is_the_whole_grid_or_only_written_slots(store):
    assert read.open_data(store).sizes["time"] == 6
    ds = read.open_data(store, written_only=True)
    assert list(ds["time"].values) == list(DAYS[2:5].values)
    assert list(read.written_coord_values(read.open_data(store), "time")) == list(DAYS[2:5].values)


def test_repo_info_describes_grid_variables_and_span(store):
    info = read.repo_info(store)
    assert info.spec.grid_name == "test_grid" and info.spec.append_dim == "time"
    assert info.spec.data_group == "/data" and info.time_step == DAY.isoformat()
    (swe,) = info.variables
    assert (swe.name, swe.units, swe.dims) == ("SWE", "mm", ("time", "y", "x"))
    assert swe.teehr.variable == SWE_DAILY_INST and swe.teehr.unit == MM
    assert (info.first, info.last) == (DAYS[2].to_datetime64(), DAYS[4].to_datetime64())


def test_overview_levels_coarsest_last(store, tmp_path):
    assert read.overview_groups(store) == {}
    repo = ic.Repository.create(ic.in_memory_storage())
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="a", zarr_format=3)
    for factor in ("16", "2", "4"):
        root.create_group(f"overviews/{factor}")
    assert read.overview_groups(session.store) == {
        "2": "/overviews/2", "4": "/overviews/4", "16": "/overviews/16",
    }


def test_a_forecast_cycle_is_written_if_any_step_is():
    status = np.array([[-1, -1], [-2, 2], [-1, -2]], "int8")  # (reference_time, lead_time)
    ds = xr.Dataset(coords={
        "reference_time": pd.date_range("2026-10-01", periods=3, freq="6h"), "lead_time": [1, 2],
        STATUS_COORD: (("reference_time", "lead_time"), status),
    })
    assert read.written_mask(ds, "reference_time").tolist() == [False, True, False]
    assert read.drop_unwritten(ds, "reference_time").sizes["reference_time"] == 1
    # Without status (repos we didn't write) everything counts as written
    plain = ds.drop_vars(STATUS_COORD)
    assert read.written_mask(plain, "reference_time") is None
    assert read.drop_unwritten(plain, "reference_time").sizes["reference_time"] == 3


def test_open_repo_authorizes_its_virtual_chunk_containers(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    prefix = f"file://{src}/"
    storage = ic.local_filesystem_storage(str(tmp_path / "repo"))
    config = ic.RepositoryConfig.default()
    config.set_virtual_chunk_container(ic.VirtualChunkContainer(prefix, ic.local_filesystem_store(str(src))))
    ic.Repository.create(storage, config=config).save_config()
    repo = read.open_repo(storage)
    assert prefix in repo.config.virtual_chunk_containers
