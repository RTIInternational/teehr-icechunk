"""Mean areal runs: staging weights, the work in parent and child, one commit per run, and the weights store."""
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import rioxarray  # noqa: F401
import xarray as xr

from teehr_icechunk import mean_areal
from teehr_icechunk import repo_const as rc
from teehr_icechunk.grid_spec import GridSpec
from teehr_icechunk.grid_utils import restore_grid_mapping_attrs
from teehr_icechunk.outputs import ParquetOutputs
from teehr_icechunk.segments import InProcessRunner, Segment, SegmentResult
from teehr_icechunk.weights import WEIGHTS_SCHEMA, FileWeightsStore, weights_table

DIM = rc.REFERENCE_TIME
CYCLES = pd.date_range("2026-10-01", periods=3, freq="6h")
TIMES = pd.date_range("2026-10-01", periods=48, freq="h")
MEMBERS, LEADS = [0, 1], [1, 2, 3, 6]


def _forecast_grid(tmp_path, attrs=None):
    """A zarr-backed ensemble forecast grid on lat/lon, with an unwritten and a not-expected step."""
    fixed = {rc.MEMBER: MEMBERS, rc.LEAD_TIME: LEADS}
    dims = (DIM, *fixed, "lat", "lon")
    shape = (len(CYCLES), len(MEMBERS), len(LEADS), 5, 6)
    status = np.full(shape[:-2], 2, "int8")
    status[1, ..., -1] = rc.UNWRITTEN
    status[2, ..., 0] = rc.NOT_EXPECTED
    da = xr.DataArray(
        np.random.default_rng(0).random(shape).astype("float32"), dims=dims,
        coords={DIM: CYCLES, **{d: np.asarray(v, "int32") for d, v in fixed.items()},
                "lat": np.linspace(30.0, 34.0, 5), "lon": np.linspace(-100.0, -95.0, 6),
                rc.STATUS_COORD: (dims[:-2], status)},
    ).rio.set_spatial_dims(x_dim="lon", y_dim="lat").rio.write_crs("EPSG:4326")
    da.attrs.update(attrs or {})
    restore_grid_mapping_attrs(da.to_dataset(name="v")).to_zarr(
        tmp_path / "grid.zarr", zarr_format=3, encoding={"v": {"chunks": (1, 1, 1, 5, 6)}}
    )
    opened = xr.open_zarr(tmp_path / "grid.zarr", decode_coords="all", chunks=None)["v"]
    return opened.rio.set_spatial_dims(x_dim="lon", y_dim="lat"), GridSpec(append_dim=DIM, fixed_dims=tuple(fixed))


def _analysis_grid():
    values = np.random.default_rng(1).random((len(TIMES), 4, 4)).astype("float32")
    da = xr.DataArray(values, dims=("time", "y", "x"), coords={"time": TIMES, "y": np.arange(4.0), "x": np.arange(4.0)})
    da.encoding = {"chunks": (12, 4, 4)}
    return da.rio.write_crs("EPSG:5070"), GridSpec(append_dim="time")


def _weights(keys, rows, cols, layer="p"):
    return weights_table(pd.DataFrame({"location_key": keys, "row": rows, "col": cols, "fraction_covered": 1.0}),
                         "g", layer)


def test_child_segments_stage_the_parents_steps(tmp_path):
    """A child reworks its segment from the grid, clipped to the run's window, and stages exactly the parent's steps
    of that segment, as neutral rows."""
    da, spec = _forecast_grid(tmp_path)
    staging = tmp_path / "staging"
    mean_areal.stage_weights(da, _weights(["a", "b"], [0, 3], [1, 4]), staging, "lat")
    settings = dict(y_dim="lat", x_dim="lon", scale=2.0, constants={"run": "r"}, child_parameters={"stage": "s"})
    # The run ends at the second cycle, but its one segment holds all three
    parent = mean_areal.zonal_work(da, spec, ParquetOutputs(str(staging)), staging, end=CYCLES[1], **settings)
    [segment] = mean_areal.zonal.plan_zonal_segments(da, parent.written, DIM, 3)
    assert segment.end == CYCLES[2]
    assert parent.parameters(segment) == {"stage": "s", "segment": segment.to_dict()}

    # A child builds its own outputs on the same location
    outputs = ParquetOutputs(str(staging))
    mean_areal.zonal_work(da, spec, outputs, staging, end=CYCLES[1], segment=segment, **settings)(segment)
    staged = pd.read_parquet(outputs.segment_dir(segment))
    assert set(staged.columns) == {"value_time", "reference_time", "member", "location_key", "layer", "value", "run"}
    assert len(staged) == len(parent.written) * 2
    assert set(staged.reference_time) == {CYCLES[0], CYCLES[1]}
    assert set(staged.location_key) == {"a", "b"} and set(staged.layer) == {"p"}
    first = staged[(staged.location_key == "a") & (staged.member == "0")].sort_values("value_time").iloc[0]
    assert first.value == pytest.approx(2.0 * float(da.isel({DIM: 0, rc.MEMBER: 0, rc.LEAD_TIME: 0, "lat": 0,
                                                              "lon": 1})))


@pytest.mark.parametrize("attrs, windowed, hours", [
    # GEFS reforecast-like: windows restart every 6 h (CF cell_methods and window_reset_hours)
    ({"cell_methods": "time: sum", "window_reset_hours": 6}, None, {1: 1, 2: 2, 3: 3, 6: 6}),
    # dynamical-like: each value covers the hours since the previous lead, said by the caller
    ({}, True, {1: 1, 2: 1, 3: 1, 6: 3}),
])
def test_forecast_rows_carry_the_window_each_lead_covers(tmp_path, attrs, windowed, hours):
    da, spec = _forecast_grid(tmp_path, attrs)
    mean_areal.stage_weights(da, _weights(["a"], [0], [0]), tmp_path, "lat")
    outputs = ParquetOutputs(str(tmp_path / "out"))
    work = mean_areal.zonal_work(da, spec, outputs, tmp_path, y_dim="lat", x_dim="lon", end=CYCLES[0],
                                 windowed=windowed)
    segment = Segment(CYCLES[0], CYCLES[0])
    work(segment)
    rows = pd.read_parquet(outputs.segment_dir(segment))
    lead = (rows.value_time - rows.reference_time) / pd.Timedelta("1h")
    assert (rows.period_end == rows.value_time).all()
    assert ((rows.period_end - rows.period_start) / pd.Timedelta("1h") == lead.map(hours)).all()


def test_instant_forecasts_carry_no_window(tmp_path):
    da, spec = _forecast_grid(tmp_path, {"cell_methods": "time: point"})
    mean_areal.stage_weights(da, _weights(["a"], [0], [0]), tmp_path, "lat")
    outputs = ParquetOutputs(str(tmp_path / "out"))
    mean_areal.zonal_work(da, spec, outputs, tmp_path, y_dim="lat", x_dim="lon", end=CYCLES[0])(
        Segment(CYCLES[0], CYCLES[0]))
    assert "period_start" not in pd.read_parquet(outputs.segment_dir(Segment(CYCLES[0], CYCLES[0]))).columns


def _analysis_run(tmp_path, load, **window):
    da, spec = _analysis_grid()
    mean_areal.stage_weights(da, _weights(["a", "b"], [0, 2], [1, 3]), tmp_path, "y")
    outputs = ParquetOutputs(str(tmp_path / "out"), load=load)
    return mean_areal.zonal_work(da, spec, outputs, tmp_path, y_dim="y", x_dim="x", **window), outputs


def test_a_run_commits_once(tmp_path):
    """Every segment's rows are committed together, with the run's written steps, once all have finished."""
    loads = []

    def load(dirs, steps):
        loads.append((steps, pd.concat(pd.read_parquet(d) for d in dirs)))

    work, outputs = _analysis_run(tmp_path, load, start=TIMES[3])
    mean_areal.run_mean_areal(work, InProcessRunner(), 24)
    [(steps, rows)] = loads
    assert steps.equals(TIMES[3:])
    assert len(rows) == 45 * 2 and set(rows.location_key) == {"a", "b"}
    # Committed files stay: they are the output, or the caller removes them with its staging directory
    assert len(list((tmp_path / "out").glob("segment-*"))) == 2


def test_outputs_adopt_the_attempt_that_finished_each_segment(tmp_path):
    """A runner whose queue may give a segment to a second worker says which attempt finished it."""
    work, outputs = _analysis_run(tmp_path, None, start=TIMES[3])
    adopted = {}
    outputs.adopt = lambda segment, steps, attempt=0: adopted.update({segment: attempt})

    class QueueRunner:
        def run(self, work, segments, on_done=None):
            results = []
            for segment in segments:
                work(segment)
                results.append(SegmentResult(segment, attempt=2))
                on_done(results[-1])
            return results

    mean_areal.run_mean_areal(work, QueueRunner(), 24)
    assert len(adopted) == 2 and set(adopted.values()) == {2}


def test_parquet_outputs_refuse_a_second_attempt(tmp_path):
    """ParquetOutputs keeps one folder per segment, so it can't keep a retry's rows apart."""
    outputs = ParquetOutputs(str(tmp_path / "staging"))
    segment = Segment(pd.Timestamp(TIMES[0]), pd.Timestamp(TIMES[1]))
    with pytest.raises(ValueError, match="one folder per segment"):
        outputs.adopt(segment, pd.DatetimeIndex(TIMES[:2]), attempt=1)


def test_a_failed_segment_fails_the_run_and_commits_nothing(tmp_path, monkeypatch):
    """A segment that fails leaves the target as it was: nothing is committed and every staged row is removed."""
    loads = []
    work, outputs = _analysis_run(tmp_path, lambda dirs, steps: loads.append(dirs))
    call = type(work).__call__

    def flaky(self, segment):
        call(self, segment)
        if segment.start == TIMES[0]:
            raise OSError("lost the store")

    monkeypatch.setattr(type(work), "__call__", flaky)
    with pytest.raises(RuntimeError, match="1 of 2 segment"):
        mean_areal.run_mean_areal(work, InProcessRunner(), 24)
    assert loads == []
    assert not any((tmp_path / "out").glob("segment-*"))


def test_a_failed_commit_discards_everything(tmp_path):
    def load(dirs, steps):
        raise OSError("the table was busy")

    work, _ = _analysis_run(tmp_path, load)
    with pytest.raises(OSError, match="busy"):
        mean_areal.run_mean_areal(work, InProcessRunner(), 24)
    assert not any((tmp_path / "out").glob("segment-*"))


def test_worker_copies_leave_out_the_parents_state(tmp_path):
    """Copies sent to worker processes carry the location, not the parent's load or adopted segments."""
    outputs = ParquetOutputs(str(tmp_path), load=lambda dirs, steps: None)
    outputs.adopt(Segment(TIMES[0], TIMES[23]), TIMES[:24])
    copy = pickle.loads(pickle.dumps(outputs))
    assert (copy.root, copy.load, copy.adopted) == (str(tmp_path), None, {})


def test_a_segment_failing_once_is_retried_in_process(tmp_path, monkeypatch):
    loads = []
    work, _ = _analysis_run(tmp_path, lambda dirs, steps: loads.append(steps))
    call, failed = type(work).__call__, set()

    def once(self, segment):
        call(self, segment)
        if segment not in failed:
            failed.add(segment)
            raise OSError("throttled")

    monkeypatch.setattr(type(work), "__call__", once)
    mean_areal.run_mean_areal(work, InProcessRunner(retries=1), 24)
    [steps] = loads
    assert steps.equals(TIMES)


def test_one_key_in_two_layers_is_two_polygons(tmp_path):
    """Weights of several layers keep each polygon's layer beside its key, through to the rows."""
    da, spec = _analysis_grid()
    weights = pa.concat_tables([_weights(["1"], [0], [0], "huc10"), _weights(["1"], [3], [3], "rfc")])
    staged = mean_areal.stage_weights(da, weights, tmp_path, "y")
    assert list(zip(staged.layers, staged.location_keys)) == [("huc10", "1"), ("rfc", "1")]
    outputs = ParquetOutputs(str(tmp_path / "out"))
    work = mean_areal.zonal_work(da, spec, outputs, tmp_path, y_dim="y", x_dim="x", end=TIMES[0])
    work(Segment(TIMES[0], TIMES[11]))
    rows = pd.read_parquet(outputs.segment_dir(Segment(TIMES[0], TIMES[11]))).set_index(["layer", "location_key"])
    assert rows.loc[("huc10", "1"), "value"] == pytest.approx(float(da.values[0, 0, 0]))
    assert rows.loc[("rfc", "1"), "value"] == pytest.approx(float(da.values[0, 3, 3]))


def test_file_weights_store_keeps_one_table_per_grid_and_layer(tmp_path):
    store = FileWeightsStore(str(tmp_path))
    assert store.read("g", "huc10").num_rows == 0
    huc10, rfc = _weights(["a", "b"], [0, 1], [0, 1], "huc10"), _weights(["a"], [2], [2], "rfc")
    store.write(pa.concat_tables([huc10, rfc]))
    assert store.read("g", "huc10").equals(huc10) and store.read("g", "rfc").equals(rfc)
    # A rewrite replaces the layer's weights, leaving other layers
    store.write(_weights(["c"], [3], [3], "huc10"))
    assert store.read("g", "huc10").column("location_key").to_pylist() == ["c"]
    assert store.read("g", "rfc").equals(rfc)
    assert store.read("g", "rfc").schema == WEIGHTS_SCHEMA
    assert not list(tmp_path.rglob("*.tmp"))
