"""Mean areal values read one grid block at a time, and the Spark task runner shipped to executors."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("scipy")
from teehr_icechunk.weights import build_weights_matrix, weighted_average_from_matrix  # noqa: E402
from teehr_icechunk.mean_areal_kernel import chunk_reads, mean_areal_block  # noqa: E402

def _weights(n_rows: int, n_cols: int) -> pd.DataFrame:
    """Three zones over overlapping, partly covered pixels."""
    rng = np.random.default_rng(1)
    frames = []
    for zone, (r0, r1, c0, c1) in {"z-a": (0, 4, 0, 3), "z-b": (2, 7, 2, 6), "z-c": (5, n_rows, 1, n_cols)}.items():
        rows, cols = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        frames.append(pd.DataFrame({
            "location_key": zone,
            "row": rows.ravel(),
            "col": cols.ravel(),
            "weight": rng.uniform(0.2, 1.0, rows.size).astype("float32"),
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def lazy_grid(tmp_path):
    """A (member, time, y, x) grid with NaNs, stored chunked and opened lazily."""
    rng = np.random.default_rng(0)
    data = rng.random((2, 6, 9, 7)).astype("float32")
    data[0, 2, 3, 2] = np.nan
    data[1, :, 6:, 4:] = np.nan
    ds = xr.Dataset(
        {"p": (("member", "time", "y", "x"), data)},
        coords={"time": pd.date_range("2020-01-01", periods=6, freq="h")},
    )
    ds.p.encoding = {"chunks": (1, 3, 3, 4)}
    ds.to_zarr(tmp_path / "g.zarr", zarr_format=3, consolidated=False)
    return data, xr.open_zarr(tmp_path / "g.zarr", consolidated=False, chunks=None).p


def _expected(data, weights_df, min_coverage):
    weights = build_weights_matrix(weights_df)
    flat = data.reshape(-1, data.shape[-2], data.shape[-1])
    means = weighted_average_from_matrix(weights.matrix, flat[:, weights.rows, weights.cols], min_coverage)
    return weights, means


@pytest.mark.parametrize("chunk_shape, max_slice_steps", [
    (None, 256),    # one read of the window, one slice
    ((3, 4), 256),  # the stored chunks
    ((3, 4), 5),    # step slices not dividing the steps
    ((2, 3), 256),  # a chunk shape other than the stored one
])
def test_block_matches_full_read(lazy_grid, chunk_shape, max_slice_steps):
    """Chunk-by-chunk, sliced reads give the same means as reading everything at once."""
    data, da = lazy_grid
    weights, means = _expected(data, _weights(9, 7), 0.5)
    steps = pd.MultiIndex.from_product([range(2), da.time.values], names=["member", "time"])

    table = mean_areal_block(
        da, weights, "y", "x",
        step_columns={
            "member": steps.get_level_values("member").astype(str).values,
            "value_time": steps.get_level_values("time").values,
        },
        chunk_shape=chunk_shape,
        max_slice_steps=max_slice_steps,
        min_coverage=0.5,
    )
    got = table.to_pandas().set_index(["member", "value_time", "location_key"])["value"]
    expected = pd.Series(
        means.ravel(),
        index=pd.MultiIndex.from_arrays([
            np.repeat(steps.get_level_values("member").astype(str), 3),
            np.repeat(steps.get_level_values("time"), 3),
            np.tile(weights.location_keys, len(steps)),
        ], names=got.index.names),
    ).dropna()
    assert not got.index.duplicated().any()
    pd.testing.assert_series_equal(got.sort_index(), expected.sort_index(), check_names=False, rtol=1e-6)


def test_chunk_reads_cover_only_chunks_with_weighted_pixels():
    """Each chunk row is one read of just its chunks holding pixels, trimmed to the pixels' extent."""
    rows = np.array([1, 2, 1, 9, 10])
    cols = np.array([1, 33, 34, 18, 17])
    reads = list(chunk_reads(rows, cols, (8, 8)))
    assert len(reads) == 2  # chunk rows 0 and 1
    (rows_0, cols_0, pixels_0), (rows_1, cols_1, pixels_1) = reads
    # Chunk row 0: chunks 0 and 4 only, not the empty chunks 1-3 between them
    assert rows_0 == slice(1, 3) and list(cols_0) == [1, 33, 34]
    assert sorted(pixels_0) == [0, 1, 2]
    assert rows_1 == slice(9, 11) and cols_1 == slice(17, 19)
    assert sorted(pixels_1) == [3, 4]


def test_block_scale_and_constants(lazy_grid):
    """Means are converted and constants added."""
    data, da = lazy_grid
    block = da.isel(member=0, time=slice(0, 3))
    weights, means = _expected(data[0, :3], _weights(9, 7), 1.0)
    table = mean_areal_block(
        block, weights, "y", "x",
        step_columns={"value_time": block.time.values},
        scale=3600.0, offset=1.0,
        constants={"variable_name": "rainrate"},
    )
    assert table.column_names == ["value_time", "location_key", "value", "variable_name"]
    assert set(table["variable_name"].to_pylist()) == {"rainrate"}
    np.testing.assert_allclose(
        np.sort(table["value"].to_numpy()), np.sort(means[~np.isnan(means)] * 3600.0 + 1.0), rtol=1e-6,
    )



def test_rows_come_in_key_order(lazy_grid):
    """Rows come zone by zone, each zone's steps by reference time, value time and member: in key order."""
    data, da = lazy_grid
    times = da.time.values
    steps = {"value_time": np.tile(times, 2), "reference_time": np.full(12, times[0]),
             "member": np.repeat(np.array(["0", "1"]), 6)}
    weights, _ = _expected(data, _weights(9, 7), 1.0)
    df = mean_areal_block(da, weights, "y", "x", step_columns=steps, min_coverage=0.5).to_pandas()
    keys = ["location_key", "reference_time", "value_time", "member"]
    pd.testing.assert_frame_equal(df, df.sort_values(keys).reset_index(drop=True))
    assert len(df) and not df.duplicated(keys).any()

def test_block_rejects_misaligned_step_columns(lazy_grid):
    """Step columns must describe every step of the block."""
    _, da = lazy_grid
    weights, _ = _expected(np.zeros((1, 9, 7)), _weights(9, 7), 1.0)
    with pytest.raises(ValueError, match="step_columns"):
        mean_areal_block(da.isel(member=0), weights, "y", "x", step_columns={"value_time": da.time.values[:2]})
