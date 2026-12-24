"""Mean areal values of a lazily opened grid, read one block at a time.

``teehr_icechunk.zonal`` splits the grid into chunk-aligned blocks of steps and runs ``mean_areal_block`` on each in
worker processes. Only the storage chunks holding weighted pixels are read, one chunk row at a time, and means are
averaged in slices of steps, which bounds memory.
"""
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import pyarrow as pa
import xarray as xr
from teehr_icechunk.weights import (
    LAYER, LOCATION_KEY, GridWeights, weighted_means_from_sums, weighted_sums_from_matrix,
)

# Value column of the output
VALUE = "value"
# Step columns in the order a zone's rows come out: TEEHR's timeseries key after the series key, so rows are written
# without sorting
STEP_ORDER = ("reference_time", "value_time", "member")


def chunk_reads(
    rows: np.ndarray, cols: np.ndarray, chunk_shape: Optional[Tuple[int, int]],
) -> Iterator[Tuple[slice, slice | np.ndarray, np.ndarray]]:
    """The reads covering the weighted pixels at grid ``rows``/``cols``.

    One read per chunk row holding weighted pixels: its rows, crossed with the columns of just the chunks in
    that row that hold them (an outer-indexed read, which zarr serves by fetching only those chunks). Each read
    is trimmed to its pixels' extent. Yields the read's row slice, its column slice or sorted column positions,
    and the indices of its pixels in ``rows``/``cols``. Without a chunk shape, one read of the pixels' window.
    """
    if chunk_shape is None:
        yield (
            slice(int(rows.min()), int(rows.max()) + 1), slice(int(cols.min()), int(cols.max()) + 1),
            np.arange(rows.size),
        )
        return
    chunk_rows, chunk_cols = chunk_shape
    # Small integer keys, so the stable sort is a radix sort: about a second for CONUS-scale pixel counts
    chunk_row = (rows // chunk_rows).astype(np.uint16)
    order = np.argsort(chunk_row, kind="stable")
    for pixels in np.split(order, np.flatnonzero(np.diff(chunk_row[order])) + 1):
        pixel_cols = cols[pixels]
        chunk_col = pixel_cols // chunk_cols
        # Each chunk's column extent in one pass
        first = np.full(int(chunk_col.max()) + 1, np.iinfo(pixel_cols.dtype).max, pixel_cols.dtype)
        last = np.full(first.size, -1, pixel_cols.dtype)
        np.minimum.at(first, chunk_col, pixel_cols)
        np.maximum.at(last, chunk_col, pixel_cols)
        columns = np.concatenate([np.arange(first[c], last[c] + 1) for c in np.flatnonzero(last >= 0)])
        if columns[-1] - columns[0] + 1 == columns.size:
            columns = slice(int(columns[0]), int(columns[-1]) + 1)
        yield slice(int(rows[pixels].min()), int(rows[pixels].max()) + 1), columns, pixels


def mean_areal_block(
    da: xr.DataArray,
    weights: GridWeights,
    y_dim: str,
    x_dim: str,
    step_columns: Dict[str, np.ndarray],
    chunk_shape: Optional[Tuple[int, int]] = None,
    max_slice_steps: int = 256,
    min_coverage: float = 1.0,
    scale: float = 1.0,
    offset: float = 0.0,
    constants: Optional[Dict[str, object]] = None,
) -> pa.Table:
    """Mean areal values of one block of grid steps, as long rows; NaN means are dropped.

    - ``da``: the block, lazily opened, with ``y_dim``, ``x_dim`` and any step dims (e.g. ``time``, or
      ``reference_time``, ``member``, ``lead_time``). Only the window holding weighted pixels is read.
    - ``weights``: weights indexing the full grid that ``da`` is a block of.
    - ``step_columns``: output columns describing each step, e.g. ``value_time``. Steps are ``da``'s non-spatial
      dims, in ``da.dims`` order, flattened in C order.
    - ``chunk_shape``: the grid's stored (row, column) chunk size, so only chunks holding weighted pixels are
      read (see ``chunk_reads``). Defaults to one read of the weighted pixels' window.
    - ``max_slice_steps``: steps averaged at once, which bounds the float64 copies made while averaging.
    - ``min_coverage``: see teehr's ``weighted_average_from_matrix``.
    - ``scale``, ``offset``: applied to the means (``value * scale + offset``), e.g. a unit conversion. Exact,
      since a coverage-weighted mean is linear.
    - ``constants``: columns with one value for every row, e.g. ``variable_name``.

    Each row is a zone's ``location_key`` (and ``layer``, when the weights have them), its step columns and ``value``,
    zone by zone in the weights' order (by layer, then key), each zone's steps in ``STEP_ORDER``.
    """
    step_dims = [d for d in da.dims if d not in (y_dim, x_dim)]
    da = da.transpose(*step_dims, y_dim, x_dim)
    n_steps = int(np.prod([da.sizes[d] for d in step_dims], dtype="int64"))
    for name, column in step_columns.items():
        if len(column) != n_steps:
            raise ValueError(f"step_columns['{name}'] has {len(column)} values for {n_steps} steps.")

    matrix = weights.matrix.tocsc()
    n_zones = matrix.shape[0]
    total_weight = np.asarray(matrix.sum(axis=1)).ravel()
    sums = np.zeros((n_zones, n_steps))
    missing_weight = np.zeros((n_zones, n_steps))

    rows, cols = weights.rows, weights.cols
    for row_sel, col_sel, in_read in chunk_reads(rows, cols, chunk_shape):
        window = da.isel({y_dim: row_sel, x_dim: col_sel}).values
        window = window.reshape(n_steps, window.shape[-2], window.shape[-1])
        if isinstance(col_sel, slice):
            read_cols = cols[in_read] - col_sel.start
        else:
            read_cols = np.searchsorted(col_sel, cols[in_read])
        pixels = window[:, rows[in_read] - row_sel.start, read_cols]
        del window
        read_matrix = matrix[:, in_read]
        for s in range(0, n_steps, max_slice_steps):
            part_sums, part_missing = weighted_sums_from_matrix(read_matrix, pixels[s:s + max_slice_steps])
            sums[:, s:s + max_slice_steps] += part_sums
            missing_weight[:, s:s + max_slice_steps] += part_missing

    # Zone by zone (zones are sorted by layer and key), each zone's steps in STEP_ORDER
    order = np.lexsort([np.asarray(step_columns[c]) for c in reversed(STEP_ORDER) if c in step_columns])
    means = weighted_means_from_sums(sums, missing_weight, total_weight, min_coverage)
    values = means.T[:, order].ravel() * scale + offset
    keep = ~np.isnan(values)
    zone = np.repeat(np.arange(n_zones), n_steps)[keep]
    columns = {name: np.tile(np.asarray(column)[order], n_zones)[keep] for name, column in step_columns.items()}
    columns[LOCATION_KEY] = pa.array(weights.location_keys, pa.string()).take(zone)
    if weights.layers is not None:
        columns[LAYER] = pa.array(weights.layers, pa.string()).take(zone)
    columns[VALUE] = values[keep]
    table = pa.table(columns)
    for name, value in (constants or {}).items():
        table = table.append_column(name, pa.repeat(value, table.num_rows))
    return table


@dataclass(frozen=True)
class BlockTask:
    """One block of a grid: ``isel`` positions of its steps, and their columns (see ``mean_areal_block``)."""

    selection: Dict[str, object]
    step_columns: Dict[str, np.ndarray]
