"""Zonal statistics (the ``[mean-areal]`` extra): coverage weights of polygons on a grid, and zonal means of a lazily
opened grid run as segments.

The parent plans segments along the grid's append axis and saves the weights to a staging directory. Each segment
(in the parent, or a child run) reads its steps block by block in worker processes, each writing its rows through
the run's outputs (``teehr_icechunk.outputs``), so rows never pass between processes. ``teehr_icechunk.mean_areal``
runs the whole thing.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import rioxarray  # noqa: F401
import xarray as xr
from exactextract import exact_extract
from rasterio.transform import rowcol
from scipy import sparse
from shapely.geometry import box

from teehr_icechunk import time_grid as tg
from teehr_icechunk.concurrency import map_blocking, resolve_budget, run_sync, use_process_pool
from teehr_icechunk.mean_areal_kernel import BlockTask, mean_areal_block
from teehr_icechunk.mean_areal_plan import MAX_SLICE_STEPS, chunk_layout, output_row_bytes, plan_reads, positions
from teehr_icechunk.outputs import SegmentOutputs
from teehr_icechunk.repo_const import MEMBER
from teehr_icechunk.segments import Segment, segment_slots
from teehr_icechunk.weights import LOCATION_KEY, GridWeights

logger = logging.getLogger(__name__)

WEIGHTS_FILE = "weights.npz"
# Equal-area CRS for comparing polygon areas
EQUAL_AREA_CRS = "EPSG:6933"
# Polygons per coverage batch, and a worker's peak for one (~0.6 GB for 1.5 M cells; nested basins cover several
# times more)
COVERAGE_BATCH = 2000
COVERAGE_BATCH_BYTES = 3 * 1024**3


def weights_for_grid(
    template_da: xr.DataArray,
    polygons: gpd.GeoDataFrame,
    *,
    x_dim: str,
    y_dim: str,
    key: str = LOCATION_KEY,
    min_coverage: float = 0.9,
) -> pd.DataFrame:
    """Fraction of each grid pixel covered by each polygon: ``location_key``, ``row``, ``col``, ``fraction_covered``.

    - ``template_da``: any variable of the grid, with a CRS; only its geometry is used, so its data isn't read.
      ``row``/``col`` index the full stored grid.
    - ``polygons``: one layer's polygons in any CRS, keyed by their ``key`` column (written as ``location_key``).
    - ``min_coverage``: polygons with less of their area inside the grid's extent are dropped.

    Only invalid polygons are repaired (once), after reprojecting to the grid's CRS, which can invalidate them.
    """
    missing_dims = {x_dim, y_dim} - set(template_da.dims)
    if missing_dims:
        raise ValueError(f"Grid has no dimension(s) {sorted(missing_dims)}; set x_dim/y_dim. Dims: {template_da.dims}")
    if template_da.rio.crs is None:
        raise ValueError("The grid has no CRS.")
    # Positions are unchanged, so row/col still index the stored grid
    template_da = template_da.rename({x_dim: "x", y_dim: "y"})
    zones = gpd.GeoDataFrame(
        {LOCATION_KEY: polygons[key].astype(str).values}, geometry=polygons.geometry.values, crs=polygons.crs
    ).to_crs(template_da.rio.crs)
    if zones[LOCATION_KEY].duplicated().any():
        dupes = zones.loc[zones[LOCATION_KEY].duplicated(), LOCATION_KEY].unique()[:5].tolist()
        raise ValueError(f"Duplicate polygon keys, e.g. {dupes}.")
    invalid = ~zones.is_valid
    if invalid.any():
        # Keep only polygons: exactextract rejects a polygon mixed with collapsed lines, and an empty zone
        zones.loc[invalid, "geometry"] = zones.geometry[invalid].make_valid(method="structure", keep_collapsed=False)
        logger.info(f"Repaired {int(invalid.sum())} invalid polygon(s).")
    zones = zones[~zones.is_empty]
    zones = _filter_by_coverage(zones, template_da, min_coverage)
    weights = _pixel_coverage(template_da, zones)
    if weights.empty:
        raise ValueError("No grid pixels intersect the polygons.")
    logger.info(f"{len(weights)} weight(s) for {weights[LOCATION_KEY].nunique()} polygon(s).")
    return weights


def _filter_by_coverage(zones: gpd.GeoDataFrame, grid: xr.DataArray, min_coverage: float) -> gpd.GeoDataFrame:
    """Polygons with at least ``min_coverage`` of their area inside the grid's extent."""
    inside = zones.geometry.intersection(box(*grid.rio.bounds()))
    fraction = inside.to_crs(EQUAL_AREA_CRS).area / zones.geometry.to_crs(EQUAL_AREA_CRS).area
    kept = zones[(fraction >= min_coverage).to_numpy()]
    logger.info(f"Kept {len(kept)} of {len(zones)} polygons with at least {min_coverage:.0%} of their area in the grid.")
    if kept.empty:
        raise ValueError(f"No polygons have at least {min_coverage:.0%} of their area inside the grid.")
    return kept


def _pixel_coverage(grid: xr.DataArray, zones: gpd.GeoDataFrame) -> pd.DataFrame:
    """exactextract's coverage of each (zone, pixel) pair, with row/col on the full grid.

    The grid is a zero-filled 2-D copy, so weights depend only on geometry (exactextract skips NaN cells) and its
    window reads don't touch the source. Zones run in batches of ``COVERAGE_BATCH`` across worker processes; a
    zone's weights depend only on its own geometry, so the rows are the same however they're split.
    """
    grid = grid.isel({d: 0 for d in grid.dims if d not in ("x", "y")}, drop=True)
    grid = grid.copy(data=np.zeros(grid.shape, dtype="float32")).rio.write_crs(grid.rio.crs)
    geometry = zones.geometry.values
    batches = [gpd.GeoDataFrame({"_zone": np.arange(i, min(i + COVERAGE_BATCH, len(zones)))},
                                geometry=geometry[i:i + COVERAGE_BATCH], crs=zones.crs)
               for i in range(0, len(zones), COVERAGE_BATCH)]  # fmt: skip
    # A worker holds the zero grid and a batch's cells, first as per-zone lists
    budget = resolve_budget(memory_per_process=2 * grid.nbytes + COVERAGE_BATCH_BYTES)
    processes = min(budget.processes, len(batches)) if use_process_pool(len(batches), budget.processes,
                                                                        min_items=2) else 0  # fmt: skip
    if not processes:
        _init_coverage(grid)
    logger.info(f"Coverage of {len(zones)} polygon(s) in {len(batches)} batch(es), "
                f"{processes or 'no'} worker process(es).")
    done = logged = 0

    def progress(_: int, result: tuple) -> None:
        """Log each tenth of the polygons done."""
        nonlocal done, logged
        done += result[0]
        if 10 * done // len(zones) > logged:
            logged = 10 * done // len(zones)
            logger.info(f"Coverage: {done} of {len(zones)} polygon(s).")

    results = run_sync(map_blocking(
        _coverage_batch, batches, workers=max(1, processes or 1), processes=processes,
        initializer=_init_coverage if processes else None, initargs=(grid,) if processes else (),
        on_complete=progress,
    ))
    _WORKER.pop("grid", None)
    zone, rows, cols, coverage = (np.concatenate([r[k] for r in results]) for k in range(1, 5))
    return pd.DataFrame({
        LOCATION_KEY: zones[LOCATION_KEY].to_numpy(dtype=object)[zone],
        "row": rows,
        "col": cols,
        "fraction_covered": coverage,
    })


def _init_coverage(grid: xr.DataArray) -> None:
    _WORKER["grid"] = grid


def _coverage_batch(vec: gpd.GeoDataFrame) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One batch's coverage: its polygon count, then each weight's zone position, row, column and fraction."""
    grid = _WORKER["grid"]
    # A column named "id" is read as the OGR feature id, so zones go by position
    result = exact_extract(rast=grid, vec=vec, ops=["cell_id", "coverage"], include_cols=["_zone"], output="pandas")
    # One row per zone holding lists of cells; a zone intersecting nothing gives a single null row
    result = result.explode(["cell_id", "coverage"]).dropna(subset=["cell_id", "coverage"])
    cell_id = result["cell_id"].to_numpy(dtype=np.int64)
    width = grid.rio.width
    # cell_id runs row-major from the north-west corner; either axis may be stored the other way, so go through
    # coordinate values and let rowcol map them back
    y_values = grid.y.values
    if y_values[0] < y_values[-1]:
        y_values = y_values[::-1]
    x_values = grid.x.values
    if x_values[0] > x_values[-1]:
        x_values = x_values[::-1]
    rows, cols = rowcol(grid.rio.transform(), x_values[cell_id % width], y_values[cell_id // width])
    return (len(vec), result["_zone"].to_numpy(dtype=np.int64), np.asarray(rows, dtype=np.int64),
            np.asarray(cols, dtype=np.int64), result["coverage"].to_numpy(dtype=np.float32))


def save_weights(path: str | Path, weights: GridWeights) -> None:
    """Save weights for the segments to load (the matrix as CSC, with each column's pixel and each row's zone)."""
    matrix = sparse.csc_matrix(weights.matrix)
    np.savez(
        path, data=matrix.data, indices=matrix.indices, indptr=matrix.indptr, shape=np.array(matrix.shape),
        rows=weights.rows, cols=weights.cols, location_keys=weights.location_keys.astype(str),
        **({"layers": weights.layers.astype(str)} if weights.layers is not None else {}),
    )


def load_weights(path: str | Path) -> GridWeights:
    """Weights saved by ``save_weights``."""
    with np.load(path) as f:
        matrix = sparse.csc_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))
        layers = f["layers"].astype(object) if "layers" in f else None
        return GridWeights(matrix, f["rows"], f["cols"], f["location_keys"].astype(object), layers)


def step_columns(steps: pd.Index, dim: str, lead_windows: dict | None = None) -> dict[str, np.ndarray]:
    """Output columns of each step: its value_time, a forecast's reference_time and member, and with ``lead_windows``
    (hours each lead's value covers) the window it covers, ``period_start`` to ``period_end`` (its value_time)."""
    if not isinstance(steps, pd.MultiIndex):
        return {"value_time": steps.values}
    cycles = steps.get_level_values(dim)
    columns = {
        "value_time": (cycles + pd.to_timedelta(steps.get_level_values(steps.names[-1]), unit="h")).values,
        "reference_time": cycles.values,
    }
    if MEMBER in steps.names:
        # teehr's member is a string
        columns["member"] = steps.get_level_values(MEMBER).astype(str).values
    if lead_windows is not None:
        hours = steps.get_level_values(steps.names[-1]).map(lead_windows)
        columns["period_start"] = columns["value_time"] - pd.to_timedelta(np.asarray(hours), unit="h").values
        columns["period_end"] = columns["value_time"]
    return columns


def block_tasks(batch: pd.Index, da: xr.DataArray, dim: str, fixed: dict,
                lead_windows: dict | None = None) -> list[BlockTask]:
    """The batch as rectangular blocks of ``isel`` positions, with each block's step columns.

    Forecast members sharing their cycles and leads form one block, so a chunk holding every member is read once.
    """
    if not fixed:
        return [BlockTask({dim: positions(da[dim], batch)}, step_columns(batch, dim))]
    lead_dim = list(fixed)[-1]
    merged: dict[tuple, list] = {}
    for block in tg.step_blocks(batch, fixed):
        key = (tuple(block.get_level_values(dim).unique()), tuple(block.get_level_values(lead_dim).unique()))
        merged.setdefault(key, []).extend(block.get_level_values(MEMBER).unique() if MEMBER in fixed else [])
    tasks = []
    for (cycles, leads), block_members in merged.items():
        levels = [list(cycles), *([sorted(set(block_members))] if MEMBER in fixed else []), list(leads)]
        steps = pd.MultiIndex.from_product(levels, names=batch.names)
        selection = {name: positions(da[name], level) for name, level in zip(batch.names, levels)}
        tasks.append(BlockTask(selection, step_columns(steps, dim, lead_windows)))
    return tasks


def plan_zonal_segments(da: xr.DataArray, written: pd.Index, dim: str, segment_steps: int) -> list[Segment]:
    """Segments of about ``segment_steps`` append-axis slots holding the written steps, aligned to the grid's
    append-axis chunks and shards so no chunk is read by two segments; in time order."""
    coord = da[dim].to_index()
    times = written.get_level_values(dim) if isinstance(written, pd.MultiIndex) else written
    chunk, shard = chunk_layout(da).get(dim, (1, 1))
    slots = segment_slots(segment_steps, chunk, shard)
    starts = sorted({int(p) // slots * slots for p in coord.get_indexer(times.unique())})
    return [Segment(coord[k], coord[min(k + slots, len(coord)) - 1]) for k in starts]


@dataclass
class SegmentStats:
    """Rows a segment wrote, and their value range."""

    rows: int = 0
    min: float = np.nan
    max: float = np.nan

    def add(self, rows: int, lo: float, hi: float) -> None:
        self.rows += rows
        self.min, self.max = np.nanmin([self.min, lo]), np.nanmax([self.max, hi])


@dataclass
class ZonalWork:
    """Zonal means of one segment of ``da``'s ``written`` steps, written through ``outputs``.

    - ``da``: a lazily opened grid variable with ``dim``, the ``fixed`` dims (a forecast's member and lead), ``y_dim``
      and ``x_dim``. Each worker process receives it pickled with its store.
    - ``staging_dir``: holds ``weights.npz``, saved by the parent.
    - ``lead_windows``: hours each lead's value covers, for a forecast variable covering windows (see
      ``step_columns``).
    - ``kernel_kwargs``: ``mean_areal_block`` settings (``min_coverage``, ``scale``, ``offset``, ``constants``).
    - ``child_parameters``: a child run's parameters besides its segment (the client's stage and arguments).
    """

    da: xr.DataArray
    written: pd.Index
    dim: str
    fixed: dict
    y_dim: str
    x_dim: str
    staging_dir: str
    task_memory_gb: float
    outputs: SegmentOutputs
    lead_windows: dict | None = None
    kernel_kwargs: dict = field(default_factory=dict)
    child_parameters: dict = field(default_factory=dict)

    def parameters(self, segment: Segment) -> dict:
        return {**self.child_parameters, "segment": segment.to_dict()}

    def __call__(self, segment: Segment) -> SegmentStats:
        steps = segment.select(self.written, self.dim)
        # A retried segment starts over
        self.outputs.start(segment)
        stats = SegmentStats()
        if len(steps) == 0:
            return stats
        weights = load_weights(Path(self.staging_dir) / WEIGHTS_FILE)
        da = self.da.transpose(self.dim, *self.fixed, self.y_dim, self.x_dim)
        row_bytes = output_row_bytes(weights.location_keys, step_columns(steps[:1], self.dim, self.lead_windows),
                                     weights.layers, self.kernel_kwargs.get("constants"))
        plan = plan_reads(
            da, steps, self.fixed, weights.rows, weights.cols, weights.location_keys.size,
            dim=self.dim, y_dim=self.y_dim, x_dim=self.x_dim, task_memory_gb=self.task_memory_gb, row_bytes=row_bytes,
        )
        tasks = [t for batch in plan.batches for t in block_tasks(batch, da, self.dim, self.fixed, self.lead_windows)]
        kwargs = dict(
            y_dim=self.y_dim, x_dim=self.x_dim, chunk_shape=plan.chunk_shape, max_slice_steps=MAX_SLICE_STEPS,
            **self.kernel_kwargs,
        )
        # A worker holds the weights and up to ~1.5x its batch (at least the task budget) while averaging and writing
        task_bytes = int(1.5 * max(self.task_memory_gb * 1e9, plan.peak_bytes))
        budget = resolve_budget(memory_per_process=task_bytes + _weights_bytes(weights))
        processes = min(budget.processes, len(tasks)) if use_process_pool(len(tasks), budget.processes, min_items=2) else 0
        initargs = (da, str(Path(self.staging_dir) / WEIGHTS_FILE))
        if not processes:
            _init_worker(*initargs)
        items = list(enumerate(tasks))
        logger.info(f"Segment {segment.start} to {segment.end}: {len(steps)} step(s) in {len(tasks)} block(s), "
                    f"{processes or 'no'} worker process(es).")
        results = run_sync(map_blocking(
            _run_block, items, workers=max(1, processes or 1), args=(kwargs, self.outputs, segment),
            processes=processes,
            initializer=_init_worker if processes else None, initargs=initargs if processes else (),
        ))
        for rows, lo, hi in results:
            stats.add(rows, lo, hi)
        logger.info(f"Segment {segment.start} to {segment.end}: {stats.rows} row(s), values {stats.min} to {stats.max}.")
        return stats


def _weights_bytes(weights: GridWeights) -> int:
    m = weights.matrix
    return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes + weights.rows.nbytes + weights.cols.nbytes
               + 64 * weights.location_keys.size)


# A worker's grid and weights, set once by _init_worker (or its zero grid, by _init_coverage)
_WORKER: dict = {}


def _init_worker(da: xr.DataArray, weights_path: str) -> None:
    _WORKER["da"] = da
    _WORKER["weights"] = load_weights(weights_path)


def _run_block(item: tuple[int, BlockTask], kwargs: dict, outputs: SegmentOutputs,
               segment: Segment) -> tuple[int, float, float]:
    """One block's means, written through the outputs; returns its row count and value range."""
    part, task = item
    table = mean_areal_block(_WORKER["da"].isel(task.selection), _WORKER["weights"], step_columns=task.step_columns,
                             **kwargs)
    if table.num_rows == 0:
        return 0, np.nan, np.nan
    outputs.add(segment, part, table)
    values = table.column("value")
    return table.num_rows, float(pc.min(values).as_py()), float(pc.max(values).as_py())
