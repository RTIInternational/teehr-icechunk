"""Mean areal values of a lazily opened grid over polygons, on any runner (the ``[mean-areal]`` extra).

The caller opens the grid and reads the polygons' weights from its weights store. Then, in the parent:

1. ``stage_weights`` stages the weights for the segments;
2. ``zonal_work`` finds the written steps in the run's window;
3. ``run_mean_areal`` plans segments and runs them on the caller's ``Runner`` (in process, Prefect child runs, or
   control-plane jobs), writing rows through the caller's ``SegmentOutputs``; it commits them once, when every
   segment succeeded (as the control plane's ``ShardOutputs``).

A child run reopens the grid, builds the same work with ``zonal_work(..., segment=segment)`` and calls it on the
segment.

Rows are neutral: each polygon's ``location_key`` (and ``layer``), ``value_time``, a forecast's ``reference_time`` and
``member``, ``value``, and for values covering windows that vary by lead, ``period_start`` and ``period_end``. What
the values are called (dataset, variable, unit) is the outputs' business; nothing here knows the caller's tables.
"""
import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import xarray as xr

from teehr_icechunk import zonal
from teehr_icechunk.grid_spec import GridSpec, time_method, window_hours
from teehr_icechunk.mean_areal_plan import area_weights, written_forecast_steps, written_steps
from teehr_icechunk.outputs import SegmentOutputs
from teehr_icechunk.repo_const import WINDOWED_CELL_METHODS
from teehr_icechunk.segments import Runner, Segment, SegmentResult, raise_failed
from teehr_icechunk.weights import GridWeights, build_weights_matrix

logger = logging.getLogger(__name__)

def stage_weights(grid_da: xr.DataArray, weights: pa.Table | pd.DataFrame, staging_dir: str | Path,
                  y_dim: str) -> GridWeights:
    """Save the weights (``weights.WEIGHTS_SCHEMA`` columns, of one or more layers) where the run's segments load
    them, scaled by pixel area on geographic grids; returns them, e.g. to check their keys.

    ``staging_dir`` must be visible to every segment (a shared volume when they run in child runs).
    """
    df = weights.to_pandas() if isinstance(weights, pa.Table) else weights.copy()
    if df.empty:
        raise ValueError("No weights to stage.")
    df["weight"] = area_weights(df, grid_da, y_dim)
    staged = build_weights_matrix(df)
    Path(staging_dir).mkdir(parents=True, exist_ok=True)
    zonal.save_weights(Path(staging_dir) / zonal.WEIGHTS_FILE, staged)
    logger.info(f"Staged weights of {staged.location_keys.size} polygon(s) on {staged.rows.size} pixel(s).")
    return staged


def zonal_work(
    grid_da: xr.DataArray,
    spec: GridSpec,
    outputs: SegmentOutputs,
    staging_dir: str | Path,
    *,
    y_dim: str,
    x_dim: str,
    start=None,
    end=None,
    segment: Segment | None = None,
    scale: float = 1.0,
    offset: float = 0.0,
    windowed: bool | None = None,
    min_coverage: float = 0.9,
    task_memory_gb: float = 2.0,
    constants: dict | None = None,
    child_parameters: dict | None = None,
) -> zonal.ZonalWork | None:
    """The work on the grid's written steps from ``start`` to ``end`` (naive UTC); None when none are written.

    Built the same way in the parent and, with its ``segment`` (which clips the window), in each child.

    - ``grid_da``: CF-decoded, with a CRS and the spec's dims; ``spec`` gives its append and fixed dims.
    - ``scale``, ``offset``: applied to the means (``value * scale + offset``), e.g. a unit conversion.
    - ``windowed``: whether a forecast's values cover windows (``grid_spec.window_hours``), so rows carry them and
      leads covering none (lead 0) are skipped. None takes it from the variable's CF ``cell_methods`` along time.
    - ``constants``: more columns with one value for every row.
    - ``child_parameters``: what a child run needs besides its segment to rebuild this work.
    """
    dim = spec.append_dim
    if segment is not None:
        start = segment.start if start is None else max(pd.Timestamp(start), segment.start)
        end = segment.end if end is None else min(pd.Timestamp(end), segment.end)
    fixed = {d: grid_da[d].values for d in spec.fixed_dims}
    lead_windows = None
    if fixed:
        written = written_forecast_steps(grid_da, dim, fixed, start, end)
        if windowed is None:
            windowed = time_method(grid_da.attrs) in WINDOWED_CELL_METHODS
        if windowed:
            lead_dim = list(fixed)[-1]
            lead_windows = window_hours(fixed[lead_dim], grid_da.attrs)
            written = written[written.get_level_values(lead_dim).isin(list(lead_windows))]
    else:
        written = written_steps(grid_da, dim, start, end)[dim].to_index()
    if len(written) == 0:
        return None
    return zonal.ZonalWork(
        grid_da, written, dim, fixed, y_dim, x_dim, str(staging_dir), task_memory_gb, outputs,
        lead_windows=lead_windows,
        kernel_kwargs={"min_coverage": min_coverage, "scale": scale, "offset": offset, "constants": constants or {}},
        child_parameters=dict(child_parameters or {}),
    )


def run_mean_areal(work: zonal.ZonalWork, runner: Runner, segment_steps: int) -> None:
    """Run the work's segments (about ``segment_steps`` append-axis slots each) on ``runner`` and commit their rows
    in one commit, or none: the outputs adopt each segment as it finishes and commit once every segment succeeded.
    Whatever wasn't committed is discarded, so a failed run leaves the target as it was and raises."""
    segments = zonal.plan_zonal_segments(work.da, work.written, work.dim, segment_steps)
    logger.info(f"Computing {len(work.written)} step(s) in {len(segments)} segment(s).")

    def adopt(result: SegmentResult):
        if result.error is None:
            work.outputs.adopt(result.segment, result.segment.select(work.written, work.dim), result.attempt)

    try:
        raise_failed(runner.run(work, segments, on_done=adopt))
        work.outputs.commit()
    finally:
        work.outputs.discard()
