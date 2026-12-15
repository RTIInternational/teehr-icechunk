"""Mean areal values of a lazily opened grid over polygons, on any runner (the ``[mean-areal]`` extra).

The caller opens the grid, reads the polygons' weights from its weights store and names the values
(``vocabulary.resolve_teehr_mapping``). Then, in the parent:

1. ``stage_weights`` stages the weights for the segments;
2. ``zonal_work`` finds the written steps in the run's window;
3. ``run_mean_areal`` plans segments, runs them on the caller's ``Runner`` (in process, Prefect child runs, or
   control-plane jobs), writing rows through the caller's ``SegmentOutputs``, and calls the caller's ``commit`` for
   each segment that finishes, before the outputs discard what wasn't committed.

A child run reopens the grid, builds the same work with ``zonal_work(..., segment=segment)`` and calls it on the
segment. Nothing here knows the caller's tables, layers or repos.
"""
import logging
from pathlib import Path
from typing import Callable

import pandas as pd
import pyarrow as pa
import xarray as xr

from teehr_icechunk import zonal
from teehr_icechunk.grid_spec import GridSpec
from teehr_icechunk.mean_areal_plan import area_weights, written_forecast_steps, written_steps
from teehr_icechunk.outputs import SegmentOutputs
from teehr_icechunk.segments import Runner, Segment, SegmentResult, raise_failed
from teehr_icechunk.vocabulary import TeehrMapping, lead_variable_names
from teehr_icechunk.weights import GridWeights, build_weights_matrix

logger = logging.getLogger(__name__)

# Called in the parent with a finished segment and its written steps, to make its rows part of the caller's target
Commit = Callable[[Segment, pd.Index], None]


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
    mapping: TeehrMapping,
    outputs: SegmentOutputs,
    staging_dir: str | Path,
    *,
    y_dim: str,
    x_dim: str,
    start=None,
    end=None,
    segment: Segment | None = None,
    min_coverage: float = 0.9,
    task_memory_gb: float = 2.0,
    constants: dict | None = None,
    child_parameters: dict | None = None,
) -> zonal.ZonalWork | None:
    """The work on the grid's written steps from ``start`` to ``end`` (naive UTC); None when none are written.

    Built the same way in the parent and, with its ``segment`` (which clips the window), in each child.

    - ``grid_da``: CF-decoded, with a CRS and the spec's dims; ``spec`` gives its append and fixed dims.
    - ``mapping``: names the values (``variable_name``, ``unit_name``) and converts them; a forecast variable named
      by the interval each lead covers gets each lead's name.
    - ``constants``: more columns with one value for every row, e.g. a legacy ``configuration_name``.
    - ``child_parameters``: what a child run needs besides its segment to rebuild this work.
    """
    dim = spec.append_dim
    if segment is not None:
        start = segment.start if start is None else max(pd.Timestamp(start), segment.start)
        end = segment.end if end is None else min(pd.Timestamp(end), segment.end)
    fixed = {d: grid_da[d].values for d in spec.fixed_dims}
    lead_names = None
    if fixed:
        written = written_forecast_steps(grid_da, dim, fixed, start, end)
        if mapping.variable is None:
            # Named by the interval each lead covers; leads covering none (lead 0) are skipped
            lead_dim = list(fixed)[-1]
            lead_names = lead_variable_names(fixed[lead_dim], mapping, grid_da.attrs)
            written = written[written.get_level_values(lead_dim).isin(list(lead_names))]
    elif mapping.variable is None:
        raise ValueError(f"'{grid_da.name}' is named by forecast step interval, but the grid has no leads.")
    else:
        written = written_steps(grid_da, dim, start, end)[dim].to_index()
    if len(written) == 0:
        return None
    columns = {"unit_name": mapping.unit.name}
    if mapping.variable is not None:
        columns["variable_name"] = mapping.variable.name
    return zonal.ZonalWork(
        grid_da, written, dim, fixed, y_dim, x_dim, str(staging_dir), task_memory_gb, outputs,
        lead_names=lead_names,
        kernel_kwargs={"min_coverage": min_coverage, "scale": mapping.scale, "offset": mapping.offset,
                       "constants": {**(constants or {}), **columns}},
        child_parameters=dict(child_parameters or {}),
    )


def run_mean_areal(work: zonal.ZonalWork, runner: Runner, segment_steps: int, commit: Commit) -> None:
    """Run the work's segments (about ``segment_steps`` append-axis slots each) on ``runner``, committing each one
    that finishes; raises after the others finish if any failed."""
    segments = zonal.plan_zonal_segments(work.da, work.written, work.dim, segment_steps)
    logger.info(f"Computing {len(work.written)} step(s) in {len(segments)} segment(s).")

    def done(result: SegmentResult):
        try:
            if result.error is None:
                commit(result.segment, result.segment.select(work.written, work.dim))
        finally:
            work.outputs.discard(result.segment)

    raise_failed(runner.run(work, segments, on_done=done))
