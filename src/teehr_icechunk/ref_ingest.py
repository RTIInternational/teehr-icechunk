"""Ingest of references on the run model, for reference sources: index sources (e.g. GRIB2 ``.idx``) and parsed ones
(e.g. HDF5).

A reference source lists its files (``list_source_files``), turns them into steps (``steps_from_files``) and
builds a reference table from them (``reference_table``); it also gives an empty ``template`` of its arrays.
The parent prepares ``/references``, runs the segments (in-process, or as child runs through a ``Runner``),
then records step metadata for the segments that succeeded.
"""
import logging
from dataclasses import dataclass

import icechunk as ic
import pandas as pd
import zarr

from teehr_icechunk import grid_utils as gu
from teehr_icechunk import geozarr
from teehr_icechunk import time_grid as tg
from teehr_icechunk.models import IngestGriddedDataInput
from teehr_icechunk.refs import write_virtual_refs
from teehr_icechunk.repo_const import (
    APPEND_DIM_ATTR,
    CONFIGURATION_NAME_ATTR,
    DATA_GROUP_ATTR,
    FIXED_DIMS_ATTR,
    FORECAST_LAYOUT_VERSION,
    LAYOUT_VERSION_ATTR,
    REFERENCES_GROUP_PATH,
    STATUS_COORD,
    STATUS_MEANINGS,
    TIME_ORIGIN_ATTR,
    TIME_STEP_ATTR,
    TIMESERIES_TYPE_ATTR,
)
from teehr_icechunk.sources import ParsedSource
from teehr_icechunk.segments import (
    InProcessRunner, Runner, Segment, SegmentResult, commit_rebasing, commit_segment, plan_segments, raise_failed, segment_slots,
)

logger = logging.getLogger(__name__)


def open_repo(args: IngestGriddedDataInput) -> ic.Repository:
    """The run's repository, created with the source's manifest splitting if new."""
    source = args.source
    split = getattr(source, "manifest_split_steps", None)
    return gu.configure_icechunk_s3_repo(
        source.source_bucket,
        args.dest_bucket,
        prefix=f"{args.base_prefix}/{args.configuration_name}",
        vc_credentials_kwargs=source.credentials(),
        vc_store_kwargs=source.virtual_store_kwargs,
        manifest_split=(args.append_dim, split) if split else None,
        **args.s3_storage_kwargs,
    )


def prepare(repo: ic.Repository, args: IngestGriddedDataInput, end: pd.Timestamp, listing: pd.DataFrame) -> None:
    """Create ``/references`` (or extend its axis to ``end``) and mark slots the source never publishes, in one commit.

    Every array and axis exists before any segment runs, so segments only write chunks. A new repo's arrays come from the
    source's template (e.g. the first readable file of ``listing``).
    """
    source, dim = args.source, args.append_dim
    fixed = source.fixed_axes()
    session = repo.writable_session("main")
    if tg.read_step_metadata(session.store, REFERENCES_GROUP_PATH, dim) is None:
        origin, time_step = source.time_origin(), source.time_step
        attrs = {
            APPEND_DIM_ATTR: dim, TIME_ORIGIN_ATTR: origin.isoformat(), TIME_STEP_ATTR: pd.Timedelta(time_step).isoformat(),
            CONFIGURATION_NAME_ATTR: args.configuration_name, TIMESERIES_TYPE_ATTR: source.timeseries_type(),
        }
        if fixed:
            attrs.update({FIXED_DIMS_ATTR: list(fixed), LAYOUT_VERSION_ATTR: FORECAST_LAYOUT_VERSION})
        tg.write_grid_attrs(session.store, attrs)
        template = geozarr.standardize_and_inject_geozarr(
            source.template(listing, args), fallback_crs=args.fallback_source_crs, x_dim=args.x_dim, y_dim=args.y_dim
        )
        tg.create_group(session, REFERENCES_GROUP_PATH, template, origin, time_step, dim, end, virtual=True, fixed=fixed)
        logger.info(f"Created {REFERENCES_GROUP_PATH} on a {time_step} grid from {origin} to {end}.")
    else:
        if fixed:
            tg.check_fixed_axes(session.store, REFERENCES_GROUP_PATH, fixed)
        added = tg.ensure_axis(session, REFERENCES_GROUP_PATH, end, source.time_step, dim)
        if added:
            logger.info(f"Extended {REFERENCES_GROUP_PATH} by {added} slot(s) to {end}.")
    tg.ensure_grid_name(session.store, source.grid_name())
    # Readers use /references until the run materializes /data, if it does
    if DATA_GROUP_ATTR not in tg.read_root_attrs(session.store):
        gu.write_data_group(session.store, REFERENCES_GROUP_PATH)
    axis = tg.read_step_metadata(session.store, REFERENCES_GROUP_PATH, dim).index.get_level_values(dim).unique()
    expected = source.expected_steps(axis)
    if expected is not None:
        marked = tg.mark_not_expected(session, REFERENCES_GROUP_PATH, dim, expected)
        if marked:
            logger.info(f"Marked {marked} step(s) the source never publishes as not expected.")
    if session.has_uncommitted_changes:
        session.commit(f"Prepared {REFERENCES_GROUP_PATH} through {end}")


@dataclass
class RefsWork:
    """One segment's references within the run's window: list its files, keep the steps the write mode selects,
    write and commit.

    Runs in the parent (``InProcessRunner``) or in a child run rebuilt from ``parameters``.
    """

    repo: ic.Repository
    args: IngestGriddedDataInput
    start: pd.Timestamp
    end: pd.Timestamp

    def __call__(self, segment: Segment) -> None:
        source, dim = self.args.source, self.args.append_dim
        files = source.list_source_files(max(segment.start, self.start), min(segment.end, self.end))
        stored = tg.read_step_metadata(self.repo.readonly_session("main").store, REFERENCES_GROUP_PATH, dim)
        todo = tg.select_source_steps(source.steps_from_files(files), stored, self.args.write_mode)
        # Only the segment's own slots, even if the source lists more: neighbouring segments write theirs, and the parent
        # records each segment's steps. Files published since the parent's listing can't be past its slots either.
        todo = todo.loc[segment.select(todo.index, dim)]
        todo = todo[todo.index.get_level_values(dim) <= stored.index.get_level_values(dim).max()]
        if todo.empty:
            return
        session = self.repo.writable_session("main")
        group = zarr.open_group(session.store, path=REFERENCES_GROUP_PATH.strip("/"), mode="r", zarr_format=3)
        refs = source.reference_table(source.files_for_steps(files, todo.index), self.args, group)
        refs = refs[refs.index.isin(todo.index)]
        _check_rewrites_read(todo.index.difference(refs.index.unique()), stored)
        n = write_virtual_refs(session, REFERENCES_GROUP_PATH, refs)
        commit_segment(session, f"References for {len(todo)} step(s), {segment.start} to {segment.end}")
        logger.info(f"Wrote {n} reference(s) for {len(todo)} step(s) from {segment.start} to {segment.end}.")

    def parameters(self, segment: Segment) -> dict:
        window = {"start": self.start.isoformat(), "end": self.end.isoformat()}
        return {"stage": "references", "args": self.args.model_dump(mode="json"), "segment": segment.to_dict(), "window": window}


def _check_rewrites_read(skipped: pd.Index, stored: pd.DataFrame) -> None:
    """Fail the segment if a step already written was to be rewritten but its file couldn't be read: recording the newer
    file would leave the older references in place, checked against the older file, and never retried."""
    written = skipped[(stored[STATUS_COORD].reindex(skipped) >= 0).to_numpy()]
    if len(written):
        raise RuntimeError(
            f"{len(written)} written step(s) have newer files that couldn't be read, e.g. {written[0]}; the next run "
            "retries them."
        )


def ingest_references(
    args: IngestGriddedDataInput,
    start: pd.Timestamp,
    end: pd.Timestamp,
    runner: Runner | None = None,
    segment_steps: int = 365,
    repo: ic.Repository | None = None,
) -> list[SegmentResult]:
    """Write ``/references`` for the source's steps from ``start`` to ``end``; returns each segment's outcome.

    Segments hold about ``segment_steps`` append-axis slots, aligned to the source's manifest splits. Step metadata
    is recorded for each segment that succeeds, as it finishes; a failed segment is retried by the next run.
    """
    source, dim = args.source, args.append_dim
    repo = repo or open_repo(args)
    listing = source.list_files(start, end)
    tg.check_on_grid(listing.index.get_level_values(dim), source.time_origin(), source.time_step)
    stored = tg.read_step_metadata(repo.readonly_session("main").store, REFERENCES_GROUP_PATH, dim)
    todo = tg.select_source_steps(listing, stored, args.write_mode)
    logger.info(f"{len(todo)} of {len(listing)} listed step(s) to write in '{args.write_mode}' mode.")
    if todo.empty:
        return []
    times = todo.index.get_level_values(dim)
    prepare(repo, args, times.max(), todo)
    split = getattr(source, "manifest_split_steps", None)
    segments = plan_segments(times, source.time_origin(), source.time_step, segment_slots(segment_steps, *([split] if split else [])))
    logger.info(f"Running {len(segments)} segment(s).")

    def record(result: SegmentResult) -> None:
        if result.error is not None:
            return
        steps = todo.loc[result.segment.select(todo.index, dim)]
        session = repo.writable_session("main")
        if isinstance(source, ParsedSource):
            # Files the segment skipped as missing or unreadable left their (new) steps without chunks
            present = tg.present_steps(session, REFERENCES_GROUP_PATH, args.variable_names[0], steps.index)
            if not present.all():
                logger.warning(f"{(~present).sum()} step(s) were skipped (missing or unreadable files).")
            steps = steps[present]
        if steps.empty:
            return
        tg.write_step_metadata(
            session, REFERENCES_GROUP_PATH, dim, steps.index,
            status=steps[STATUS_COORD].map(STATUS_MEANINGS.index).to_numpy(),
            source_last_modified=steps["last_modified"].to_numpy("datetime64[ms]"),
            updated_at=tg.utc_now(),
        )
        commit_rebasing(session, f"Recorded {len(steps)} step(s), {result.segment.start} to {result.segment.end}")
        logger.info(f"Recorded {len(steps)} step(s) from {result.segment.start} to {result.segment.end}.")

    work = RefsWork(repo, args, pd.Timestamp(start), pd.Timestamp(end))
    results = (runner or InProcessRunner()).run(work, segments, on_done=record)
    raise_failed(results)
    return results
