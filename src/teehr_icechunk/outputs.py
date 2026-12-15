"""Where zonal segments put their rows (the ``[mean-areal]`` extra), as the control plane's ``ShardOutputs``.

Segments add rows from worker processes and child runs. The parent adopts each segment as it finishes and commits
once every segment succeeded, so a run's rows land in one commit or none; then it discards whatever wasn't
committed. ``ParquetOutputs`` keeps rows as Parquet files; others (e.g. Iceberg data files the
parent commits) implement the same methods.
"""
import os
import shutil
import uuid
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable, Protocol

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from teehr_icechunk.segments import Segment

SCHEMA_FILE = "schema.arrow"
SEGMENT_PREFIX = "segment-"


class SegmentOutputs(Protocol):
    """Where a run's segments put their rows.

    It must pickle: worker processes get a copy to ``add`` through, and a child run builds its own on the same
    location. ``adopt``, ``commit`` and ``discard`` run in the parent only.
    """

    def start(self, segment: Segment) -> None:
        """Begin a segment, dropping an earlier attempt's rows."""

    def add(self, segment: Segment, part: int, table: pa.Table) -> None:
        """Write one block's rows; ``part`` numbers the segment's blocks."""

    def adopt(self, segment: Segment, steps: pd.Index) -> None:
        """Take over a finished segment's rows, holding ``steps``, for the commit."""

    def commit(self) -> None:
        """Make every adopted segment's rows part of the target, in one commit."""

    def discard(self) -> None:
        """Remove every row that wasn't committed (failed or unadopted segments; everything if the commit failed)."""


@dataclass
class ParquetOutputs:
    """Rows as Parquet part files, one directory per segment under ``root``.

    The committed files are the output, unless ``load`` copies them into a table at the commit (e.g. a Spark load),
    given the committed segments' directories and steps. ``load`` stays in the parent: copies sent to worker
    processes leave it out.

    ``renames`` and the schema saved with ``save_schema`` shape rows to the caller's table, e.g.
    ``{"location_key": "location_id"}``: columns are renamed, ordered and cast to the schema, missing nullable
    columns are filled with nulls and others dropped. The parent saves the schema; child runs read it from ``root``.
    """

    root: str
    renames: dict[str, str] = field(default_factory=dict)
    load: Callable[[list[Path], pd.Index], None] | None = field(default=None, repr=False, compare=False)
    adopted: dict[Segment, pd.Index] = field(default_factory=dict, repr=False, compare=False)
    committed: bool = False

    def __getstate__(self) -> dict:
        return {**self.__dict__, "load": None, "adopted": {}}

    def save_schema(self, schema: pa.Schema) -> None:
        Path(self.root).mkdir(parents=True, exist_ok=True)
        Path(self.root, SCHEMA_FILE).write_bytes(schema.serialize().to_pybytes())
        self.__dict__.pop("schema", None)

    @cached_property
    def schema(self) -> pa.Schema | None:
        path = Path(self.root, SCHEMA_FILE)
        return pa.ipc.read_schema(pa.py_buffer(path.read_bytes())) if path.exists() else None

    def segment_dir(self, segment: Segment) -> Path:
        """Where a segment's part files go."""
        return Path(self.root) / f"{SEGMENT_PREFIX}{segment.start:%Y%m%d%H}-{segment.end:%Y%m%d%H}"

    def start(self, segment: Segment) -> None:
        out = self.segment_dir(segment)
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)

    def add(self, segment: Segment, part: int, table: pa.Table) -> None:
        table = table.rename_columns([self.renames.get(name, name) for name in table.column_names])
        if self.schema is not None:
            table = conform(table, self.schema)
        path = self.segment_dir(segment) / f"part-{part:05d}.parquet"
        # Renamed into place, so a part file is never half written
        tmp = f"{path}.{uuid.uuid4().hex}.tmp"
        pq.write_table(table, tmp)
        os.replace(tmp, path)

    def adopt(self, segment: Segment, steps: pd.Index) -> None:
        self.adopted[segment] = steps

    def commit(self) -> None:
        if self.adopted and self.load is not None:
            segments = sorted(self.adopted, key=lambda s: s.start)
            steps = self.adopted[segments[0]].append([self.adopted[s] for s in segments[1:]])
            self.load([self.segment_dir(s) for s in segments], steps)
        self.committed = True

    def discard(self) -> None:
        keep = {self.segment_dir(s) for s in self.adopted} if self.committed else set()
        for path in Path(self.root).glob(f"{SEGMENT_PREFIX}*"):
            if path not in keep:
                shutil.rmtree(path, ignore_errors=True)


def conform(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Order and cast ``table``'s columns to ``schema``."""
    arrays = []
    for f in schema:
        if f.name in table.column_names:
            arrays.append(table[f.name].cast(f.type))
        elif f.nullable:
            arrays.append(pa.nulls(table.num_rows, f.type))
        else:
            raise ValueError(f"No values for non-nullable column '{f.name}'.")
    return pa.Table.from_arrays(arrays, schema=schema)
