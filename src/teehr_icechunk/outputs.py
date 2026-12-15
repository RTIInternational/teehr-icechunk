"""Where zonal segments put their rows (the ``[mean-areal]`` extra).

Segments write through ``SegmentOutputs`` in worker processes and child runs; the run's ``commit`` callback, in the
parent, makes each finished segment's rows part of the caller's target, and the outputs then discard what of the
segment wasn't committed (after a commit, or a failure). ``ParquetOutputs`` stages rows as Parquet files for the
caller to load, e.g. with Spark; others (e.g. Iceberg data files committed by the parent) implement the same three
methods.
"""
import os
import shutil
import uuid
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Protocol

import pyarrow as pa
import pyarrow.parquet as pq

from teehr_icechunk.segments import Segment

SCHEMA_FILE = "schema.arrow"


class SegmentOutputs(Protocol):
    """Where a run's segments put their rows. It must pickle: worker processes write through it, and a child run
    builds its own on the same location."""

    def start(self, segment: Segment) -> None:
        """Begin a segment, dropping an earlier attempt's rows."""

    def add(self, segment: Segment, part: int, table: pa.Table) -> None:
        """Write one block's rows; ``part`` numbers the segment's blocks."""

    def discard(self, segment: Segment) -> None:
        """Remove the segment's rows that weren't committed."""


@dataclass
class ParquetOutputs:
    """Rows staged as Parquet part files, one directory per segment under ``root``, for the caller's commit to load.

    ``renames`` and the schema saved with ``save_schema`` shape rows to the caller's table, e.g.
    ``{"location_key": "location_id"}``: columns are renamed, ordered and cast to the schema, missing nullable
    columns are filled with nulls and others dropped. The parent saves the schema; child runs read it from ``root``.
    """

    root: str
    renames: dict[str, str] = field(default_factory=dict)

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
        return Path(self.root) / f"segment-{segment.start:%Y%m%d%H}-{segment.end:%Y%m%d%H}"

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

    def discard(self, segment: Segment) -> None:
        shutil.rmtree(self.segment_dir(segment), ignore_errors=True)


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
