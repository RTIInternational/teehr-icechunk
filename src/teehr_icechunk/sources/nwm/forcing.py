"""NWM operational forcing grids (analyses and forecasts), as virtual references to the netCDF files.

Needs the ``[ingest]`` and ``[hdf]`` extras.
"""
import fnmatch
import logging
from datetime import datetime
from functools import partial
from typing import ClassVar, Literal, Optional

import numpy as np
import obstore
import pandas as pd
import xarray as xr
from obspec_utils.readers import BlockStoreReader
from obstore.store import from_url
from pydantic import Field, model_validator

from teehr_icechunk.concurrency import resolve_budget, run_concurrent_map
from teehr_icechunk.data_status import with_status
from teehr_icechunk.packed_encoding import PackedEncoding
from teehr_icechunk.repo_const import LEAD_TIME, REFERENCE_TIME, STATUS_COORD
from teehr_icechunk.sources import RETRY_CONFIG, ParsedSource, listing_frame
from teehr_icechunk.sources.nwm import catalog
from teehr_icechunk.vocabulary import MM_PER_S, RAINRATE_HOURLY_MEAN, TeehrMapping

logger = logging.getLogger(__name__)


class NWMForcing(ParsedSource):
    """NWM operational analysis and forecast forcing grids, one repo per version and configuration.

    Analysis files are one step per valid hour (``t_minus_hours`` picks which lookback), forecast files one step
    per (cycle, lead).
    """

    type: Literal["nwm"] = "nwm"
    nwm_configuration: str = Field(default="forcing_analysis_assim", description="NWM configuration, e.g. 'forcing_analysis_assim'")
    nwm_version: str = Field(default="nwm31", description="NWM version, e.g. 'nwm31'. Validated against the source files.")
    output_type: str = Field(default="forcing", description="Output component of the configuration")
    variable_name: str = Field(default="RAINRATE", description="NWM variable to ingest")
    grid: str = Field(
        default="nwm30_conus_forcing",
        description="Grid the configuration's files are on; keys the pixel coverage weights"
    )
    t_minus_hours: Optional[list[int]] = Field(
        default=[2],
        description=(
            "Analysis hours (tmXX) to ingest. tm02 is the most recent analysis for each valid hour and matches "
            "the warehouse's existing NWM forcing rows."
        ),
    )
    ignore_missing_file: bool = Field(default=True, description="Skip a day with no files rather than fail")
    bucket: Literal["gs://national-water-model", "s3://noaa-nwm-pds"] = Field(
        default="gs://national-water-model",
        description=(
            "Bucket to read the files from; same layout in both. s3://noaa-nwm-pds (us-east-1, 2025-01-01 "
            "onward) reads in-region with no NAT transfer cost; GCS has the full history."
        ),
    )

    # The parser reads HDF5 metadata in blocks; NWM's is scattered in small pieces, so 64 KB blocks
    # read 0.66 MB per file against 8.4 MB with the 1 MB default
    parser_kwargs: ClassVar[dict] = {"reader_factory": partial(BlockStoreReader, block_size=64 * 1024)}

    @model_validator(mode="after")
    def _supported_configuration(self) -> "NWMForcing":
        record = catalog.configuration(self.nwm_version, self.nwm_configuration)
        if self.output_type != record.output_type:
            raise ValueError(f"{record.repo_name} has output type '{record.output_type}', not '{self.output_type}'.")
        if self.variable_name not in record.variables:
            raise ValueError(f"Unknown {record.output_type} variable '{self.variable_name}'; one of {record.variables}.")
        if not record.is_forecast and self.t_minus_hours and max(self.t_minus_hours) >= record.lookback_hours:
            raise ValueError(f"{record.repo_name} has lookbacks tm00 to tm{record.lookback_hours - 1:02d}.")
        return self

    @property
    def _record(self) -> catalog.NWMConfiguration:
        return catalog.configuration(self.nwm_version, self.nwm_configuration)

    @property
    def _is_forecast(self) -> bool:
        return self._record.is_forecast

    @property
    def source_bucket(self) -> str:
        return self.bucket

    @property
    def time_step(self) -> pd.Timedelta:
        # Analysis grids are hourly; a forecast's step is its cycle interval
        if not self._is_forecast:
            return pd.Timedelta("1h")
        return pd.Timedelta(hours=24 // len(self._record.cycle_hours))

    @property
    def manifest_split_steps(self) -> int:
        # A new repo's manifests split every ~30 days of append-axis slots (valid hours, or cycles), so a commit
        # rewrites only the month it touches: 720 hourly slots, or 120 six-hourly medium range cycles
        return int(pd.Timedelta(days=30) / self.time_step)

    @property
    def store_kwargs(self) -> dict:
        # Both buckets are public
        kwargs = {"retry_config": RETRY_CONFIG, "skip_signature": True}
        region = catalog.BUCKETS[self.bucket].region
        if region:
            return {**kwargs, "region": region}
        # Keep GCS on IPv6, which skips the NAT gateway: object_store shuffles DNS answers by default,
        # undoing the IPv6-first order from /etc/gai.conf (teehr-cloud-platform #36)
        return {**kwargs, "client_options": {"randomize_addresses": False}}

    @property
    def virtual_store_kwargs(self) -> dict:
        region = catalog.BUCKETS[self.bucket].region
        if region:
            return {"region": region}
        # IPv6 for GCS, as in store_kwargs
        return {"opts": {"randomize_addresses": "false"}}

    @property
    def materialize_by_default(self) -> bool:
        # noaa-nwm-pds reads are free and in-region, so only overviews are stored; GCS reads pay NAT, so read once
        return catalog.BUCKETS[self.bucket].region is None

    def list_files(self, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
        """One file per step in the range (valid hours, or forecast cycles), with its last modified time, from one
        listing per day."""
        record = self._record
        # An analysis file is valid tm hours before its cycle, so the cycles are the range shifted by the tm hours,
        # and files valid outside it are dropped below
        shifts = [] if record.is_forecast else [pd.Timedelta(hours=h) for h in (self.t_minus_hours or [0])]
        first = pd.Timestamp(start_dt) + min(shifts, default=pd.Timedelta(0))
        last = pd.Timestamp(end_dt) + max(shifts, default=pd.Timedelta(0))
        catalog.check_cycles(record, first, last)
        if first.normalize() < catalog.BUCKETS[self.bucket].first_day:
            raise ValueError(f"{self.bucket} holds {catalog.BUCKETS[self.bucket].first_day:%Y-%m-%d} onward.")
        rows = []
        for url, modified in self._list_days(record, first, last).items():
            match = record.file_pattern.search(url)
            if match is None:
                raise ValueError(f"Unexpected NWM file name: {url}")
            day, hour, offset = match.groups()
            cycle = pd.Timestamp(day) + pd.Timedelta(hours=int(hour))
            if not first.floor("h") <= cycle <= last.floor("h"):
                continue
            if record.is_forecast:
                key = {REFERENCE_TIME: cycle, LEAD_TIME: int(offset)}
            elif self.t_minus_hours is None or int(offset) in self.t_minus_hours:
                key = {"time": cycle - pd.Timedelta(hours=int(offset))}
            else:
                continue
            # NWM's operational archive has no provisional versions
            rows.append({**key, "url": url, STATUS_COORD: "stable", "last_modified": modified})
        if not rows:
            raise ValueError(f"No {record.repo_name} files from {first} to {last} in {self.bucket}.")
        listing = listing_frame(rows, (REFERENCE_TIME, LEAD_TIME) if record.is_forecast else ("time",))
        if not record.is_forecast:
            listing = listing[(listing.index >= pd.Timestamp(start_dt)) & (listing.index <= pd.Timestamp(end_dt))]
        if listing.index.has_duplicates:
            dupes = listing.index[listing.index.duplicated()].unique()
            raise ValueError(f"{len(dupes)} step(s) have more than one file, e.g. {dupes[0]}; check t_minus_hours.")
        return listing

    def _list_days(self, record: catalog.NWMConfiguration, first: pd.Timestamp, last: pd.Timestamp) -> dict:
        """Each of the configuration's files on the days from ``first`` to ``last``, with its last modified time."""
        store = from_url(f"{self.bucket}/", **self.store_kwargs)
        days = pd.date_range(first.normalize(), last.normalize(), freq="D")

        def list_day(day: pd.Timestamp) -> dict:
            prefix = f"nwm.{day:%Y%m%d}/{record.name}/"
            pattern = f"{prefix}nwm.*.{record.output_type}*"
            found = {
                f"{self.bucket}/{obj['path']}": pd.Timestamp(obj["last_modified"]).tz_convert(None)
                for batch in obstore.list(store, prefix=prefix) for obj in batch
                if fnmatch.fnmatch(obj["path"], pattern)
            }
            if not found and not self.ignore_missing_file:
                raise FileNotFoundError(f"No NWM files in {self.bucket}/{pattern}")
            return found

        listed = {}
        for found in run_concurrent_map(list_day, days, max_workers=resolve_budget().io):
            listed.update(found)
        return listed

    def time_origin(self) -> pd.Timestamp:
        start = pd.Timestamp(catalog.VERSIONS[self.nwm_version].first_cycle)
        if self._is_forecast:
            # The version's first cycle of this configuration
            return start.ceil(self.time_step)
        # A tmXX file of the version's first cycle is valid XX hours before it
        return start - pd.Timedelta(hours=max(self.t_minus_hours or [0]))

    def repo_name(self) -> str:
        return self._record.repo_name

    def ingest_variables(self) -> list[str]:
        return [self.variable_name]

    def grid_name(self) -> str:
        return self.grid

    def _rainrate_units(self) -> str:
        """RAINRATE's units string, which NWM changed in version 2.1 (nwm22)."""
        return "mm s-1" if self.nwm_version == "nwm20" else "mm s^-1"

    def teehr_mappings(self) -> dict[str, TeehrMapping]:
        return {"RAINRATE": TeehrMapping(MM_PER_S, RAINRATE_HOURLY_MEAN, source_units=self._rainrate_units())}

    def overview_encoding(self) -> dict[str, PackedEncoding]:
        return {"RAINRATE": PackedEncoding(dtype="uint16", max_value=0.075, units=self._rainrate_units())}

    def lead_times(self) -> list[int] | None:
        return list(self._record.leads) if self._is_forecast else None

    def preprocess(self, ds: xr.Dataset, url: str) -> xr.Dataset:
        catalog.check_file_version(self.nwm_version, ds.attrs, url)
        if not self._is_forecast:
            return with_status(ds, "stable")
        # A forecast file becomes one (cycle, lead) step, both from its name. Its own reference_time
        # and valid time are dropped (an analysis file's reference_time is its valid time).
        day, hour, lead = self._record.file_pattern.search(url).groups()
        step = {REFERENCE_TIME: [pd.Timestamp(day) + pd.Timedelta(hours=int(hour))], LEAD_TIME: np.array([int(lead)], "int32")}
        timed = [name for name in ds.data_vars if "time" in ds[name].dims]
        ds = ds.drop_vars([name for name in (REFERENCE_TIME, "time") if name in ds.variables]).isel(time=0)
        # Only the gridded variables take the step dims; scalars such as the grid mapping stay scalar
        ds = ds.assign({name: ds[name].expand_dims(step) for name in timed})
        return with_status(ds, "stable", dim=REFERENCE_TIME)
