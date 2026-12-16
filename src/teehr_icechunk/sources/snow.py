"""Daily snow grids: UA SWANN (public), M3Works iSnobal and CU Boulder SWE fusion (private buckets) (needs the
``[ingest]`` extra, plus ``[hdf]`` for UA SWANN and ``[tiff]`` for the others).

The private sources read their S3 keys from environment variables (``M3WORKS_AWS_ACCESS_KEY_ID`` and
``M3WORKS_AWS_SECRET_ACCESS_KEY``; ``CU_SWE_AWS_...``); a deployment that keeps them elsewhere overrides
``credentials()``.
"""
import os
import re
import urllib.error
import urllib.request
from datetime import date, datetime
from typing import Annotated, ClassVar, Literal

import obstore
import pandas as pd
import xarray as xr
from obstore.store import from_url
from pydantic import AfterValidator, Field

from teehr_icechunk.data_status import with_status
from teehr_icechunk.packed_encoding import PackedEncoding
from teehr_icechunk.repo_const import STATUS_COORD, STATUS_MEANINGS
from teehr_icechunk.sources import RETRY_CONFIG, GriddedSource, listing_frame
from teehr_icechunk.vocabulary import DEPTH_DAILY_INST, MM, SWE_DAILY_INST, TeehrMapping


def water_year(dt: date) -> int:
    """Water years start October 1."""
    return dt.year + 1 if dt.month >= 10 else dt.year


def _known_status(v: str) -> str:
    if v not in STATUS_MEANINGS:
        raise ValueError(f"status must be one of {STATUS_MEANINGS}, got '{v}'")
    return v


# Data status recorded for every step of a source that publishes one status
Status = Annotated[
    str, AfterValidator(_known_status), Field(description=f"Data status recorded for every step: one of {STATUS_MEANINGS}")
]


def env_credentials(name: str) -> dict:
    """S3 keys from ``<NAME>_AWS_ACCESS_KEY_ID`` and ``<NAME>_AWS_SECRET_ACCESS_KEY``."""
    prefix = name.upper().replace("-", "_")
    variables = {"access_key_id": f"{prefix}_AWS_ACCESS_KEY_ID", "secret_access_key": f"{prefix}_AWS_SECRET_ACCESS_KEY"}
    missing = [v for v in variables.values() if not os.environ.get(v)]
    if missing:
        raise KeyError(f"Set {' and '.join(missing)}, or override credentials().")
    return {key: os.environ[v] for key, v in variables.items()}


def _keyed_store(source: GriddedSource):
    """An obstore store for the source's bucket, signed with its credentials when it has any."""
    creds = source.credentials()
    if not creds:
        return from_url(f"{source.source_bucket}/", **source.store_kwargs)
    # A provider rather than keys: with keys, obstore adds any ambient AWS_SESSION_TOKEN to the request
    provided = {**creds, "token": None, "expires_at": None}
    return from_url(f"{source.source_bucket}/", **source.store_kwargs, credential_provider=lambda: provided)


def _listed(obj: dict, url: str, time: pd.Timestamp, status: str) -> dict:
    return {"time": time, "url": url, STATUS_COORD: status,
            "last_modified": pd.Timestamp(obj["last_modified"]).tz_convert(None)}


class UASwan4km(GriddedSource):
    """University of Arizona daily 4 km SWE and snow depth, one netCDF per day and status."""

    type: Literal["ua-swann-4km"] = "ua-swann-4km"
    # Variants that may be used; each day takes the most final one published
    status: list[str] = ["stable", "provisional", "early"]
    variables: list[str] = ["SWE", "DEPTH"]

    source_bucket: ClassVar[str] = "https://climate.arizona.edu"
    base_url: ClassVar[str] = "https://climate.arizona.edu/data/UA_SWE/DailyData_4km"
    time_step: ClassVar[pd.Timedelta] = pd.Timedelta("1D")
    # A listing row: file name, then its last-modified time (the server's local time; only compared with itself)
    row_pattern: ClassVar[re.Pattern] = re.compile(
        r'href="(UA_SWE_Depth_4km_v1_(\d{8})_(early|provisional|stable)\.nc)".*?(\d{4}-\d{2}-\d{2} \d{2}:\d{2})'
    )

    def _directory(self, wy: int) -> str | None:
        """A water year's directory listing; None when it isn't published yet."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/WY{wy}/", timeout=60) as response:
                return response.read().decode()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise

    def list_files(self, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
        """One file per day in the range: the most final allowed variant in each water year's directory."""
        start, end = start_dt.date(), end_dt.date()
        best: dict[date, dict] = {}
        for wy in range(water_year(start), water_year(end) + 1):
            listing = self._directory(wy)
            if listing is None:
                continue
            for name, stamp, status, modified in self.row_pattern.findall(listing):
                day = datetime.strptime(stamp, "%Y%m%d").date()
                if status not in self.status or not start <= day <= end:
                    continue
                if day not in best or STATUS_MEANINGS.index(status) > STATUS_MEANINGS.index(best[day][STATUS_COORD]):
                    best[day] = {
                        "time": pd.Timestamp(day),
                        "url": f"{self.base_url}/WY{wy}/{name}",
                        STATUS_COORD: status,
                        "last_modified": pd.Timestamp(modified),
                    }
        return listing_frame(list(best.values()))

    def time_origin(self) -> pd.Timestamp:
        # The archive starts with WY1982
        return pd.Timestamp("1981-10-01T00:00")

    def repo_name(self) -> str:
        return "ua_swann_4km"

    def ingest_variables(self) -> list[str]:
        return list(self.variables)

    def teehr_mappings(self) -> dict[str, TeehrMapping]:
        return {
            "SWE": TeehrMapping(MM, SWE_DAILY_INST, source_units="millimeters h20"),
            "DEPTH": TeehrMapping(MM, DEPTH_DAILY_INST, source_units="millimeters snow thickness"),
        }

    def overview_encoding(self) -> dict[str, PackedEncoding]:
        return {
            "SWE": PackedEncoding(dtype="uint16", max_value=10000, units="millimeters h20"),
            "DEPTH": PackedEncoding(dtype="uint16", max_value=8000, units="millimeters snow thickness"),
        }

    def preprocess(self, ds: xr.Dataset, url: str) -> xr.Dataset:
        return with_status(ds, url.rsplit("_", 1)[-1].removesuffix(".nc"))


class ISnobal(GriddedSource):
    """iSnobal model output from M3Works, one daily GeoTIFF per variable."""

    type: Literal["isnobal"] = "isnobal"
    domain: str = Field(..., description="Model domain, e.g. 'boise'. Each domain has its own repository.")
    variable: str = Field(default="specific_mass", description="File name prefix of the variable to ingest")
    prefix: str = Field(default="nrcs/shared", description="Key prefix above the domain directories")
    status: Status = "stable"

    source_bucket: ClassVar[str] = "s3://m3w-transfer"
    store_kwargs: ClassVar[dict] = {"region": "us-west-2", "retry_config": RETRY_CONFIG}
    virtual_store_kwargs: ClassVar[dict] = {"region": "us-west-2"}
    time_step: ClassVar[pd.Timedelta] = pd.Timedelta("1D")
    # Units per variable; only some files carry a units tag
    units: ClassVar[dict] = {"specific_mass": "kg m-2"}

    def list_files(self, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
        """Files laid out as <domain>/wy<YYYY>/run<YYYYMMDD>/<variable>_<time>.tif, listed per water year."""
        start, end = start_dt.date(), end_dt.date()
        pattern = re.compile(rf"/run\d{{8}}/{re.escape(self.variable)}_(\d{{4}}-\d{{2}}-\d{{2}}T\d{{2}}:\d{{2}}:\d{{2}})\.tif$")
        store, rows = _keyed_store(self), []
        for wy in range(water_year(start), water_year(end) + 1):
            for batch in obstore.list(store, prefix=f"{self.prefix}/{self.domain}/wy{wy}/"):
                for obj in batch:
                    match = pattern.search(obj["path"])
                    if match and start <= pd.Timestamp(match.group(1)).date() <= end:
                        url = f"{self.source_bucket}/{obj['path']}"
                        rows.append(_listed(obj, url, pd.Timestamp(match.group(1)), self.status))
        return listing_frame(rows)

    def time_origin(self) -> pd.Timestamp:
        """Start of the domain's first water year in the bucket; domains start in different years."""
        listed = obstore.list_with_delimiter(_keyed_store(self), prefix=f"{self.prefix}/{self.domain}/")
        matches = (re.search(r"/wy(\d{4})/?$", p) for p in listed["common_prefixes"])
        years = sorted(int(m.group(1)) for m in matches if m)
        if not years:
            raise ValueError(f"No water years found for iSnobal domain '{self.domain}'.")
        return pd.Timestamp(f"{years[0] - 1}-10-01T23:00")

    def repo_name(self) -> str:
        return f"isnobal_{self.domain}"

    def ingest_variables(self) -> list[str]:
        return [self.variable]

    def teehr_mappings(self) -> dict[str, TeehrMapping]:
        # 1 kg m-2 of water is 1 mm deep
        return {"specific_mass": TeehrMapping(MM, SWE_DAILY_INST, source_units=self.units["specific_mass"])}

    def overview_encoding(self) -> dict[str, PackedEncoding]:
        # Peaks near 7,700 kg m-2 (willamette_extended)
        return {"specific_mass": PackedEncoding(dtype="uint16", max_value=10000, units=self.units["specific_mass"])}

    def credentials(self) -> dict:
        return env_credentials("m3works")

    def preprocess(self, ds: xr.Dataset, url: str) -> xr.Dataset:
        # Parsed with IFD 0 (full resolution), the only variable is "0"
        time = pd.Timestamp(url.rsplit("_", 1)[-1].removesuffix(".tif"))
        ds = ds.rename({"0": self.variable}).expand_dims(time=[time])
        if self.variable in self.units:
            ds[self.variable].attrs.setdefault("units", self.units[self.variable])
        return with_status(ds, self.status)


class CUSwe(GriddedSource):
    """CU Boulder SWE fusion, one daily western U.S. GeoTIFF."""

    type: Literal["cu-swe"] = "cu-swe"
    prefix: str = Field(default="NRT", description="Key prefix of the daily files")
    variable: str = Field(default="SWE", description="Name given to the files' only band")
    status: Status = "stable"

    source_bucket: ClassVar[str] = "s3://swe-fusion"
    store_kwargs: ClassVar[dict] = {"region": "us-east-2", "retry_config": RETRY_CONFIG}
    virtual_store_kwargs: ClassVar[dict] = {"region": "us-east-2"}
    time_step: ClassVar[pd.Timedelta] = pd.Timedelta("1D")
    # The files carry no units tag; m is unconfirmed
    units: ClassVar[str] = "m"
    file_pattern: ClassVar[re.Pattern] = re.compile(r"/WW_phvrcn_(\d{8})_fscamsk_clp\.tif$")

    def _files(self) -> list[tuple[pd.Timestamp, dict]]:
        """(day, object meta) of every file under the prefix; the keys can't list the bucket root."""
        files = []
        for batch in obstore.list(_keyed_store(self), prefix=f"{self.prefix}/"):
            for obj in batch:
                match = self.file_pattern.search(obj["path"])
                if match:
                    files.append((pd.Timestamp(match.group(1)), obj))
        return files

    def list_files(self, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
        start, end = start_dt.date(), end_dt.date()
        return listing_frame([
            _listed(obj, f"{self.source_bucket}/{obj['path']}", day, self.status)
            for day, obj in self._files() if start <= day.date() <= end
        ])

    def time_origin(self) -> pd.Timestamp:
        """First day published under the prefix."""
        days = [day for day, _ in self._files()]
        if not days:
            raise ValueError(f"No CU-SWE files found under '{self.source_bucket}/{self.prefix}/'.")
        return min(days)

    def repo_name(self) -> str:
        return "cu_swe"

    def ingest_variables(self) -> list[str]:
        return [self.variable]

    def teehr_mappings(self) -> dict[str, TeehrMapping]:
        return {self.variable: TeehrMapping(MM, SWE_DAILY_INST, scale=1000.0, source_units=self.units)}

    def overview_encoding(self) -> dict[str, PackedEncoding]:
        # About 0.15 mm steps
        return {self.variable: PackedEncoding(dtype="uint16", max_value=10, units=self.units)}

    def credentials(self) -> dict:
        return env_credentials("cu-swe")

    def preprocess(self, ds: xr.Dataset, url: str) -> xr.Dataset:
        # Parsed with IFD 0 (full resolution), the only variable is "0"
        time = pd.Timestamp(self.file_pattern.search(url).group(1))
        ds = ds.rename({"0": self.variable}).expand_dims(time=[time])
        ds[self.variable].attrs.setdefault("units", self.units)
        return with_status(ds, self.status)
