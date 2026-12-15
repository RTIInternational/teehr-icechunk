"""The NWM operational output the package reads: versions, buckets, and one record per version x configuration x
output type with its cycles, leads or lookbacks, and file names.

Forcing only for now; other output types are more records. Checked against the buckets' listings and files.
"""
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NWMVersion:
    """An NWM version: its first cycle, and the values its files' version attribute takes."""

    name: str
    first_cycle: datetime
    file_versions: frozenset[str]


VERSIONS: dict[str, NWMVersion] = {v.name: v for v in (
    NWMVersion("nwm12", datetime(2018, 9, 17, 0), frozenset({"1.2"})),  # the earliest files in the bucket
    NWMVersion("nwm20", datetime(2019, 6, 19, 14), frozenset({"2.0"})),
    # v2.1 and v2.2 are one version
    NWMVersion("nwm21", datetime(2021, 4, 20, 14), frozenset({"2.1", "2.2"})),
    NWMVersion("nwm22", datetime(2021, 4, 20, 14), frozenset({"2.1", "2.2"})),
    NWMVersion("nwm30", datetime(2023, 9, 19, 12), frozenset({"3.0"})),
    NWMVersion("nwm31", datetime(2026, 8, 18, 0), frozenset({"3.1"})),
)}
# Global attributes holding a file's version, newest convention first; v1.2 forcing files have neither
FILE_VERSION_ATTRS = ("NWM_version_number", "model_version")
# NOAA reruns some cycles on the outgoing system for up to a day after a switch, interleaved with the new version's
SWITCHOVER_GRACE = timedelta(days=1)


@dataclass(frozen=True)
class NWMBucket:
    """A public bucket of NWM operational output; both share one layout."""

    url: str
    first_day: datetime
    region: str | None = None


BUCKETS: dict[str, NWMBucket] = {b.url: b for b in (
    NWMBucket("gs://national-water-model", datetime(2018, 9, 17)),
    NWMBucket("s3://noaa-nwm-pds", datetime(2025, 1, 1), region="us-east-1"),
)}

FORCING_VARIABLES = ("U2D", "V2D", "T2D", "Q2D", "LWDOWN", "SWDOWN", "RAINRATE", "PSFC")
HOURLY = tuple(range(24))
SIX_HOURLY = (0, 6, 12, 18)


@dataclass(frozen=True)
class NWMConfiguration:
    """One version's configuration and output type: ``nwm.<YYYYMMDD>/<name>/`` holds its files,
    ``nwm.t<HH>z.<file_name>.<output_type>.<tm<MM> | f<LLL>>.<domain>.nc``."""

    version: str
    name: str
    output_type: str
    domain: str
    file_name: str
    cycle_hours: tuple[int, ...]
    # Forecast lead hours (f<LLL>); None for an analysis
    leads: tuple[int, ...] | None = None
    # An analysis' lookbacks: files tm00 to tm<lookback_hours - 1>, each valid that many hours before its cycle
    lookback_hours: int | None = None
    variables: tuple[str, ...] = FORCING_VARIABLES
    # First and last cycle in which some files are reruns on the previous version, stored unlike this version's
    mixed_cycles: tuple[datetime, datetime] | None = None

    @property
    def is_forecast(self) -> bool:
        return self.leads is not None

    @property
    def repo_name(self) -> str:
        """The repo's name, e.g. nwm31_forcing_analysis_assim."""
        return f"{self.version}_{self.name}"

    @property
    def file_pattern(self) -> re.Pattern:
        """Matches the configuration's file paths; groups are the day, the cycle hour and the tm or lead hours."""
        offset = r"f(\d{3})" if self.is_forecast else r"tm(\d{2})"
        return re.compile(
            rf"nwm\.(\d{{8}})/{self.name}/nwm\.t(\d{{2}})z\.{self.file_name}\.{self.output_type}\.{offset}"
            rf"\.{self.domain}\.nc$"
        )


# name: (domain, file name, cycle hours, lookback hours or lead hours, first version)
_FORCING_ANALYSES = {
    "forcing_analysis_assim": ("conus", "analysis_assim", HOURLY, 3, "nwm12"),
    "forcing_analysis_assim_extend": ("conus", "analysis_assim_extend", (16,), 28, "nwm20"),
    "forcing_analysis_assim_hawaii": ("hawaii", "analysis_assim", HOURLY, 3, "nwm20"),
    "forcing_analysis_assim_puertorico": ("puertorico", "analysis_assim", HOURLY, 3, "nwm21"),
    "forcing_analysis_assim_alaska": ("alaska", "analysis_assim", HOURLY, 3, "nwm30"),
}
_FORCING_FORECASTS = {
    "forcing_short_range": ("conus", "short_range", HOURLY, tuple(range(1, 19)), "nwm12"),
    "forcing_medium_range": ("conus", "medium_range", SIX_HOURLY, tuple(range(1, 241)), "nwm12"),
    "forcing_medium_range_blend": ("conus", "medium_range_blend", SIX_HOURLY, tuple(range(1, 241)), "nwm30"),
}
# The first v3.0 CONUS forcing analyses: 9 of the cycles 2023-09-19 12z to 09-20 05z are v2.2 reruns, filled with
# -9999 instead of v3.0's -999999, so they can't share an array
_MIXED_CYCLES = {("nwm30", "forcing_analysis_assim"): (datetime(2023, 9, 19, 12), datetime(2023, 9, 20, 5))}


def _since(first_version: str) -> list[str]:
    return [v for v in VERSIONS if VERSIONS[v].first_cycle >= VERSIONS[first_version].first_cycle]


CONFIGURATIONS: dict[tuple[str, str], NWMConfiguration] = {
    (c.version, c.name): c for c in [
        *(
            NWMConfiguration(v, name, "forcing", domain, file_name, cycles, lookback_hours=lookback,
                             mixed_cycles=_MIXED_CYCLES.get((v, name)))
            for name, (domain, file_name, cycles, lookback, first) in _FORCING_ANALYSES.items() for v in _since(first)
        ),
        *(
            NWMConfiguration(v, name, "forcing", domain, file_name, cycles, leads=leads)
            for name, (domain, file_name, cycles, leads, first) in _FORCING_FORECASTS.items() for v in _since(first)
        ),
    ]
}


def configuration(version: str, name: str) -> NWMConfiguration:
    """The catalog record of a version's configuration."""
    if version not in VERSIONS:
        raise ValueError(f"Unknown NWM version '{version}'; one of {sorted(VERSIONS)}.")
    record = CONFIGURATIONS.get((version, name))
    if record is None:
        known = sorted(n for v, n in CONFIGURATIONS if v == version)
        raise ValueError(f"Unsupported {version} configuration '{name}'; one of {known}.")
    return record


def version_end(version: str) -> datetime | None:
    """The first cycle after ``version``; None for the current version."""
    later = [v.first_cycle for v in VERSIONS.values() if v.first_cycle > VERSIONS[version].first_cycle]
    return min(later, default=None)


def _previous(version: str) -> NWMVersion | None:
    earlier = [v for v in VERSIONS.values() if v.first_cycle < VERSIONS[version].first_cycle]
    return max(earlier, key=lambda v: v.first_cycle, default=None)


def check_cycles(record: NWMConfiguration, first: datetime, last: datetime) -> None:
    """Raise unless cycles ``first`` to ``last`` are all of the record's version and none is a mixed cycle."""
    if last < first:
        raise ValueError(f"The end ({last}) is before the start ({first}).")
    start, end = VERSIONS[record.version].first_cycle, version_end(record.version)
    if first < start or (end is not None and last >= end):
        span = f"from {start} to before {end}" if end else f"from {start}"
        raise ValueError(f"Cycles {first} to {last} aren't all {record.version}, whose cycles run {span}.")
    mixed = record.mixed_cycles
    if mixed and first <= mixed[1] and last >= mixed[0]:
        raise ValueError(
            f"{record.repo_name} cycles {mixed[0]} to {mixed[1]} include reruns on the previous version, stored "
            f"differently; start after {mixed[1]}."
        )


# A file's day and cycle hour, from its path
_CYCLE = re.compile(r"nwm\.(\d{8})/.*nwm\.t(\d{2})z\.")


def file_version(attrs: dict) -> str | None:
    """The version a file's global attributes give, as digits (e.g. "3.0"); None when they give none."""
    for name in FILE_VERSION_ATTRS:
        if attrs.get(name):
            return str(attrs[name]).strip().removeprefix("NWM").strip().lstrip("vV")
    return None


def check_file_version(version: str, attrs: dict, url: str) -> None:
    """Raise if a file isn't of ``version``, except a rerun on the previous version within ``SWITCHOVER_GRACE`` of
    the switch, which is logged."""
    found = file_version(attrs)
    if found is None or found in VERSIONS[version].file_versions:
        return
    first, previous = VERSIONS[version].first_cycle, _previous(version)
    match = _CYCLE.search(url)
    cycle = datetime.strptime(match[1], "%Y%m%d") + timedelta(hours=int(match[2])) if match else None
    if previous is not None and found in previous.file_versions and cycle and first <= cycle < first + SWITCHOVER_GRACE:
        logger.warning(f"{url} is a v{found} rerun just after the {version} switch; kept.")
        return
    raise ValueError(f"{url} is NWM v{found}, not {version} ({'/'.join(sorted(VERSIONS[version].file_versions))}).")
