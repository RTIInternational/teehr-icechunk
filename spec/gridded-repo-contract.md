# Gridded Repo Contract

Last updated: 2026-11-22 (moved here from teehr-cloud-core's `docs/gridded-repo-contract.md`)

What a gridded Icechunk repo stores, so the code that writes it (teehr-icechunk) and the readers
(teehr-icechunk's readers, teehr-cloud-core's xpublish-api, notebooks and outside users) agree.

The names below are defined in two places that must stay in step:

- `src/teehr_icechunk/repo_const.py` in this repo
- `xpublish-api/src/provider.py` in teehr-cloud-core, until it imports this package's reader

## Two shapes

| Shape | Data dims | Example |
|---|---|---|
| Analysis | `(time, y, x)` | NWM forcing analysis, UA SWANN snow |
| Forecast | `(reference_time, [member], lead_time, y, x)` | NWM forcing short range |

A forecast repo has one **step** per (cycle, [member], lead): one full map. An analysis repo has one step per
`time`. `member` is present only for ensembles.

## Groups

| Group | Contents |
|---|---|
| `/references` | Virtual references to the source files. Always written. |
| `/data` | Materialized copy of `/references`. Only if the ingest materializes. |
| `/overviews/<factor>` | Coarser levels: the mean of each `factor`×`factor` block of pixels, on the native grid. |

Readers use the group named by the `data_group` root attribute, and the overviews for zoomed-out tiles.

## Root attributes

| Attribute | Meaning | If missing |
|---|---|---|
| `append_dim` | Axis the repo grows along: `time`, or `reference_time` for forecasts | `time` |
| `time_origin`, `time_step` | First slot and step of that axis (a forecast's step is its cycle interval) | - |
| `fixed_dims` | Axes after the append axis, in order, e.g. `["lead_time"]` or `["member", "lead_time"]` | `[]` (analysis) |
| `layout_version` | On-disk layout: `1` analysis, `2` forecast axes | `1` |
| `data_group` | `/references` or `/data` | `/data` |
| `grid_name` | Grid the data is on; repos with the same name are pixel-aligned and share mean areal weights | - |
| `configuration_name` | Legacy: teehr configuration the repo holds. No longer written; repos created before keep it | - |
| `timeseries_type` | Legacy: in teehr's terms, `primary` (analysis) or `secondary` (forecast) data. No longer written; repos created before keep it | - |

Readers refuse a `layout_version` other than 1 or 2 rather than guess at the layout.

## Coordinates

| Name | Dims | Values | CF `standard_name` |
|---|---|---|---|
| `time` | `time` | Valid time | `time` (with `axis: T`) |
| `reference_time` | `reference_time` | Forecast cycle | `forecast_reference_time` |
| `member` | `member` | Ensemble member, integer | `realization` |
| `lead_time` | `lead_time` | Lead, integer hours (`units: hours`) | `forecast_period` |
| `value_time` | `(reference_time, lead_time)` | `reference_time + lead_time` | `time` |

`time` and `value_time` label the **end** of an averaging or accumulation interval, so an analysis and a
forecast on the same grid line up with `analysis.sel(time=forecast.value_time)`.

## Variable attributes

Variables keep the source's own names, units and values (e.g. NWM's `RAINRATE` in `mm s^-1`). Besides `units` and `long_name`, each variable says how its values relate to time, following CF. Windows that restart during a forecast (GEFS: every 6 h, so 3 h and 6 h windows alternate) have no CF form, so a windowed variable also gives `window_reset_hours`:

| Attribute | Values | Meaning |
|---|---|---|
| `cell_methods` | CF, e.g. `time: point`, `time: sum`, `time: mean`, `time: maximum`, `time: minimum` | How each value relates to time: an instant, or the sum, mean, maximum or minimum over a window ending at the lead |
| `window_reset_hours` | integer hours, e.g. 6, or 0 | Windowed variables only: windows restart at multiples of this many hours after the cycle, so each covers the hours since the last multiple before its lead; 0 means they never restart, so each covers the hours since the cycle (e.g. an accumulation from the cycle) |

For example, GEFS APCP at 0.25 degrees (`time: sum`, reset 6) covers 3 h at leads 3, 9, ... and 6 h at leads 6, 12, .... Readers that name or combine values by the hours they cover (`grid_spec.window_hours`) use these; a variable without them covers the hours since the lead before it.

A variable may also say what it is in TEEHR's terms. The values stay as stored; these attributes name them and convert them:

| Attribute | Meaning |
|---|---|
| `teehr:variable_name`, `teehr:variable_long_name` | TEEHR's variable |
| `teehr:variables_by_interval` | Instead of `teehr:variable_name`, for a variable named by the hours each value covers: `{"<hours>": {"name": ..., "long_name": ...}}` |
| `teehr:unit_name`, `teehr:unit_long_name` | TEEHR's unit, after conversion |
| `teehr:scale`, `teehr:offset` | The conversion into that unit: `value * scale + offset` |

Readers without them use the variable's own name and `units`, unconverted (a repo ingested before them, or someone else's).

## Spatial metadata

Each group and its gridded variables carry CF and GeoZarr metadata, written when the repo is created:

| Where | Attributes |
|---|---|
| Grid mapping coordinate (`spatial_ref` or the source's, e.g. `crs`) | CF grid mapping parameters, `crs_wkt` |
| Each gridded variable | `grid_mapping`, `proj:wkt2`, `proj:code` (EPSG CRSs only), `spatial:dimensions` (`[y, x]`), `standard_name` where known |
| Each group | `proj:wkt2`, `proj:code`, `spatial:dimensions`, `spatial:transform` (regular grids: pixel size and the outer corner of the first pixel), `Conventions` |

Overview levels carry their own `spatial:transform`.

## Time grid and per-step status

The append axis has a slot for every step from `time_origin`, whether written or not. Slots not yet
written store no chunks and read as missing. Every step also has:

| Coordinate | Meaning |
|---|---|
| `status` (int8) | `-2` not expected (the source never publishes it), `-1` not yet written, `0` early, `1` provisional, `2` stable |
| `created_at`, `updated_at` | When the step was first and last written |
| `source_last_modified` | Last modified time of the source file it came from |

These have the dims of the steps: `(time)`, or `(reference_time, [member], lead_time)`. Readers skip
steps with `status < 0`. A repo without `status` reads as fully written.

## How xpublish-api serves it

- `GET /api/datasets/{id}/metadata` returns `append_dim`, `fixed_dims` and `layout_version`, so the frontend
  knows whether to show forecast controls.
- `GET /api/datasets/{id}/coords/{name}` returns only values with a written step, e.g. cycles with any
  written lead.
- Tiles and EDR select a forecast step with query parameters named after its dims:
  `reference_time=…&lead_time=3[&member=…]`. EDR's `datetime` selects cycles.

## Changing the contract

- Adding a name is safe: give it a default when missing, and update both places listed above.
- The golden snapshots in `tests/fixtures/` pin what an analysis and a forecast repo store. A change
  that alters them is a contract change: record new ones only deliberately (`RECORD_GOLDEN=1`).
- Renaming one, or changing a value's meaning, breaks existing repos and readers.
- Bump `layout_version` only for an on-disk change existing readers can't handle. Deploy readers that
  know the new version before writing any repo that uses it.
