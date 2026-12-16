"""TEEHR's names for source variables: resolving them, stamping them as attributes, reading them back, and GEFS
names by interval."""
import pytest
import zarr

from teehr_icechunk.grid_spec import window_hours
from teehr_icechunk.sources.gefs_reforecast import GEFSv12Reforecast
from teehr_icechunk.vocabulary import (
    MM, MM_PER_S, SWE_DAILY_INST, TeehrMapping, Variable, mapping_from_attrs, resolve_teehr_mapping,
    teehr_attrs, write_teehr_attrs,
)

CU_SWE = TeehrMapping(MM, SWE_DAILY_INST, scale=1000.0, source_units="m")
GEFS = TeehrMapping(MM_PER_S, source_units="kg m-2 s-1", variables_by_interval={
    3: Variable(name="r_3hr", long_name="3-Hour"), 6: Variable(name="r_6hr", long_name="6-Hour"),
})


def test_form_defaults_still_use_the_mapping():
    """Forms such as Prefect's send every field, defaults included, so defaults mustn't count as overrides."""
    form = dict(variable_name=None, unit_name=None, value_scale=1.0, value_offset=0.0)
    assert resolve_teehr_mapping("SWE", {"units": "m"}, CU_SWE, **form) is CU_SWE


def test_mapping_falls_back_to_the_stored_attrs():
    assert resolve_teehr_mapping("SWE", {"units": "m", **teehr_attrs(CU_SWE)}).variable == CU_SWE.variable


def test_explicit_names_override_the_mapping():
    mapping = resolve_teehr_mapping("SWE", {"units": "m", "long_name": "Snow water"}, CU_SWE, variable_name="swe",
                                    unit_name="cm", value_scale=100.0)
    assert (mapping.variable.name, mapping.variable.long_name, mapping.unit.name, mapping.scale) == (
        "swe", "Snow water", "cm", 100.0
    )


@pytest.mark.parametrize("kwargs, mapping, units, match", [
    ({"variable_name": "v"}, CU_SWE, "m", "unit_name"),
    ({"unit_name": "mm"}, CU_SWE, "m", "variable_name"),
    ({"value_scale": 2.0}, CU_SWE, "m", "variable_name"),
    ({}, None, "m", "no teehr mapping"),
    ({}, CU_SWE, "millimeters h20", "is for 'm'"),  # stored in other units than the mapping is for
])
def test_incomplete_unknown_or_mismatched_names_raise(kwargs, mapping, units, match):
    with pytest.raises(ValueError, match=match):
        resolve_teehr_mapping("SWE", {"units": units}, mapping, **kwargs)


def test_attrs_round_trip():
    attrs = teehr_attrs(CU_SWE)
    assert attrs["teehr:variable_name"] == "swe_daily_inst" and attrs["teehr:scale"] == 1000.0
    back = mapping_from_attrs({"units": "m", **attrs})
    assert (back.variable, back.unit, back.scale, back.offset) == (SWE_DAILY_INST, MM, 1000.0, 0.0)
    assert mapping_from_attrs({"units": "m"}) is None and teehr_attrs(None) == {}


def test_per_interval_names_round_trip_as_attrs():
    attrs = teehr_attrs(GEFS)
    assert "teehr:variable_name" not in attrs
    assert attrs["teehr:variables_by_interval"] == {"3": {"name": "r_3hr", "long_name": "3-Hour"},
                                                    "6": {"name": "r_6hr", "long_name": "6-Hour"}}
    back = mapping_from_attrs(attrs)
    assert (back.variable, back.variables_by_interval, back.unit) == (None, GEFS.variables_by_interval, MM_PER_S)


def _names(leads, mapping, attrs):
    return {lead: mapping.variable_for(hours).name for lead, hours in window_hours(leads, attrs).items()}


def test_gefs_leads_are_named_by_the_interval_they_cover():
    """3-hourly leads to 240 h, then 6-hourly; lead 0 covers no interval and gets no name."""
    leads = [*range(0, 241, 3), *range(246, 841, 6)]
    names = _names(leads, GEFS, {})
    assert 0 not in names and len(names) == len(leads) - 1
    assert {names[3], names[240]} == {"r_3hr"} and {names[246], names[840]} == {"r_6hr"}
    with pytest.raises(ValueError, match="12-hour"):
        GEFS.variable_for(12)
    assert CU_SWE.variable_for(24) == SWE_DAILY_INST


@pytest.mark.parametrize("variable, prefix, unit", [
    ("APCP_surface", "precipitation", "mm"), ("TMAX_2m", "temperature", "C"), ("TMIN_2m", "temperature", "C"),
])
def test_gefs_reforecast_windows_are_named_by_the_hours_they_cover(variable, prefix, unit):
    """Windows restart every 6 h: 0.25 degree leads alternate 3 h and 6 h windows; 0.5 degree leads are all 6 h."""
    source = GEFSv12Reforecast(grid="0p25")
    mapping = source.teehr_mappings()[variable]
    attrs = source.template()[variable].attrs
    names = _names(range(3, 241, 3), mapping, attrs)
    stat = {"APCP_surface": "sum", "TMAX_2m": "max", "TMIN_2m": "min"}[variable]
    assert [names[lead] for lead in (3, 6, 9, 240)] == [
        f"{prefix}_3hr_{stat}", f"{prefix}_6hr_{stat}", f"{prefix}_3hr_{stat}", f"{prefix}_6hr_{stat}"
    ]
    assert set(_names(range(246, 841, 6), mapping, attrs).values()) == {f"{prefix}_6hr_{stat}"}
    assert mapping.unit.name == unit and mapping.check_units(variable, attrs["units"]) is None


def test_gefs_mappings_and_packing_agree_on_units():
    """A source's mapping and overview packing of a variable must be for the same stored units."""
    source = GEFSv12Reforecast(grid="0p25")
    for name, packing in source.overview_encoding().items():
        mapping = source.teehr_mappings().get(name)
        assert mapping is None or mapping.source_units == packing.units, name


def test_write_teehr_attrs_stamps_every_group_and_drops_stale_ones():
    store = zarr.storage.MemoryStore()
    root = zarr.open_group(store, mode="w", zarr_format=3)
    for group in ("references", "data", "overviews/2"):
        root.create_array(f"{group}/SWE", shape=(2,), dtype="float32", attributes={"units": "m"})
    # Without a mapping now, so its teehr attributes are stale
    root.create_array("data/other", shape=(2,), dtype="float32", attributes={"units": "m", "teehr:variable_name": "x"})

    assert write_teehr_attrs(store, {"SWE": CU_SWE})
    root = zarr.open_group(store, mode="r", zarr_format=3)
    for group in ("references", "data", "overviews/2"):
        attrs = root[f"{group}/SWE"].attrs
        assert (attrs["units"], attrs["teehr:variable_name"], attrs["teehr:scale"]) == ("m", "swe_daily_inst", 1000.0)
    assert dict(root["data/other"].attrs) == {"units": "m"}
    assert not write_teehr_attrs(store, {"SWE": CU_SWE})  # nothing left to change

    # A variable stored in other units than its mapping is for is refused, not misnamed
    with pytest.raises(ValueError, match="is for 'millimeters h20'"):
        write_teehr_attrs(store, {"SWE": TeehrMapping(MM, SWE_DAILY_INST, source_units="millimeters h20")})
