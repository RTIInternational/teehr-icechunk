"""Coverage weights of polygons on a grid: the weights table and its stores, the sparse zone-by-pixel matrix, and
coverage-weighted means.

A polygon is its ``layer`` and ``location_key``: a key alone may name polygons of several layers. The matrix and
means are copied from teehr's ``teehr.fetching.nwm.grid_utils`` (legacy teehr is frozen; ADR-0015).
"""
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Optional, Protocol, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow import fs
from scipy import sparse

# Columns of a weights table
GRID_NAME = "grid_name"
LAYER = "layer"
LOCATION_KEY = "location_key"
WEIGHTS_SCHEMA = pa.schema([
    pa.field(GRID_NAME, pa.string(), nullable=False),
    pa.field(LAYER, pa.string(), nullable=False),
    pa.field(LOCATION_KEY, pa.string(), nullable=False),
    pa.field("row", pa.int64(), nullable=False),
    pa.field("col", pa.int64(), nullable=False),
    pa.field("fraction_covered", pa.float32(), nullable=False),
])


def weights_table(weights_df: pd.DataFrame, grid_name: str, layer: str) -> pa.Table:
    """A layer's weights on a grid (e.g. from ``zonal.weights_for_grid``) as a weights table (``WEIGHTS_SCHEMA``)."""
    n = len(weights_df)
    return pa.table({
        GRID_NAME: pa.repeat(grid_name, n),
        LAYER: pa.repeat(layer, n),
        LOCATION_KEY: pa.array(weights_df[LOCATION_KEY].astype(str), pa.string()),
        "row": pa.array(weights_df["row"], pa.int64()),
        "col": pa.array(weights_df["col"], pa.int64()),
        "fraction_covered": pa.array(weights_df["fraction_covered"], pa.float32()),
    }, schema=WEIGHTS_SCHEMA)


class WeightsStore(Protocol):
    """Where weights tables are kept: one per (grid, layer), shared by every dataset on that grid."""

    def read(self, grid_name: str, layer: str) -> pa.Table:
        """The layer's weights on the grid (``WEIGHTS_SCHEMA``); empty when there are none."""

    def write(self, weights: pa.Table) -> None:
        """Replace the weights of each (grid, layer) in ``weights``."""


@dataclass(frozen=True)
class FileWeightsStore:
    """Weights as Parquet files, ``<root>/<grid_name>/<layer>.parquet``; ``root`` is a local path or a URI such as
    ``s3://bucket/prefix``."""

    root: str

    def _path(self, grid_name: str, layer: str) -> tuple[fs.FileSystem, str]:
        filesystem, root = fs.FileSystem.from_uri(self.root) if "://" in self.root else (fs.LocalFileSystem(), self.root)
        return filesystem, str(PurePosixPath(root, grid_name, f"{layer}.parquet"))

    def read(self, grid_name: str, layer: str) -> pa.Table:
        filesystem, path = self._path(grid_name, layer)
        if filesystem.get_file_info(path).type == fs.FileType.NotFound:
            return WEIGHTS_SCHEMA.empty_table()
        return pq.read_table(path, filesystem=filesystem, schema=WEIGHTS_SCHEMA)

    def write(self, weights: pa.Table) -> None:
        weights = weights.select(WEIGHTS_SCHEMA.names).cast(WEIGHTS_SCHEMA)
        pairs = weights.select([GRID_NAME, LAYER]).group_by([GRID_NAME, LAYER]).aggregate([]).to_pylist()
        for pair in pairs:
            mask = pc.and_(pc.equal(weights[GRID_NAME], pair[GRID_NAME]), pc.equal(weights[LAYER], pair[LAYER]))
            filesystem, path = self._path(pair[GRID_NAME], pair[LAYER])
            filesystem.create_dir(str(PurePosixPath(path).parent), recursive=True)
            if not isinstance(filesystem, fs.LocalFileSystem):
                # An object store put is atomic
                pq.write_table(weights.filter(mask), path, filesystem=filesystem)
                continue
            # Renamed into place, so a reader never sees a half-written file
            tmp = f"{path}.{uuid.uuid4().hex}.tmp"
            pq.write_table(weights.filter(mask), tmp, filesystem=filesystem)
            filesystem.move(tmp, path)


@dataclass(frozen=True)
class GridWeights:
    """Zone-by-pixel weights, as returned by ``build_weights_matrix``.

    ``rows``/``cols`` give each matrix column's pixel in the full grid; ``location_keys`` (and ``layers``, when the
    weights have them) each matrix row's zone.
    """

    matrix: sparse.spmatrix
    rows: np.ndarray
    cols: np.ndarray
    location_keys: np.ndarray
    layers: Optional[np.ndarray] = None


def _zone_weights_matrix(
    zones: np.ndarray,
    pixel_codes: np.ndarray,
    n_pixels: int,
    weights: np.ndarray,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """Sparse zone-by-pixel weights matrix, zones sorted."""
    # Factorize (hash-based) rather than sorting the label column, then sort
    # only the unique labels and remap -- sorting millions of location strings
    # dominates otherwise.
    codes, unique_locations = pd.factorize(zones)
    label_order = np.argsort(unique_locations)
    rank = np.empty_like(label_order)
    rank[label_order] = np.arange(label_order.size)
    codes = rank[codes]
    unique_locations = unique_locations[label_order]

    # Accumulate in float64; the weights and values are float32 and a zone can
    # cover thousands of pixels.
    matrix = sparse.csr_matrix(
        (np.asarray(weights, dtype="float64"), (codes, pixel_codes)),
        shape=(unique_locations.size, n_pixels),
    )
    total_weight = matrix @ np.ones(n_pixels)
    if not (total_weight > 0).all():
        empty = unique_locations[total_weight <= 0]
        raise ValueError(
            f"Total coverage weight is 0 for {empty.size} location(s), "
            f"e.g. {empty[:5].tolist()}."
        )
    return matrix, unique_locations


# Joins a zone's layer and key (the ASCII unit separator: below every printable character, so zones sort by layer,
# then key; pandas drops NUL)
_ZONE_SEP = "\x1f"


def build_weights_matrix(weights_df: pd.DataFrame) -> GridWeights:
    """Sparse zone-by-pixel weights over the weights' unique pixels.

    ``weights_df`` has ``location_key``, ``row``, ``col`` and ``weight`` columns, and optionally ``layer``; zones
    are sorted (by layer, then key). Pixels shared by several zones are read once, which matters for nested basins.
    """
    rows = weights_df["row"].to_numpy("int64")
    cols = weights_df["col"].to_numpy("int64")
    width = int(cols.max()) + 1
    pixels, pixel_codes = np.unique(rows * width + cols, return_inverse=True)
    keys = weights_df[LOCATION_KEY].astype(str)
    with_layers = LAYER in weights_df
    zones = (weights_df[LAYER].astype(str) + _ZONE_SEP + keys) if with_layers else keys
    matrix, unique_zones = _zone_weights_matrix(
        zones.to_numpy(dtype=object), pixel_codes, pixels.size, weights_df["weight"].to_numpy(),
    )
    layers = None
    if with_layers:
        layers, unique_zones = (np.array(part, dtype=object) for part in zip(*(z.split(_ZONE_SEP, 1) for z in unique_zones)))
    return GridWeights(matrix, pixels // width, pixels % width, np.asarray(unique_zones, dtype=object), layers)


def weighted_average_from_matrix(
    matrix: sparse.csr_matrix,
    values: np.ndarray,
    min_coverage: float = 1.0,
) -> np.ndarray:
    """Coverage-weighted mean per zone, ignoring NaN pixels.

    Parameters
    ----------
    matrix : sparse.csr_matrix
        Zone-by-pixel weights, e.g. from :func:`build_weights_matrix`.
    values : np.ndarray
        Pixel values in matrix column order, ``(n_pixels,)`` or
        ``(n_times, n_pixels)``.
    min_coverage : float
        Minimum fraction of a zone's weight that must be on non-NaN pixels;
        below it the zone's value is NaN. The mean is taken over the non-NaN
        pixels. The default 1.0 makes any NaN pixel give NaN.

    Returns
    -------
    np.ndarray
        Means shaped ``(n_zones,)`` or ``(n_times, n_zones)``, matching
        ``values``.
    """
    single_step = np.ndim(values) == 1
    sums, missing_weight = weighted_sums_from_matrix(matrix, values)
    total_weight = matrix @ np.ones(matrix.shape[1])
    means = weighted_means_from_sums(
        sums, missing_weight, total_weight, min_coverage
    )
    return means[0] if single_step else means


def weighted_sums_from_matrix(
    matrix: sparse.spmatrix,
    values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-zone weighted sums of non-NaN pixels, and the weight on NaN pixels.

    Sums from several pixel subsets (e.g. bands of a grid read one at a time)
    can be added before :func:`weighted_means_from_sums`.

    Parameters
    ----------
    matrix : sparse.spmatrix
        Zone-by-pixel weights for the pixels in ``values``.
    values : np.ndarray
        Pixel values in matrix column order, ``(n_pixels,)`` or
        ``(n_times, n_pixels)``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Weighted sums and NaN weight, each ``(n_zones, n_times)``.
    """
    values = np.asarray(values, dtype="float64")
    if values.ndim == 1:
        values = values[np.newaxis, :]
    missing = np.isnan(values)
    if missing.any():
        sums = matrix @ np.where(missing, 0.0, values).T
        # Exactly 0 with no NaN, so min_coverage=1.0 never rejects a full zone.
        missing_weight = matrix @ missing.T.astype("float64")
    else:
        sums = matrix @ values.T
        missing_weight = np.zeros_like(sums)
    return sums, missing_weight


def weighted_means_from_sums(
    sums: np.ndarray,
    missing_weight: np.ndarray,
    total_weight: np.ndarray,
    min_coverage: float = 1.0,
) -> np.ndarray:
    """Coverage-weighted means from :func:`weighted_sums_from_matrix` output.

    Parameters
    ----------
    sums, missing_weight : np.ndarray
        ``(n_zones, n_times)`` totals over all of each zone's pixels.
    total_weight : np.ndarray
        Each zone's total weight, ``(n_zones,)``.
    min_coverage : float
        See :func:`weighted_average_from_matrix`.

    Returns
    -------
    np.ndarray
        Means shaped ``(n_times, n_zones)``.
    """
    total_weight = np.asarray(total_weight, dtype="float64")[:, np.newaxis]
    valid_weight = total_weight - missing_weight
    with np.errstate(invalid="ignore", divide="ignore"):
        means = sums / valid_weight
    means[
        (missing_weight > (1.0 - min_coverage) * total_weight)
        | (valid_weight <= 0)
    ] = np.nan
    return means.T
