# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Computes the station term z, the column of the features for a station.

z is how much more a station shakes than its surroundings: the instrumental
intensity it records minus the intensity expected from the stations within
RADIUS_KM of it, which are compared after their attenuation is adjusted to
the distance of the station. Each record is weighted by how clearly its
neighbors felt the quake, the residuals are clipped, and their weighted mean
is shrunk toward 0 by SHRINK, so that a station with few records has a term
near 0.

The term of a training row is cross-fitted. The training quakes are split into
FOLDS folds with a fixed seed, and the row of a quake in fold f reads the term
computed without the quakes of fold f, so that no record contributes to the
term its own row reads. A quake outside the training quakes, such as one for
early stopping or a test, belongs to no fold and reads the term computed from
all of them.
"""

import dataclasses
import pathlib
from typing import Self

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy import spatial

from training import dataset
from training import features

FOLDS = 5
FOLD_SEED = 42
COLUMN = features.FEATURE_NAMES.index("log_arv")
FEATURE_NAMES = tuple(
    "station_term" if column == COLUMN else name
    for column, name in enumerate(features.FEATURE_NAMES)
)
# The feature_version of the models trained on FEATURE_NAMES, as
# docs/model-format.md defines it.
FEATURE_VERSION = 2

# The radius in kilometers of the stations compared with a station.
RADIUS_KM = 35.0
# The standard deviation in kilometers of the Gaussian weight of a neighbor.
KERNEL_KM = 16.0
# The largest correction of an attenuation difference between a neighbor and
# the station.
DISTANCE_CLIP = 0.7
# The largest residual of a record.
RESIDUAL_CLIP = 1.2
# The weight added to the denominator, which shrinks the term toward 0.
SHRINK = 6.0
# The intensity given to an unfelt record.
UNFELT_INTENSITY = 0.20

_EARTH_RADIUS_KM = 6371


@dataclasses.dataclass(frozen=True)
class Terms:
    """The terms of every station in the dataset, 0 for one without records.

    Attributes:
        values: The term of each station, one row per fold and a last row
            for all of the quakes. The row of fold f leaves out the quakes of
            fold f.
        weight: The weight behind the last row of values.
        fold: The fold of each quake, or FOLDS for a quake that the terms
            were computed without.
    """

    values: npt.NDArray[np.float64]
    weight: npt.NDArray[np.float64]
    fold: npt.NDArray[np.int64]

    def of(
        self, quakes: npt.NDArray[np.int32], stations: npt.NDArray[np.int32]
    ) -> npt.NDArray[np.float64]:
        """Returns the term of each pair of a quake and a station."""
        return self.values[self.fold[quakes], stations]

    def replace_column(
        self,
        values: npt.NDArray[np.float32],
        quakes: npt.NDArray[np.int32],
        stations: npt.NDArray[np.int32],
    ) -> None:
        """Writes the term of each pair into column COLUMN of the features.

        Args:
            values: The features of the pairs, one row per pair, changed in
                place.
            quakes: The quake of each pair.
            stations: The station of each pair.
        """
        values[:, COLUMN] = np.float32(self.of(quakes, stations))

    def save(self, path: pathlib.Path) -> None:
        """Writes the arrays to an .npz file."""
        np.savez(
            path,
            **{
                field.name: getattr(self, field.name)
                for field in dataclasses.fields(self)
            },
        )

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Reads the arrays written by save."""
        names = [field.name for field in dataclasses.fields(cls)]
        with np.load(path, allow_pickle=False) as arrays:
            return cls(**{name: arrays[name] for name in names})


def fit(data: dataset.Dataset, rows: npt.NDArray[np.intp]) -> Terms:
    """Computes the station terms from the records of the training quakes.

    Args:
        data: The dataset.
        rows: The rows to compute the terms from, in the order of the
            quakes. The caller leaves out the quakes that must not shape the
            terms, such as those for early stopping.

    Returns:
        The terms, cross-fitted over the quakes of rows. Only the rows of
        weight 1 that are unfelt or have an instrumental intensity are used,
        and a quake without any of them belongs to no fold.

    Raises:
        ValueError: The rows are not in the order of the quakes.
    """
    use = rows[
        (data.weight[rows] == 1)
        & ((~data.felt[rows]) | np.isfinite(data.observed[rows]))
    ]
    quakes, stations = data.row_quake[use], data.row_station[use]
    if np.any(quakes[1:] < quakes[:-1]):
        raise ValueError("the rows are not in the order of the quakes")
    station_xyz = _to_xyz(data.station_latitude, data.station_longitude)
    quake_xyz = _to_xyz(data.quake_latitude, data.quake_longitude)
    kernel = _neighbor_kernel(station_xyz)
    attenuation = _attenuation(
        station_xyz[stations], quake_xyz[quakes], data.quake_depth[quakes]
    )
    observed = np.nan_to_num(
        data.observed[use].astype(float), nan=UNFELT_INTENSITY
    )
    groups, first = np.unique(quakes, return_index=True)
    fold = np.full(len(data.quake_id), FOLDS, int)
    fold[groups] = (
        np.random.default_rng(FOLD_SEED).permutation(len(groups)) % FOLDS
    )
    numerators, weights = np.zeros((2, FOLDS, len(station_xyz)))
    # Whether each station has a record of the quake, its intensity, and its
    # attenuation.
    station_records = np.zeros((len(station_xyz), 3))
    for start, stop in zip(first, np.r_[first[1:], len(quakes)]):
        quake_stations = stations[start:stop]
        quake_fold = fold[quakes[start]]
        station_records[quake_stations, 0] = 1.0
        station_records[quake_stations, 1] = observed[start:stop]
        station_records[quake_stations, 2] = attenuation[start:stop]
        neighbor_weight, neighbor_mean, neighbor_attenuation = (
            kernel @ station_records
        )[quake_stations].T
        station_records[quake_stations] = 0.0
        neighbor_mean = neighbor_mean / np.maximum(neighbor_weight, 1e-6)
        neighbor_attenuation = neighbor_attenuation / np.maximum(
            neighbor_weight, 1e-6
        )
        expected = neighbor_mean + np.clip(
            neighbor_attenuation - attenuation[start:stop],
            -DISTANCE_CLIP,
            DISTANCE_CLIP,
        )
        # The weight depends only on the neighbors, not on the station's own
        # shaking.
        record_weight = np.minimum(neighbor_weight / 3, 1.0) * np.clip(
            (neighbor_mean - 0.35) / 0.9, 0, 1
        )
        numerators[quake_fold, quake_stations] += record_weight * np.clip(
            observed[start:stop] - expected, -RESIDUAL_CLIP, RESIDUAL_CLIP
        )
        weights[quake_fold, quake_stations] += record_weight

    total, total_weight = numerators.sum(axis=0), weights.sum(axis=0)
    full = total / (total_weight + SHRINK)
    values = np.vstack(
        [(total - numerators) / (total_weight - weights + SHRINK), full]
    )
    return Terms(values=values, weight=total_weight, fold=fold)


def write_table(
    path: pathlib.Path, data: dataset.Dataset, terms: Terms
) -> None:
    """Writes the table of station terms to distribute as CSV.

    Args:
        path: The file to write.
        data: The dataset that the terms were computed from.
        terms: The station terms. The table holds the term from all of the
            quakes for each station with a weight above 0, unrounded.

    Raises:
        OSError: The file cannot be written.
    """
    full = terms.values[FOLDS]
    lines = ["number,station_term"]
    lines += [
        f"{data.station_number[station]},{float(full[station])!r}"
        for station in np.flatnonzero(terms.weight > 0)
    ]
    path.write_text(
        "".join(f"{line}\n" for line in lines), encoding="ascii", newline=""
    )


def _to_xyz(
    latitude: npt.NDArray[np.floating], longitude: npt.NDArray[np.floating]
) -> npt.NDArray[np.floating]:
    """Returns the points on a spherical Earth, in kilometers."""
    lat, lon = np.radians(latitude), np.radians(longitude)
    return _EARTH_RADIUS_KM * np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


def _neighbor_kernel(
    station_xyz: npt.NDArray[np.floating],
) -> sparse.csr_matrix:
    """Returns the Gaussian weight of each neighbor of each station."""
    tree = spatial.cKDTree(station_xyz)
    kernel = tree.sparse_distance_matrix(
        tree, RADIUS_KM, output_type="coo_matrix"
    ).tocsr()
    kernel.data[:] = np.exp(-0.5 * (kernel.data / KERNEL_KM) ** 2)
    kernel.setdiag(0)
    kernel.eliminate_zeros()
    return kernel


def _attenuation(
    station_xyz: npt.NDArray[np.floating],
    quake_xyz: npt.NDArray[np.floating],
    depth: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Returns the fall in intensity over the distance from the hypocenter."""
    distance: npt.NDArray[np.floating] = np.sqrt(
        np.sum((station_xyz - quake_xyz) ** 2, axis=1) + depth**2
    )
    return 2.0 * np.log10(distance + 10.0) + 0.003 * distance
