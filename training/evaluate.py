# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
"""Measures predicted intensities against the observed ones.

Every measure uses the displayed intensity, which is the regression value
plus an offset, passed through the hurdle: a station whose felt probability,
with its logit raised in step with the offset, reaches the threshold shows
at least the felt floor, and any other at most the unfelt ceiling. Counts of
rows are not weighted; counts of predictions and the contingency table are
weighted, so that sampled unfelt rows stand for the rows they replace. A
measure without any row to measure is None.

The hurdle values are chosen from the predictions of the years before the
test: the threshold by sweep_thresholds and choose_threshold, and the logit
per intensity by logit_slopes and choose_logit_slope.
"""

from collections.abc import Sequence
import dataclasses
import math

import numpy as np
import numpy.typing as npt

CLASS_EDGES = (0.5, 1.5, 2.5, 3.5, 4.5, 5.0, 5.5, 6.0, 6.5)
CALIBRATION_BINS = 10
# The felt probabilities swept for the threshold.
THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
# The epicentral distances in kilometers between the bins over which the
# frequency bias of a threshold should stay near 1.
DISTANCE_EDGES = (50.0, 100.0, 200.0, 300.0)
# How far below the largest ETS a threshold may fall to be chosen.
ETS_TOLERANCE = 0.005
# The felt probabilities between the bins whose logit slopes are measured.
SLOPE_EDGES = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
# The step in intensity over which a logit slope is measured, from 0.5.
SLOPE_STEP = 0.1
# The depths in kilometers and the magnitudes between the bins of breakdown.
DEPTH_EDGES = (60.0, 150.0, 300.0)
MAGNITUDE_EDGES = (5.0, 6.0, 7.0)

_FELT = 0.5
_WEAK = 2.5
_STRONG4 = 3.5
_STRONG5 = 4.5

type Measures = dict[str, float | None]


@dataclasses.dataclass(frozen=True)
class HurdleValues:
    """The values that turn a probability and a regression into a display.

    Attributes:
        felt_probability: The probability from which a station is shown as
            felt.
        felt_floor: The lowest intensity shown at a felt station.
        unfelt_ceiling: The highest intensity shown at any other station.
        logit_per_intensity: How much the logit of the felt probability
            rises for each unit of offset.
    """

    felt_probability: float = 0.35
    felt_floor: float = 0.5
    unfelt_ceiling: float = 0.49
    logit_per_intensity: float = 1.5


PREVIOUS = HurdleValues()


@dataclasses.dataclass(frozen=True)
class CalibrationBin:
    """The rows whose felt probability falls in [low, high).

    The last bin also holds a probability of exactly 1.

    Attributes:
        low: The lowest probability in the bin.
        high: The probability above the bin.
        weight: The total weight of the rows.
        probability: The weighted mean probability, None without rows.
        felt: The weighted share of felt rows, None without rows.
    """

    low: float
    high: float
    weight: float
    probability: float | None
    felt: float | None


@dataclasses.dataclass(frozen=True)
class ThresholdScore:
    """How well one threshold of the felt probability tells felt rows.

    Attributes:
        threshold: The felt probability from which a row is predicted felt.
        ets: The ETS of the weighted table of felt against predicted rows.
        frequency_bias: The weight of the predicted rows over that of the
            felt rows.
        frequency_bias_by_distance: The frequency bias in each bin of
            DISTANCE_EDGES, None in a bin without felt rows.
    """

    threshold: float
    ets: float
    frequency_bias: float
    frequency_bias_by_distance: tuple[float | None, ...]


@dataclasses.dataclass(frozen=True)
class SlopeBin:
    """The rows whose felt probability falls in [low, high).

    Attributes:
        low: The lowest probability in the bin.
        high: The probability above the bin.
        weight: The total weight of the rows.
        felt: The weighted share of rows observed at 0.5 or more, None
            without rows.
        above: The weighted share of rows observed at 0.5 + SLOPE_STEP or
            more, None without rows.
        slope: How much the logit of the share falls over SLOPE_STEP, per
            unit of intensity; None unless both shares are between 0 and 1.
    """

    low: float
    high: float
    weight: float
    felt: float | None
    above: float | None
    slope: float | None


def display(
    probability: npt.NDArray[np.float64],
    regression: npt.NDArray[np.float64],
    values: HurdleValues,
    *,
    offset: float = 0.0,
) -> npt.NDArray[np.float64]:
    """Returns the displayed intensity of each row.

    Args:
        probability: The felt probability of each row.
        regression: The regression value of each row.
        values: The hurdle values.
        offset: The intensity added to every regression value; the logit of
            the felt probability rises by values.logit_per_intensity times
            it.
    """
    if offset == 0.0:
        # Comparing the probability itself keeps a zero offset exact, free of
        # any rounding of the logit.
        felt = probability >= values.felt_probability
    else:
        raised = _logit(probability) + values.logit_per_intensity * offset
        felt = raised >= _logit(np.asarray(values.felt_probability))
    value = regression + offset
    shown: npt.NDArray[np.float64] = np.where(
        felt,
        np.maximum(value, values.felt_floor),
        np.minimum(value, values.unfelt_ceiling),
    )
    return shown


def summarize(
    row_quake: npt.NDArray[np.int32],
    felt: npt.NDArray[np.bool_],
    observed: npt.NDArray[np.float32],
    weight: npt.NDArray[np.float32],
    probability: npt.NDArray[np.float64],
    regression: npt.NDArray[np.float64],
    values: HurdleValues = PREVIOUS,
    *,
    offset: float = 0.0,
) -> Measures:
    """Measures the displayed intensity of some rows.

    Args:
        row_quake: The quake of each row.
        felt: Whether each station recorded the quake.
        observed: The instrumental intensity of each row, NaN when it is not
            known.
        weight: The weight of each row.
        probability: The felt probability of each row.
        regression: The regression value of each row.
        values: The hurdle values.
        offset: The intensity added to every regression value, as display
            takes it.

    Returns:
        The measures by name. The errors are displayed minus observed, over
        the felt rows with an instrumental intensity: all of them (felt_*),
        those observed below 2.5 (weak_*), 3.5 or more (strong4_*), and 4.5
        or more (strong5_*). A class is over or under when the JMA class of
        the displayed intensity is above or below the observed one, and
        strong5_capture is the share displayed at 4.5 or more. predicted5 is
        the weight of the rows displayed at 4.5 or more and predicted5_wrong
        the part of it that was unfelt or observed below 4.5;
        predicted4_observed2 is the weight of the rows displayed at 3.5 or
        more that were unfelt or observed below 2.5. ets, pod, and far come
        from the weighted table of felt rows against rows displayed at 0.5
        or more, and calibration_total is the weighted sum of the
        probabilities over the weighted number of felt rows.
    """
    shown = display(probability, regression, values, offset=offset)
    known = felt & ~np.isnan(observed)
    error = shown - observed
    weights = weight.astype(np.float64)
    weak = known & (observed < _WEAK)
    strong4 = known & (observed >= _STRONG4)
    strong5 = known & (observed >= _STRONG5)
    predicted5 = shown >= _STRONG5
    predicted_felt = shown >= _FELT
    measures: Measures = {
        "quakes": len(np.unique(row_quake)),
        "felt_rows": int(known.sum()),
        "felt_bias": _mean(error[known]),
        "felt_rmse": _rmse(error[known]),
        "weak_rows": int(weak.sum()),
        "weak_bias": _mean(error[weak]),
        "weak_over_class": _share(
            _classes(shown[weak]) > _classes(observed[weak])
        ),
        "strong4_rows": int(strong4.sum()),
        "strong4_bias": _mean(error[strong4]),
        "strong4_rmse": _rmse(error[strong4]),
        "strong4_under_class": _share(
            _classes(shown[strong4]) < _classes(observed[strong4])
        ),
        "strong5_rows": int(strong5.sum()),
        "strong5_bias": _mean(error[strong5]),
        "strong5_capture": _share(shown[strong5] >= _STRONG5),
        "predicted5": float(weights[predicted5].sum()),
        "predicted5_wrong": float(
            weights[predicted5 & (~felt | (observed < _STRONG5))].sum()
        ),
        "predicted4_observed2": float(
            weights[(shown >= _STRONG4) & (~felt | (observed < _WEAK))].sum()
        ),
    }
    measures.update(_contingency(felt, predicted_felt, weights))
    measures["calibration_total"] = _ratio(
        float((weights * probability).sum()), float(weights[felt].sum())
    )
    return measures


def calibration(
    felt: npt.NDArray[np.bool_],
    weight: npt.NDArray[np.float32],
    probability: npt.NDArray[np.float64],
) -> list[CalibrationBin]:
    """Compares the felt probability with the share of felt rows.

    Args:
        felt: Whether each station recorded the quake.
        weight: The weight of each row.
        probability: The felt probability of each row.

    Returns:
        CALIBRATION_BINS bins of equal width from 0 to 1.
    """
    edges = np.arange(1, CALIBRATION_BINS) / CALIBRATION_BINS
    index = np.digitize(probability, edges)
    weights = weight.astype(np.float64)
    totals = np.bincount(index, weights, CALIBRATION_BINS)
    probabilities = np.bincount(index, weights * probability, CALIBRATION_BINS)
    felts = np.bincount(index, weights * felt, CALIBRATION_BINS)
    return [
        CalibrationBin(
            low=at / CALIBRATION_BINS,
            high=(at + 1) / CALIBRATION_BINS,
            weight=float(totals[at]),
            probability=_ratio(float(probabilities[at]), float(totals[at])),
            felt=_ratio(float(felts[at]), float(totals[at])),
        )
        for at in range(CALIBRATION_BINS)
    ]


def max_per_quake(
    candidate_quake: npt.NDArray[np.int32],
    candidate_display: npt.NDArray[np.float64],
    observed_quake: npt.NDArray[np.int32],
    observed: npt.NDArray[np.float32],
) -> Measures:
    """Measures the largest displayed intensity of each quake.

    The largest prediction has to come from every candidate station, not
    only from the rows kept by sampling, and weights cannot restore a
    maximum, so the candidates are passed apart from the observations.

    Args:
        candidate_quake: The quake of each candidate station.
        candidate_display: The displayed intensity of each candidate.
        observed_quake: The quake of each observation.
        observed: The instrumental intensity of each observation; NaN is
            left out.

    Returns:
        max_quakes, the quakes with both a candidate and an observation, and
        over them the bias and RMSE of the largest displayed minus the
        largest observed intensity (max_bias, max_rmse) and the share whose
        largest displayed intensity is a class under (max_under_class).
    """
    known = ~np.isnan(observed)
    count = 1 + max(
        int(candidate_quake.max(initial=-1)),
        int(observed_quake.max(initial=-1)),
    )
    predicted = np.full(count, -np.inf)
    np.maximum.at(predicted, candidate_quake, candidate_display)
    actual = np.full(count, -np.inf)
    np.maximum.at(actual, observed_quake[known], observed[known])
    both = np.isfinite(predicted) & np.isfinite(actual)
    error = predicted[both] - actual[both]
    return {
        "max_quakes": int(both.sum()),
        "max_bias": _mean(error),
        "max_rmse": _rmse(error),
        "max_under_class": _share(
            _classes(predicted[both]) < _classes(actual[both])
        ),
    }


def bootstrap_rmse_difference(
    row_quake: npt.NDArray[np.int32],
    error_a: npt.NDArray[np.float64],
    error_b: npt.NDArray[np.float64],
    *,
    samples: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Compares the RMSE of two predictions of the same rows.

    The quakes are resampled with replacement, keeping all rows of a quake
    together, since the errors of one quake are not independent.

    Args:
        row_quake: The quake of each row.
        error_a: The error of the first prediction in each row.
        error_b: The error of the second prediction in each row.
        samples: The number of resamples.
        seed: The seed of the resampling.

    Returns:
        A tuple (difference, low, high) of RMSE(a) - RMSE(b) over all rows
        and its 2.5th and 97.5th percentiles over the resamples.

    Raises:
        ValueError: The arrays have different lengths or no rows.
    """
    lengths = {len(row_quake), len(error_a), len(error_b)}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("the arrays must have the same length above 0")
    _, inverse = np.unique(row_quake, return_inverse=True)
    rows = np.bincount(inverse).astype(np.float64)
    squares_a = np.bincount(inverse, error_a**2)
    squares_b = np.bincount(inverse, error_b**2)
    draws = np.random.default_rng(seed).integers(
        0, len(rows), size=(samples, len(rows))
    )
    drawn = rows[draws].sum(axis=1)
    resampled_a = np.sqrt(squares_a[draws].sum(axis=1) / drawn)
    resampled_b = np.sqrt(squares_b[draws].sum(axis=1) / drawn)
    low, high = np.percentile(resampled_a - resampled_b, [2.5, 97.5])
    rmse_a = math.sqrt(squares_a.sum() / rows.sum())
    rmse_b = math.sqrt(squares_b.sum() / rows.sum())
    return rmse_a - rmse_b, float(low), float(high)


def sweep_thresholds(
    felt: npt.NDArray[np.bool_],
    weight: npt.NDArray[np.float32],
    probability: npt.NDArray[np.float64],
    epi: npt.NDArray[np.float64],
    thresholds: Sequence[float] = THRESHOLDS,
) -> list[ThresholdScore]:
    """Scores each threshold of the felt probability.

    Args:
        felt: Whether each station recorded the quake.
        weight: The weight of each row.
        probability: The felt probability of each row.
        epi: The epicentral distance of each row in kilometers.
        thresholds: The thresholds to score.

    Returns:
        The score of each threshold, in the order given.

    Raises:
        ValueError: A distance is NaN, no row is felt, or a threshold leaves
            the ETS undefined.
    """
    if np.isnan(epi).any():
        raise ValueError("an epicentral distance is NaN")
    weights = weight.astype(np.float64)
    felt_weight = float(weights[felt].sum())
    if felt_weight == 0:
        raise ValueError("there are no felt rows to score thresholds on")
    distance = np.digitize(epi, DISTANCE_EDGES)
    bins = len(DISTANCE_EDGES) + 1
    felt_by_distance = np.bincount(distance, weights * felt, bins)
    scores = []
    for threshold in thresholds:
        predicted = probability >= threshold
        ets = _contingency(felt, predicted, weights)["ets"]
        if ets is None:
            raise ValueError(f"the threshold {threshold} has no ETS")
        predicted_by_distance = np.bincount(distance, weights * predicted, bins)
        scores.append(
            ThresholdScore(
                threshold=threshold,
                ets=ets,
                frequency_bias=float(weights[predicted].sum()) / felt_weight,
                frequency_bias_by_distance=tuple(
                    _ratio(float(predicted_weight), float(felt_weight_of_bin))
                    for predicted_weight, felt_weight_of_bin in zip(
                        predicted_by_distance, felt_by_distance
                    )
                ),
            )
        )
    return scores


def choose_threshold(
    scores: Sequence[ThresholdScore], tolerance: float = ETS_TOLERANCE
) -> float:
    """Chooses the threshold whose frequency bias depends least on distance.

    Among the thresholds whose ETS is within tolerance of the largest, the
    one whose largest |frequency bias - 1| over the distance bins is the
    smallest is chosen; of equal ones, that of the larger ETS.

    Args:
        scores: The scores from sweep_thresholds.
        tolerance: How far below the largest ETS a threshold may fall.

    Returns:
        The chosen threshold.

    Raises:
        ValueError: There are no scores.
    """
    if not scores:
        raise ValueError("there are no thresholds to choose from")
    best = max(score.ets for score in scores)
    near = [score for score in scores if score.ets >= best - tolerance]
    chosen = min(near, key=lambda score: (_imbalance(score), -score.ets))
    return chosen.threshold


def logit_slopes(
    felt: npt.NDArray[np.bool_],
    observed: npt.NDArray[np.float32],
    weight: npt.NDArray[np.float32],
    probability: npt.NDArray[np.float64],
) -> list[SlopeBin]:
    """Measures how the logit of the felt share falls with the intensity.

    A felt row without an instrumental intensity is left out, and an unfelt
    row counts as observed below 0.5.

    Args:
        felt: Whether each station recorded the quake.
        observed: The instrumental intensity of each row, NaN when it is not
            known.
        weight: The weight of each row.
        probability: The felt probability of each row.

    Returns:
        One bin between each two neighbors of SLOPE_EDGES.
    """
    kept = ~felt | ~np.isnan(observed)
    weights = np.where(kept, weight.astype(np.float64), 0.0)
    reached = felt & (observed >= _FELT)
    above = felt & (observed >= _FELT + SLOPE_STEP)
    bins = len(SLOPE_EDGES) - 1
    index = np.digitize(probability, SLOPE_EDGES) - 1
    inside = (index >= 0) & (index < bins)
    totals = np.bincount(index[inside], weights[inside], bins)
    reached_totals = np.bincount(
        index[inside], (weights * reached)[inside], bins
    )
    above_totals = np.bincount(index[inside], (weights * above)[inside], bins)
    slope_bins = []
    for at in range(bins):
        felt_share = _ratio(float(reached_totals[at]), float(totals[at]))
        above_share = _ratio(float(above_totals[at]), float(totals[at]))
        slope_bins.append(
            SlopeBin(
                low=SLOPE_EDGES[at],
                high=SLOPE_EDGES[at + 1],
                weight=float(totals[at]),
                felt=felt_share,
                above=above_share,
                slope=_slope(felt_share, above_share),
            )
        )
    return slope_bins


def choose_logit_slope(bins: Sequence[SlopeBin]) -> float:
    """Returns the smallest logit slope, rounded to one decimal.

    Args:
        bins: The bins from logit_slopes.

    Raises:
        ValueError: No bin has a slope.
    """
    slopes = [
        slope_bin.slope for slope_bin in bins if slope_bin.slope is not None
    ]
    if not slopes:
        raise ValueError("no probability bin has a logit slope")
    return round(min(slopes), 1)


def breakdown(
    felt: npt.NDArray[np.bool_],
    observed: npt.NDArray[np.float32],
    shown: npt.NDArray[np.float64],
    key: npt.NDArray[np.float64],
    edges: Sequence[float],
) -> list[dict[str, float | int | None]]:
    """Measures the felt rows with an instrumental intensity by a key.

    Args:
        felt: Whether each station recorded the quake.
        observed: The instrumental intensity of each row, NaN when it is not
            known.
        shown: The displayed intensity of each row.
        key: The value of each row that places it in a bin.
        edges: The values between the bins, in increasing order.

    Returns:
        For each bin from below the first edge to the last edge and above,
        its bounds (low, high, None where open; a bin holds its low bound
        but not its high one), the felt rows with an instrumental intensity
        (rows), and the bias and the RMSE of their displayed minus observed
        intensity.

    Raises:
        ValueError: A key is NaN.
    """
    if np.isnan(key).any():
        raise ValueError("a key of breakdown is NaN")
    known = felt & ~np.isnan(observed)
    index = np.digitize(key, edges)
    error = shown - observed
    bounds = [None, *edges, None]
    parts: list[dict[str, float | int | None]] = []
    for at in range(len(edges) + 1):
        chosen = known & (index == at)
        parts.append(
            {
                "low": bounds[at],
                "high": bounds[at + 1],
                "rows": int(chosen.sum()),
                "bias": _mean(error[chosen]),
                "rmse": _rmse(error[chosen]),
            }
        )
    return parts


def _classes(values: npt.NDArray[np.floating]) -> npt.NDArray[np.intp]:
    """Returns the JMA class of each intensity, 0 below 0.5."""
    classes: npt.NDArray[np.intp] = np.digitize(values, CLASS_EDGES)
    return classes


def _contingency(
    felt: npt.NDArray[np.bool_],
    predicted: npt.NDArray[np.bool_],
    weights: npt.NDArray[np.float64],
) -> Measures:
    """Returns the ETS, POD, and FAR of a weighted 2 x 2 table."""
    hits = float(weights[felt & predicted].sum())
    false_alarms = float(weights[~felt & predicted].sum())
    misses = float(weights[felt & ~predicted].sum())
    total = float(weights.sum())
    chance = (hits + false_alarms) * (hits + misses) / total if total else 0.0
    return {
        "ets": _ratio(hits - chance, hits + false_alarms + misses - chance),
        "pod": _ratio(hits, hits + misses),
        "far": _ratio(false_alarms, hits + false_alarms),
    }


def _imbalance(score: ThresholdScore) -> float:
    """Returns the largest |frequency bias - 1| over the distance bins.

    A score without any bin of felt rows is infinitely imbalanced.
    """
    return max(
        (
            abs(bias - 1)
            for bias in score.frequency_bias_by_distance
            if bias is not None
        ),
        default=math.inf,
    )


def _slope(felt: float | None, above: float | None) -> float | None:
    """Returns how much the logit falls from felt to above per intensity.

    None unless both shares lie between 0 and 1, where the logit is finite.
    """
    if felt is None or above is None:
        return None
    if not 0 < felt < 1 or not 0 < above < 1:
        return None
    return (_scalar_logit(felt) - _scalar_logit(above)) / SLOPE_STEP


def _logit(probability: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Returns the logit of each probability, infinite at 0 and 1."""
    with np.errstate(divide="ignore"):
        logit: npt.NDArray[np.float64] = (
            np.log(probability) - np.log1p(-probability)
        )
    return logit


def _scalar_logit(probability: float) -> float:
    """Returns the logit of a probability between 0 and 1, as _logit."""
    return math.log(probability) - math.log1p(-probability)


def _mean(values: npt.NDArray[np.floating]) -> float | None:
    return None if values.size == 0 else float(np.mean(values))


def _rmse(values: npt.NDArray[np.floating]) -> float | None:
    return None if values.size == 0 else math.sqrt(float(np.mean(values**2)))


def _share(flags: npt.NDArray[np.bool_]) -> float | None:
    return None if flags.size == 0 else float(flags.mean())


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None
