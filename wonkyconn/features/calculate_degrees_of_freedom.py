"""Calculate degree of freedom"""

from functools import partial
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np

from ..base import ConnectivityMatrix


class DegreesOfFreedomLossResult(NamedTuple):
    confound_regression_percentage: float
    motion_scrubbing_percentage: float
    nonsteady_states_detector_percentage: float


def calculate_degrees_of_freedom_loss(
    connectivity_matrices: list[ConnectivityMatrix],
) -> DegreesOfFreedomLossResult:
    """Calculate the percent of degrees of freedom lost during denoising.

    Args:
        connectivity_matrices (list[ConnectivityMatrix]): Connectivity matrices to evaluate.

    Returns:
        DegreesOfFreedomLossResult: Percentages for confound regression, motion
            scrubbing, and non-steady-state volume removal.
    """
    calculate = partial(calculate_for_key, connectivity_matrices)
    return DegreesOfFreedomLossResult(
        confound_regression_percentage=calculate(
            keys=["ConfoundRegressors"],
            predicate=lambda confound_regressor: not confound_regressor.startswith("motion_outlier"),
        ),
        motion_scrubbing_percentage=calculate(
            keys=["NumberOfVolumesDiscardedByMotionScrubbing", "ConfoundRegressors"],
            predicate=lambda confound_regressor: confound_regressor.startswith("motion_outlier"),
        ),
        nonsteady_states_detector_percentage=calculate(
            keys=["NumberOfVolumesDiscardedByNonsteadyStatesDetector", "DummyScans"],
        ),
    )


def _get_value(metadata: dict[str, Any], keys: list[str]) -> float | Sequence[str] | None:
    for key in keys:
        if key not in metadata:
            continue
        value = metadata[key]
        if isinstance(value, (int, float)):
            return float(value)
        elif isinstance(value, Sequence):
            return tuple(value)
    return None


def calculate_for_key(
    connectivity_matrices: list[ConnectivityMatrix],
    keys: list[str],
    predicate: Callable[[str], bool] | None = None,
) -> float:
    """Get the mean percentage for a given metadata key.

    Args:
        connectivity_matrices (list[ConnectivityMatrix]): List of connectivity matrices.
        keys (list[str]): Metadata keys in decreasing priority. Values can be numeric or
            a sequence of strings.
        predicate (Callable[[str], bool] | None): Optional filter applied when the
            metadata value is a sequence of strings.

    Returns:
        float: The mean percentage.
    """
    percentages: list[float] = []
    for connectivity_matrix in connectivity_matrices:
        proportion = connectivity_matrix.mean_proportion(keys, predicate)
        if not np.isnan(proportion):
            percentages.append(proportion * 100)

    if not percentages:
        return np.nan

    return float(np.mean(percentages))
