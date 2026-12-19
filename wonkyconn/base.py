from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from numpy import typing as npt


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


@dataclass
class ConnectivityMatrix:
    """
    Represents a connectivity matrix.

    Attributes:
        paths (list[Path]): The paths to the ".tsv" files containing the connectivity matrix.
        metadata (list[dict[str, Any]]): Additional metadata associated with the connectivity matrix.
    """

    paths: list[Path]
    metadata: list[dict[str, Any]]
    has_header: bool = False

    def load(self) -> npt.NDArray[np.float64]:
        """
        Load the connectivity matrix from the file.

        Returns:
            ndarray: The loaded connectivity matrix as a NumPy array.
        """
        skiprows = 1 if self.has_header else 0
        # If multiple runs/task/sessions/directions are available,
        # average the connectivity matrices for each subject
        matrices = [np.loadtxt(path, delimiter="\t", skiprows=skiprows) for path in self.paths]

        if len(matrices) == 1:
            return matrices[0]

        return np.tanh(np.nanmean(np.arctanh(matrices), axis=0))

    def mean_metadata(self, key: str) -> float:
        """Mean of a numeric metadata value over all runs; NaN if no run has it."""
        values = [m[key] for m in self.metadata if key in m]
        return float(np.nanmean(values)) if values else float("nan")

    def mean_proportion(
        self,
        keys: list[str],
        predicate: Callable[[str], bool] | None = None,
    ) -> float:
        """Mean proportion of volumes affected, averaged over runs.

        For each run, the proportion is the metadata value divided by
        ``NumberOfVolumes``.

        Args:
            keys (list[str]): Metadata keys in decreasing priority. Values can be numeric or
                a sequence of strings.
            predicate (Callable[[str], bool] | None): Optional filter applied when the
                metadata value is a sequence of strings.

        Returns:
            float: The mean proportion over runs; NaN if no run has any of the keys.
        """
        proportions: list[float] = []
        for metadata in self.metadata:
            value = _get_value(metadata, keys)
            if value is None:
                continue
            count = metadata["NumberOfVolumes"]
            if isinstance(value, float):
                proportions.append(value / count)
            elif isinstance(value, Sequence):
                k = len(value) if predicate is None else sum(1 for v in value if predicate(v))
                proportions.append(k / count)
            else:
                raise ValueError(f"Unexpected value for `{keys}`: {value}")
        return float(np.mean(proportions)) if proportions else float("nan")

    @cached_property
    def region_count(self) -> int:
        """
        Get the number of regions in the connectivity matrix.

        Returns:
            int: The number of regions.
        """
        return self.load().shape[0]
