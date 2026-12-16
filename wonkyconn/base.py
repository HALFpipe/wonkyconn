from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from numpy import typing as npt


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

    @cached_property
    def region_count(self) -> int:
        """
        Get the number of regions in the connectivity matrix.

        Returns:
            int: The number of regions.
        """
        return self.load().shape[0]
