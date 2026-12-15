from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any
from .logger import logger

import numpy as np
from numpy import typing as npt
from dataclasses import dataclass, field

@dataclass
class ConnectivityMatrix:
    """
    Represents a connectivity matrix.

    Attributes:
        path (Path): The path to the ".tsv" file containing the connectivity matrix.
        metadata (dict[str, Any]): Additional metadata associated with the connectivity matrix.
    """

    path: Path
    metadata: dict[str, Any]
    has_header: bool = False
    extra_paths: list[Path] = field(default_factory=list)  # other runs/tasks/sessions/dirs of the same subject

    def load(self) -> npt.NDArray[np.float64]:
        """
        Load the connectivity matrix from the file.

        Returns:
            ndarray: The loaded connectivity matrix as a NumPy array.
        """
        skiprows = 1 if self.has_header else 0
        # If multiple runs/task/sessions/directions are available, 
        # average the connectivity matrices for each subject
        mats = [
            np.loadtxt(p, delimiter="\t", skiprows=skiprows)
            for p in [self.path, *self.extra_paths]
        ]
        if len(mats) == 1:
            return mats[0]
        
        return np.nanmean(mats, axis=0)

    @cached_property
    def region_count(self) -> int:
        """
        Get the number of regions in the connectivity matrix.

        Returns:
            int: The number of regions.
        """
        return self.load().shape[0]
