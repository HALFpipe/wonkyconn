import numpy as np

from wonkyconn.base import ConnectivityMatrix


def test_load_averages_extra_paths(tmp_path):
    # Create random connectome
    rng = np.random.default_rng(1)
    mats = [rng.uniform(-1, 1, (4, 4)) for _ in range(3)]
    paths = []
    for i, mat in enumerate(mats, start=1):
        # Uses HALFpipe format for naming
        path = tmp_path / f"sub-01_run-{i}_feature-feat_atlas-at_desc-correlation_matrix.tsv"
        np.savetxt(path, mat, delimiter="\t")
        paths.append(path)

    cm = ConnectivityMatrix(paths, metadata={}, has_header=False)

    loaded = cm.load()
    assert loaded.shape == (4, 4)
    np.testing.assert_allclose(loaded, np.tanh(np.nanmean(np.arctanh(mats), axis=0)))
