"""Regression checks for reproducing the ESM-C experiment from shared inputs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from e2b.dataset import DEFAULT_MODEL
from scripts.compare_esmc_specialist import prepare_control_cache


def test_control_cache_builds_from_shared_features_and_resumes(tmp_path):
    source = tmp_path / "embeddings"
    source.mkdir()
    features = np.arange(6 * 1280, dtype=np.float32).reshape(6, 1280).astype(np.float16)
    stem = f"train.{DEFAULT_MODEL}.L33"
    np.save(source / (stem + ".f16.npy"), features)
    (source / (stem + ".index.json")).write_text(json.dumps({"offsets": [0, 3, 6]}))
    train = SimpleNamespace(raw_rows=np.array([4, 1]))
    val = SimpleNamespace(raw_rows=np.array([3]))
    destination = tmp_path / "candidates"

    prepare_control_cache(train, val, destination, source)
    np.testing.assert_array_equal(np.load(destination / "index.npy"), [1, 3, 4])
    np.testing.assert_array_equal(np.load(destination / "rows.f16.npy"), features[[1, 3, 4]])
    # Once prepared, the compact cache can be shared without the full source array.
    assert prepare_control_cache(train, val, destination, tmp_path / "absent") == destination


def test_control_cache_rejects_different_residue_indices(tmp_path):
    np.save(tmp_path / "index.npy", [0, 2])
    np.save(tmp_path / "rows.f16.npy", np.ones((2, 1280), dtype=np.float16))
    with pytest.raises(ValueError, match="different inputs"):
        prepare_control_cache(
            SimpleNamespace(raw_rows=np.array([0])), SimpleNamespace(raw_rows=np.array([1])), tmp_path)
