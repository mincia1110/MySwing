"""External model metadata must not poison the report JSON transaction."""

import json

import numpy as np
import pytest

from app.pipeline.accuracy.learned import (
    JOINT_FEATURE_COUNT,
    JOINT_NAMES,
    FeatureConfig,
    TemporalPhaseModel,
    TrainingConfig,
)


@pytest.fixture
def model_file(tmp_path):
    config = FeatureConfig()
    dimension = len(config.context_offsets) * (len(JOINT_NAMES) * JOINT_FEATURE_COUNT + 1)
    model = TemporalPhaseModel(
        mean=np.zeros(dimension), scale=np.ones(dimension),
        weights=np.zeros((dimension, 3)), bias=np.zeros(3),
        feature_config=config, training_config=TrainingConfig(),
        metadata={"provenance": {"feature_source": "predicted_pose"}},
    )
    path = tmp_path / "model.npz"
    model.save(path)
    return path


def rewrite_metadata(path, change, *, overflow=False):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    payload = json.loads(str(arrays["metadata_json"].item()))
    payload = change(payload)
    encoded = json.dumps(payload)
    if overflow:
        encoded = encoded.replace('"OVERFLOW"', '1e999')
    arrays["metadata_json"] = np.array(encoded)
    np.savez_compressed(path, **arrays)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_load_rejects_nested_nonfinite_metadata_with_unchanged_parameter_checksum(model_file, bad):
    def change(payload):
        payload["metadata"]["provenance"]["nested"] = [{"value": bad}]
        return payload
    rewrite_metadata(model_file, change)
    with pytest.raises(ValueError, match="finite"):
        TemporalPhaseModel.load(model_file)


def test_load_rejects_finite_json_syntax_that_overflows_float(model_file):
    def change(payload):
        payload["metadata"]["provenance"]["value"] = "OVERFLOW"
        return payload
    rewrite_metadata(model_file, change, overflow=True)
    with pytest.raises(ValueError, match="finite"):
        TemporalPhaseModel.load(model_file)


@pytest.mark.parametrize("name", ["metadata", "feature_config", "training_config"])
def test_load_rejects_non_object_metadata_sections(model_file, name):
    rewrite_metadata(model_file, lambda payload: {**payload, name: []})
    with pytest.raises(ValueError, match="must be an object"):
        TemporalPhaseModel.load(model_file)


def test_load_rejects_non_object_envelope(model_file):
    rewrite_metadata(model_file, lambda _: [])
    with pytest.raises(ValueError, match="envelope must be an object"):
        TemporalPhaseModel.load(model_file)


def test_load_rejects_non_object_provenance(model_file):
    def change(payload):
        payload["metadata"]["provenance"] = ["not", "an", "object"]
        return payload
    rewrite_metadata(model_file, change)
    with pytest.raises(ValueError, match="provenance must be an object"):
        TemporalPhaseModel.load(model_file)


def test_load_keeps_valid_finite_research_metadata(model_file):
    def change(payload):
        payload["metadata"]["provenance"]["extra"] = {"value": [1.25, None, True]}
        return payload
    rewrite_metadata(model_file, change)
    restored = TemporalPhaseModel.load(model_file)
    assert restored.metadata["provenance"]["extra"]["value"] == [1.25, None, True]
