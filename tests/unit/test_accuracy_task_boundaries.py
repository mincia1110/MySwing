"""Optional evidence must respect cancellation and the shared report transaction."""

import json
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from celery.exceptions import SoftTimeLimitExceeded

from app.core.config import settings
from app.pipeline.accuracy.learned import TemporalPhaseModel
from app.services.accuracy_analysis import run_accuracy_analysis
from app.tasks.pipeline import analyze_swing_task


def pre():
    return {
        "video_width": 100, "video_height": 100, "frame_count": 3,
        "source_frame_indices": [0, 1, 2], "original_frame_count": 3,
    }


def single_window():
    return {
        "isolation_applied": False, "candidate_count": 1,
        "multiple_swing_detected": False, "selected_impact_frame": 1,
        "candidates": [{"start_frame": 0, "end_frame": 2, "peak_frame": 1}],
    }


@pytest.mark.parametrize("stage", ["independent", "model_load", "model_predict"])
def test_shadow_does_not_swallow_worker_soft_timeout(stage):
    timeout = SoftTimeLimitExceeded("cancel this task")
    model = SimpleNamespace(metadata={"provenance": {"feature_source": "predicted_pose"}})
    with ExitStack() as stack:
        if stage == "independent":
            stack.enter_context(patch(
                "app.pipeline.accuracy.analyze_sequence", side_effect=timeout
            ))
        elif stage == "model_load":
            stack.enter_context(patch.object(TemporalPhaseModel, "load", side_effect=timeout))
        else:
            model.predict_pose_sequence = lambda *args, **kwargs: (_ for _ in ()).throw(timeout)
            stack.enter_context(patch.object(TemporalPhaseModel, "load", return_value=model))
        with pytest.raises(SoftTimeLimitExceeded):
            run_accuracy_analysis(
                {"raw_pose_sequence": []}, {}, pre(),
                temporal_model_path="model.npz", single_swing_confirmed=True,
            )


@pytest.mark.parametrize("stage", ["independent", "model_load"])
def test_timeout_in_real_shadow_path_reaches_task_failed_status_before_save(stage, monkeypatch):
    monkeypatch.setattr(settings, "accuracy_engine_mode", "shadow")
    monkeypatch.setattr(settings, "accuracy_temporal_model_path", "model.npz")
    with ExitStack() as stack:
        update = stack.enter_context(patch("app.tasks.pipeline._update_analysis_status"))
        stack.enter_context(patch("app.tasks.pipeline._get_analysis_data", return_value={
            "video_file_key": "test.mp4", "user_profile": {"batting_direction": "right"},
        }))
        for name, value in (
            ("_run_preprocessing", pre()),
            ("_run_pose_estimation", {"raw_pose_sequence": []}),
            ("_run_wrist_bat_estimation", {}),
            ("_run_pose_constrained_bat_tracking", {}),
            ("_run_swing_classification", {"swing_window": single_window()}),
        ):
            stack.enter_context(patch(f"app.tasks.pipeline.{name}", return_value=value))
        evaluate = stack.enter_context(patch("app.tasks.pipeline._run_biomechanics_analysis"))
        save = stack.enter_context(patch("app.tasks.pipeline._save_analysis_result"))
        if stage == "independent":
            stack.enter_context(patch(
                "app.pipeline.accuracy.analyze_sequence", side_effect=SoftTimeLimitExceeded()
            ))
        else:
            stack.enter_context(patch.object(
                TemporalPhaseModel, "load", side_effect=SoftTimeLimitExceeded()
            ))
        outcome = analyze_swing_task.apply(args=["timeout-regression"]).get()
    assert outcome["status"] == "failed"
    assert "timed out" in outcome["error_message"].lower()
    assert any(call.args[1] == "failed" for call in update.call_args_list)
    evaluate.assert_not_called()
    save.assert_not_called()


def test_nonfinite_optional_prediction_cannot_poison_report_json(tmp_path, monkeypatch):
    path = tmp_path / "private-model.npz"
    path.write_bytes(b"test model loader is patched")
    model = SimpleNamespace(
        metadata={"provenance": {"feature_source": "predicted_pose"}},
        predict_pose_sequence=lambda *args, **kwargs: {
            "events": {}, "model_metadata": {"nested": [float("nan")]},
        },
    )
    monkeypatch.setattr(TemporalPhaseModel, "load", lambda *args, **kwargs: model)
    outcome = run_accuracy_analysis(
        {"raw_pose_sequence": []}, {}, pre(),
        temporal_model_path=str(path), single_swing_confirmed=True,
    )
    assert outcome["status"] == "completed"
    assert outcome["learned_phase_analysis"]["status"] == "unavailable"
    serialized = json.dumps(
        {"legacy_phases": [1, 2], "accuracy_analysis": outcome}, allow_nan=False
    )
    assert "private-model" not in serialized
    assert "model_metadata" not in serialized


def test_nonfinite_independent_output_fails_only_the_optional_result(monkeypatch):
    monkeypatch.setattr("app.pipeline.accuracy.analyze_sequence", lambda *args, **kwargs: {
        "events": {}, "diagnostics": {}, "curves": {"speed": [float("inf")]},
    })
    result = run_accuracy_analysis({"raw_pose_sequence": []}, {}, pre())
    assert result["status"] == "unavailable"
    assert result["reason_code"] == "invalid_analysis_output"
    json.dumps(result, allow_nan=False)


def test_missing_model_path_is_replaced_by_a_public_error_code():
    result = run_accuracy_analysis(
        {"raw_pose_sequence": []}, {}, pre(), single_swing_confirmed=True,
        temporal_model_path="/private/training/users/alice/model.npz",
    )
    assert result["status"] == "completed"
    assert result["learned_phase_analysis"]["reason_code"] == "temporal_model_unavailable"
    serialized = json.dumps(result)
    assert "/private/" not in serialized
    assert "alice" not in serialized
    assert "No such file" not in serialized
