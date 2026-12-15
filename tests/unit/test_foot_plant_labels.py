import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.foot_plant_labels import build_report, evaluate_detectors, load_labels

REPO_ROOT = Path(__file__).resolve().parents[2]


def label(**overrides):
    return {
        "clip_id": "clip-1",
        "swing_id": "swing-1",
        "annotator_id": "reader-a",
        "status": "observed",
        "frame": 0,
        "fps": 60,
        **overrides,
    }


def write_jsonl(path, *records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "scripts.foot_plant_labels", *map(str, args)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_combines_files_and_lists_review_reasons(tmp_path):
    first = write_jsonl(
        tmp_path / "first.jsonl",
        label(),
        label(swing_id="swing-2", status="unclear", frame=None),
        label(swing_id="swing-3", status="absent", frame=None),
    )
    second = write_jsonl(
        tmp_path / "second.jsonl",
        label(annotator_id="reader-b", frame=3, fps=60.0),
        label(swing_id="swing-3", annotator_id="reader-b"),
        label(clip_id="clip-2", fps=30),
    )

    result = run_cli(second, first)

    assert result.returncode == 0
    assert result.stderr == ""
    report = json.loads(result.stdout)
    assert [(item["clip_id"], item["swing_id"], item["reason"]) for item in report["review"]] == [
        ("clip-1", "swing-1", "disagreement"),
        ("clip-1", "swing-2", "insufficient_annotators"),
        ("clip-1", "swing-3", "disagreement"),
        ("clip-2", "swing-1", "insufficient_annotators"),
    ]
    assert report["review"][0]["labels"] == [
        {"annotator_id": "reader-a", "status": "observed", "frame": 0},
        {"annotator_id": "reader-b", "status": "observed", "frame": 3},
    ]
    assert report["observed_pairs"] == [
        {
            "clip_id": "clip-1",
            "swing_id": "swing-1",
            "fps": 60,
            "annotator_ids": ["reader-a", "reader-b"],
            "absolute_frame_difference": 3,
            "absolute_ms_difference": 50.0,
        }
    ]


def test_all_observed_pairs_include_exact_matches(tmp_path):
    path = write_jsonl(
        tmp_path / "three-readers.jsonl",
        label(annotator_id="reader-c", frame=3, fps=59.94),
        label(frame=7, fps=59.94),
        label(annotator_id="reader-b", frame=7, fps=59.94),
    )
    report = build_report(load_labels([path]))
    pairs = report["observed_pairs"]
    assert [pair["annotator_ids"] for pair in pairs] == [
        ["reader-a", "reader-b"],
        ["reader-a", "reader-c"],
        ["reader-b", "reader-c"],
    ]
    assert [pair["absolute_frame_difference"] for pair in pairs] == [0, 4, 4]
    assert [pair["absolute_ms_difference"] for pair in pairs] == pytest.approx(
        [0, 4000 / 59.94, 4000 / 59.94]
    )


def test_unknown_fps_keeps_frame_differences_and_null_milliseconds(tmp_path):
    path = write_jsonl(
        tmp_path / "unknown-fps.jsonl",
        label(fps=None),
        label(annotator_id="reader-b", frame=3, fps=None),
        label(annotator_id="reader-c", fps=None),
    )

    result = run_cli(path)
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert report["review"][0]["reason"] == "disagreement"
    assert report["review"][0]["fps"] is None
    pairs = report["observed_pairs"]
    assert [pair["absolute_frame_difference"] for pair in pairs] == [3, 0, 3]
    assert all(pair["fps"] is None and pair["absolute_ms_difference"] is None for pair in pairs)


@pytest.mark.parametrize("status", ["observed", "unclear", "absent"])
def test_identical_readings_do_not_require_review(tmp_path, status):
    frame = 0 if status == "observed" else None
    path = write_jsonl(
        tmp_path / "agreement.jsonl",
        label(status=status, frame=frame),
        label(annotator_id="reader-b", status=status, frame=frame),
    )
    report = build_report(load_labels([path]))
    assert report["review"] == []
    assert len(report["observed_pairs"]) == (1 if status == "observed" else 0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"clip_id": 1}, "clip_id"),
        ({"swing_id": ""}, "swing_id"),
        ({"annotator_id": "   "}, "annotator_id"),
        ({"status": "unknown"}, "status"),
        ({"status": ["observed"]}, "status"),
        ({"frame": True}, "zero-based integer"),
        ({"frame": -1}, "zero-based integer"),
        ({"frame": 0.0}, "zero-based integer"),
        ({"frame": None}, "zero-based integer"),
        ({"status": "unclear", "frame": 0}, "frame must be null"),
        ({"status": "absent", "frame": 0}, "frame must be null"),
        ({"fps": True}, "positive finite"),
        ({"fps": "60"}, "positive finite"),
        ({"fps": 0}, "positive finite"),
        ({"fps": -60}, "positive finite"),
        ({"fps": float("inf")}, "Infinity"),
        ({"fps": float("nan")}, "NaN"),
    ],
)
def test_rejects_invalid_field_values(tmp_path, overrides, message):
    path = write_jsonl(tmp_path / "invalid.jsonl", label(**overrides))
    with pytest.raises(ValueError, match=message) as error:
        load_labels([path])
    assert str(error.value).startswith(f"{path}:1: ")


@pytest.mark.parametrize("field", ["clip_id", "swing_id", "annotator_id", "status", "frame", "fps"])
def test_requires_each_field_even_with_null_frame(tmp_path, field):
    record = label(status="absent", frame=None)
    del record[field]
    path = write_jsonl(tmp_path / "missing.jsonl", record)
    with pytest.raises(ValueError, match=field):
        load_labels([path])


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"{} broken", "Extra data"),
        (b"null", "expected a JSON object"),
        (b"", "Expecting value"),
        (b"\xff", "utf-8"),
        (json.dumps(label()).replace('"fps": 60', '"fps": 1e309').encode(), "positive finite"),
    ],
)
def test_invalid_jsonl_reports_line_number(tmp_path, content, message):
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(json.dumps(label()).encode("utf-8") + b"\n" + content + b"\n")
    with pytest.raises(ValueError, match=message) as error:
        load_labels([path])
    assert str(error.value).startswith(f"{path}:2: ")


@pytest.mark.parametrize(
    ("second_label", "message"),
    [
        (label(frame=4), "duplicate annotator_id"),
        (label(annotator_id="reader-b", fps=59.94), "fps mismatch"),
        (label(annotator_id="reader-b", fps=None), "fps mismatch"),
    ],
)
def test_cli_rejects_conflicts_across_files(tmp_path, second_label, message):
    first = write_jsonl(tmp_path / "first.jsonl", label())
    second = write_jsonl(tmp_path / "second.jsonl", second_label)

    result = run_cli(first, second)

    assert result.returncode == 2
    assert result.stdout == ""
    assert f"{second}:1: {message}" in result.stderr


def detection(swing_id, frame, clip_id="clip-1"):
    return {"clip_id": clip_id, "swing_id": swing_id, "frame": frame}


def test_cli_evaluates_both_detectors_on_only_adjudicated_swings(tmp_path):
    adjudicated = write_jsonl(
        tmp_path / "adjudicated.jsonl",
        label(annotator_id="reviewer", frame=2, fps=None),
        label(swing_id="swing-2", annotator_id="reviewer", frame=10, fps=None),
        label(clip_id="clip-2", annotator_id="reviewer", frame=0),
        label(swing_id="swing-3", annotator_id="reviewer", status="unclear", frame=None, fps=None),
        label(swing_id="swing-4", annotator_id="reviewer", status="absent", frame=None, fps=None),
    )
    baseline = write_jsonl(
        tmp_path / "baseline.jsonl",
        detection("swing-4", None),
        detection("swing-3", 0),
        detection("swing-1", 0),
        detection("swing-2", 14),
        detection("swing-1", None, "clip-2"),
        detection("unadjudicated", 3),
    )
    revised = write_jsonl(
        tmp_path / "revised.jsonl",
        detection("swing-1", 2),
        detection("swing-2", 9),
        detection("swing-1", 0, "clip-2"),
        detection("swing-3", None),
        detection("swing-4", 0),
    )

    result = run_cli("--evaluate", adjudicated, baseline, revised)

    assert result.returncode == 0
    assert result.stderr == ""
    report = json.loads(result.stdout)
    before, after = report["baseline"], report["revised"]
    assert before["counts_by_status"] == {
        "observed": {"labels": 3, "returned": 2},
        "unclear": {"labels": 1, "returned": 1},
        "absent": {"labels": 1, "returned": 0},
    }
    assert after["counts_by_status"] == {
        "observed": {"labels": 3, "returned": 3},
        "unclear": {"labels": 1, "returned": 0},
        "absent": {"labels": 1, "returned": 1},
    }
    assert before["observed_detection_rate"] == pytest.approx(2 / 3)
    assert after["observed_detection_rate"] == 1
    assert before["mean_signed_frame_error"] == 1
    assert before["mean_absolute_frame_error"] == 3
    assert after["mean_signed_frame_error"] == pytest.approx(-1 / 3)
    assert after["mean_absolute_frame_error"] == pytest.approx(1 / 3)
    assert before["ignored_unadjudicated_results"] == 1
    assert after["ignored_unadjudicated_results"] == 0
    assert [
        (row["signed_frame_error"], row["absolute_frame_error"]) for row in before["results"]
    ] == [(-2, 2), (4, 4), (None, None), (None, None), (None, None)]
    assert after["results"][-1] == {
        "clip_id": "clip-2",
        "swing_id": "swing-1",
        "label_status": "observed",
        "label_frame": 0,
        "detected_frame": 0,
        "signed_frame_error": 0,
        "absolute_frame_error": 0,
    }


@pytest.mark.parametrize(
    ("status", "label_frame", "detected_frame", "rate"),
    [("observed", 0, None, 0), ("unclear", None, 0, None), ("absent", None, None, None)],
)
def test_evaluation_handles_empty_metric_denominators(
    tmp_path, status, label_frame, detected_frame, rate
):
    adjudicated = write_jsonl(
        tmp_path / "adjudicated.jsonl", label(status=status, frame=label_frame, fps=None)
    )
    results = write_jsonl(tmp_path / "detector.jsonl", detection("swing-1", detected_frame))
    report = evaluate_detectors(adjudicated, results, results)["baseline"]

    assert report["observed_detection_rate"] == rate
    assert report["mean_signed_frame_error"] is None
    assert report["mean_absolute_frame_error"] is None


def test_no_adjudicated_labels_yields_no_evaluated_results(tmp_path):
    adjudicated = write_jsonl(tmp_path / "adjudicated.jsonl")
    results = write_jsonl(tmp_path / "detector.jsonl", detection("swing-1", 0))
    report = evaluate_detectors(adjudicated, results, results)["baseline"]

    assert report["results"] == []
    assert report["ignored_unadjudicated_results"] == 1
    assert report["observed_detection_rate"] is None


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([], "missing detector result"),
        ([detection("swing-1", False)], "frame must be a zero-based integer or null"),
        ([detection("swing-1", -1)], "frame must be a zero-based integer or null"),
        ([detection("swing-1", 0.0)], "frame must be a zero-based integer or null"),
        ([detection("", 0)], "swing_id must be a non-blank string"),
        ([{"clip_id": "clip-1", "swing_id": "swing-1"}], "frame is required"),
        ([detection("swing-1", None), detection("swing-1", 0)], "duplicate detector result"),
    ],
)
def test_evaluation_rejects_invalid_detector_results(tmp_path, records, message):
    adjudicated = write_jsonl(tmp_path / "adjudicated.jsonl", label())
    baseline = write_jsonl(tmp_path / "baseline.jsonl", detection("swing-1", 0))
    revised = write_jsonl(tmp_path / "revised.jsonl", *records)
    with pytest.raises(ValueError, match=message) as error:
        evaluate_detectors(adjudicated, baseline, revised)
    assert str(error.value).startswith(f"{revised}:")


def test_evaluation_rejects_multiple_labels_for_one_swing(tmp_path):
    adjudicated = write_jsonl(
        tmp_path / "adjudicated.jsonl", label(), label(annotator_id="reader-b")
    )
    results = write_jsonl(tmp_path / "detector.jsonl", detection("swing-1", 0))

    result = run_cli("--evaluate", adjudicated, results, results)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "expected one adjudicated label for swing" in result.stderr
