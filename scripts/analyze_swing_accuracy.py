"""Run or replay one video through the experimental evidence engine and debugger.

The default offline path preserves every decoded frame. --analysis-fps is an
explicit cost/temporal-resolution tradeoff, and --verified-capture-fps must only
be used when actual capture cadence is independently known (not AVI metadata).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from app.services.accuracy_analysis import analyze_cached_clip
from scripts.cache_swing_evidence import (
    digest,
    extract_clip,
    extractor_fingerprint,
    write_json_atomic,
)
from scripts.penn_impact_baseline import decode_video
from scripts.render_swing_debug import render_debug


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Local result directory")
    parser.add_argument("--cache", type=Path, help="Replay an existing single-clip evidence JSON")
    parser.add_argument("--model", type=Path, help="Trained temporal NPZ; optional")
    parser.add_argument(
        "--single-swing-confirmed", action="store_true",
        help=(
            "Explicitly declare one complete swing after reviewing the clip; "
            "cannot override known multiple candidates"
        ),
    )
    parser.add_argument("--analysis-fps", type=float, default=None)
    parser.add_argument("--verified-capture-fps", type=float, default=None)
    parser.add_argument("--batting-direction", choices=["left", "right"])
    parser.add_argument("--labels", type=Path, help="Optional explicit event-reference JSONL")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    media_sha = digest(args.video)
    if args.cache:
        clip = json.loads(args.cache.read_text())
        if clip.get("media_sha256") != media_sha:
            raise ValueError("Cached evidence belongs to different video content")
        if args.analysis_fps is not None or args.verified_capture_fps is not None:
            raise ValueError("Timing options cannot override existing cached evidence")
        if args.batting_direction and args.batting_direction != (
            clip.get("batting_direction") or "right"
        ):
            raise ValueError(
                "Handedness changes require fresh video extraction; do not reuse this cache"
            )
    else:
        clip = extract_clip(
            args.video,
            args.video.stem,
            verified_capture_fps=args.verified_capture_fps,
            target_fps=args.analysis_fps,
            batting_direction=args.batting_direction,
        )
        clip["media_sha256"] = media_sha
        clip["extractor"] = extractor_fingerprint(
            target_fps=args.analysis_fps,
            batting_direction=args.batting_direction,
        )
    if args.batting_direction:
        clip["batting_direction"] = args.batting_direction
    model_path = str(args.model) if args.model else None
    clip["accuracy_analysis"] = analyze_cached_clip(
        clip, temporal_model_path=model_path,
        single_swing_confirmed=args.single_swing_confirmed,
    )
    if args.labels:
        clip["ground_truth_events"] = [
            row
            for line in args.labels.read_text().splitlines()
            if line.strip() and (row := json.loads(line))["clip_id"] == clip["clip_id"]
        ]
    frames, _ = decode_video(args.video)
    if len(frames) != clip["legacy_prediction"]["decoded_frames"]:
        raise ValueError("Cached decoded-frame count differs from current video")
    render_debug(clip, frames, args.output / "debug.html")
    # A stale source map or invalid overlay must not leave a completed JSON
    # artifact behind. Preserve any previous result until validation succeeds.
    result_path = args.output / "analysis.json"
    write_json_atomic(result_path, clip)
    result = clip["accuracy_analysis"]
    print(
        json.dumps(
            {
                "status": result["status"],
                "analysis": str(result_path),
                "debug": str(args.output / "debug.html"),
                "analysis_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
                "events": {
                    name: {"status": event["status"], "source_frame": event["source_frame"]}
                    for name, event in result.get("events", {}).items()
                },
            },
            indent=2,
        )
    )
    return int(
        result["status"] != "completed"
        or (
            bool(args.model)
            and result.get("learned_phase_analysis", {}).get("status") != "completed"
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
