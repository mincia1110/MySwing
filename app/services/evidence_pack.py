"""Allowlisted JSON context shared by initial coaching and regeneration."""

import math

from app.schemas.analysis import BiomechanicsResponse


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, str):
        return value[:500]
    if isinstance(value, (float, int)) and math.isfinite(value):
        return value
    return None


def _pick(data, *keys):
    return {k: data[k] for k in keys if data and k in data}


def build_evidence_pack(profile, video, phases, biomechanics, pose3d, keyframes):
    source = video.get("source_frame_indices")
    fps = video.get("original_fps") or video.get("fps")
    window = phases.get("swing_window") or {}
    count = video.get("frame_count") or (len(source) if source is not None else 0)
    low, high = 0, count - 1
    if window.get("isolation_applied"):
        low = max(low, window["start_frame"])
        high = min(high, window["end_frame"]) if count else window["end_frame"]

    def original(i):
        return int(source[i]) if source is not None else int(i)

    ranges = []
    for name, pair in (phases.get("phases") or {}).items():
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        a, b = max(low, pair[0]), min(high, pair[1]) if high >= 0 else pair[1]
        if b < a:
            continue
        start, end = original(a), original(b)
        duration = (phases.get("phase_durations_ms") or {}).get(name)
        if (duration is None or [a, b] != list(pair[:2])) and fps and fps > 0:
            duration = (end - start) * 1000 / fps
        ranges.append(dict(phase=name, start_frame=start, end_frame=end, duration_ms=duration))
    metrics = _pick(biomechanics, *BiomechanicsResponse.model_fields)
    metrics.pop("processing_time_seconds", None)
    unknown = metrics.pop("unmeasurable_metrics", []) or []
    return _finite(
        dict(
            profile=_pick(
                profile, "batting_direction", "height", "bat_length", "level", "camera_direction"
            ),
            video=dict(
                fps=fps,
                resolution=[
                    video.get("original_video_width") or video.get("video_width"),
                    video.get("original_video_height") or video.get("video_height"),
                ],
                quality_check=_pick(video.get("quality_result"), "warnings"),
            ),
            swing_window=dict(
                start_frame=original(low),
                end_frame=original(high),
                isolation_applied=bool(window.get("isolation_applied")),
            )
            if high >= low
            else None,
            phases=ranges,
            phase_source=phases.get("phase_source"),
            pose3d=_pick(pose3d, "status", "backend", "descriptors"),
            biomechanics=dict(
                reference="2D screen-plane estimates only, not ground-truth 3D physics",
                metrics=metrics,
            ),
            unmeasurable_metrics=[_pick(m, "metric_name", "reason") for m in unknown],
            keyframes=[
                _pick(item, "keyframe_id", "label", "frame_index", "timestamp_sec")
                for item in keyframes.get("items", [])
            ],
        )
    )
