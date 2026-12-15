"""Self-contained, source-aligned visual review of a swing analysis bundle.

Usage::

    python scripts/render_swing_debug.py --bundle cache.json --video swing.avi \
        --output /tmp/swing-review.html

The HTML embeds only the frames selected by ``timeline.source_frame_indices``.
Images are original decoded BGR frames, not normalized/cropped frames. Pose and
bat overlays are transformed back to source pixels using the supplied matrix.
The artifact contains video imagery and should remain local unless distribution
of that particular video is authorized. No network, CDN, or backend is needed.

``ground_truth_events`` optionally holds objects with ``name``, ``source_frame``
or ``source_frame_start``/``source_frame_end``, and a ``label_kind`` such as
``human_adjudicated`` or ``public_phase_proxy``. Unknown label provenance is
shown as unknown; a proxy label is never upgraded to physical-contact truth.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

# ruff: noqa: E501 -- the embedded offline HTML/JavaScript is kept in one file.

SKELETON = [
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("left_heel", "left_foot_index"),
    ("right_ankle", "right_heel"), ("right_heel", "right_foot_index"),
]


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json_safe(value: Any) -> Any:
    """Handle numeric arrays and represent unavailable values as JSON null."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _script_json(value: Any) -> str:
    # Escaping '<' prevents a JSON string from terminating its script element.
    return (json.dumps(_json_safe(value), ensure_ascii=False, allow_nan=False)
            .replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _payload(bundle: dict, source_frames: list[np.ndarray]) -> dict:
    import cv2

    timeline = bundle.get("timeline")
    if not isinstance(timeline, dict):
        raise ValueError("Debug rendering requires an explicit timeline")
    ids = timeline.get("source_frame_indices")
    if (not isinstance(ids, (list, tuple)) or not ids
            or any(type(i) is not int or i < 0 or i >= len(source_frames) for i in ids)
            or any(b <= a for a, b in zip(ids, ids[1:]))):
        raise ValueError("source_frame_indices must select unique increasing decoded source frames")
    matrix = np.asarray(timeline.get("analysis_to_source_matrix"), dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("analysis_to_source_matrix must be a finite 3x3 matrix")
    width = timeline.get("analysis_width", bundle.get("video_width"))
    height = timeline.get("analysis_height", bundle.get("video_height"))
    if not _number(width) or not _number(height) or min(width, height) <= 0:
        raise ValueError("Analysis dimensions are required for pixel-space overlays")
    pts = timeline.get("presentation_timestamps_seconds")
    if pts is not None and (len(pts) != len(ids) or any(not _number(t) for t in pts)):
        raise ValueError("Playback timestamps must match the source-frame mapping")

    def point(xy: Any, space: str = "normalized") -> list[float] | None:
        if not isinstance(xy, (list, tuple, np.ndarray)) or len(xy) < 2:
            return None
        if not all(_number(v) for v in xy[:2]):
            return None
        if space not in {"pixel", "normalized"}:
            raise ValueError(f"Unsupported overlay coordinate space: {space}")
        x, y = xy[:2]
        if space == "pixel":
            x, y = x / width, y / height
        p = matrix @ [x, y, 1.0]
        if abs(p[2]) < 1e-12 or not np.isfinite(p).all():
            return None
        return [float(p[0] / p[2]), float(p[1] / p[2])]

    frames = []
    for index, source_id in enumerate(ids):
        frame = source_frames[source_id]
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or frame.dtype != np.uint8):
            raise ValueError("Source frames must be decoded uint8 BGR images")
        sh, sw = frame.shape[:2]
        if sw != timeline.get("source_width", sw) or sh != timeline.get("source_height", sh):
            raise ValueError("Decoded source dimensions disagree with timeline")
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise ValueError(f"Could not encode source frame {source_id}")
        frames.append({
            "analysis_frame": index, "source_frame": source_id,
            "pts": pts[index] if pts is not None else None, "width": sw, "height": sh,
            "image": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"),
            "raw": [], "refined": [], "legacy": [], "bat": [],
        })

    def frame_at(index: Any) -> dict:
        if type(index) is not int or not 0 <= index < len(frames):
            raise ValueError(f"Overlay analysis frame {index!r} is outside the timeline")
        return frames[index]

    legacy_key = "legacy_pose_sequence" if "legacy_pose_sequence" in bundle else "pose_sequence"
    for key, output_key in (("raw_pose_sequence", "raw"), (legacy_key, "legacy")):
        for pose in bundle.get(key, []) or []:
            target = frame_at(pose.get("frame_index"))
            for kp in pose.get("keypoints", []):
                xy = point([kp.get("x"), kp.get("y")])
                if xy is not None:
                    target[output_key].append({
                        "name": kp.get("name", "unknown"), "xy": xy,
                        "confidence": kp.get("confidence"),
                        "interpolated": bool(kp.get("is_interpolated", False)),
                        "corrected": False, "ambiguous": False,
                    })

    accuracy = bundle.get("accuracy_analysis") or {}
    frame_map = accuracy.get("frame_map") or {}
    analysis_frames = frame_map.get("analysis_frames", [])
    mapped_sources = frame_map.get("source_frames", [])
    if mapped_sources and len(mapped_sources) != len(analysis_frames):
        raise ValueError("Engine frame map lengths disagree")
    for sample, analysis_id in enumerate(analysis_frames):
        target = frame_at(analysis_id)
        if mapped_sources and target["source_frame"] != mapped_sources[sample]:
            raise ValueError("Engine source frames disagree with timeline")

    engine_pose = accuracy.get("pose") or {}
    names = engine_pose.get("names", [])

    def cell(name: str, sample: int, joint: int, default: Any = False) -> Any:
        values = engine_pose.get(name, [])
        if sample < len(values) and joint < len(values[sample]):
            return values[sample][joint]
        return default

    for field, output_key in (("raw_xy", "raw"), ("refined_xy", "refined")):
        rows = engine_pose.get(field) or []
        if rows and len(rows) != len(analysis_frames):
            raise ValueError(f"Engine {field} length differs from its frame map")
        for sample, row in enumerate(rows):
            target = frame_at(analysis_frames[sample])
            # The supplied raw sequence is before the legacy tracker; retain it.
            if output_key == "raw" and target[output_key]:
                continue
            for j, name in enumerate(names):
                xy = point(row[j], engine_pose.get("coordinate_space", "pixel")) if j < len(row) else None
                if xy is not None:
                    target[output_key].append({
                        "name": name, "xy": xy, "confidence": cell("confidence", sample, j, None),
                        "interpolated": bool(cell("interpolated_mask", sample, j)
                                             or cell("input_interpolated_mask", sample, j)),
                        "corrected": bool(cell("identity_corrected_mask", sample, j)),
                        "ambiguous": bool(cell("identity_ambiguous_mask", sample, j)),
                        "usable": bool(cell("usable_mask", sample, j, True)),
                    })

    bat_result = bundle.get("bat_result") or {}
    trajectory = bat_result.get("bat_trajectory") or {}
    for detection in trajectory.get("detections", []) or []:
        if not detection.get("detected") and not detection.get("is_predicted"):
            continue
        target = frame_at(detection.get("frame_index"))
        space = detection.get("coordinate_space", "pixel")
        center_xy = detection.get("position")
        center = point(center_xy, space)
        head_xy = detection.get("bat_head_position")
        head = point(head_xy, space)
        line = None
        geometry = "center only; bat orientation or length unavailable"
        if center is not None and head is not None:
            line = [[2 * c - h for c, h in zip(center, head)], head]
            geometry = "line reconstructed from detection; endpoints are not new observations"
        elif center is not None and _number(detection.get("length_pixels")) and detection["length_pixels"] > 0:
            angle = detection.get("orientation_angle")
            # The legacy wrist-only estimator encodes unknown orientation as
            # zero, with no head point. Do not invent a horizontal bat for that
            # normalized prediction. A supplied head still resolves geometry.
            unknown_wrist_orientation = (
                space == "normalized" and detection.get("is_predicted")
                and _number(angle) and angle % 360 == 0
            )
            if unknown_wrist_orientation:
                geometry = "center only; headless normalized prediction has no confirmed orientation"
            elif _number(angle):
                x, y = center_xy[:2]
                length = detection["length_pixels"]
                if space == "normalized":
                    x, y = x * width, y * height
                    # WristBatEstimator's normalized length is a fraction of
                    # canvas height, despite the historical length_pixels name.
                    length *= height
                radius = length / 2
                dx, dy = radius * math.cos(math.radians(angle)), radius * math.sin(math.radians(angle))
                line = [point([x - dx, y - dy], "pixel"), point([x + dx, y + dy], "pixel")]
                geometry = "line reconstructed from detection; endpoints are not new observations"
        elif head is not None:
            geometry = "supplied head only; no line geometry"
        if center is not None or head is not None:
            target["bat"].append({
                "center": center, "head": head, "line": line,
                "predicted": bool(detection.get("is_predicted")),
                "confidence": detection.get("confidence"),
                "geometry": geometry,
            })

    engine_bat = accuracy.get("bat") or {}
    for field, predicted in (("head_xy", False), ("predicted_head_xy", True)):
        rows = engine_bat.get(field) or []
        if rows and len(rows) != len(analysis_frames):
            raise ValueError(f"Engine bat {field} length differs from its frame map")
        for sample, row in enumerate(rows):
            target = frame_at(analysis_frames[sample])
            # The complete detection carries more line geometry when available.
            if any(item["predicted"] == predicted for item in target["bat"]):
                continue
            head = point(row, engine_bat.get("coordinate_space", "pixel"))
            if head is not None:
                target["bat"].append({"center": None, "head": head, "line": None,
                                      "predicted": predicted, "confidence": None,
                                      "geometry": "engine endpoint only"})

    curves = []
    for name, series in (accuracy.get("curves") or {}).items():
        if not isinstance(series, dict):
            continue
        for field in ("values", "activity_score"):
            values = series.get(field)
            if values is None:
                continue
            if len(values) != len(analysis_frames):
                raise ValueError(f"Curve {name}.{field} differs from engine frame map")
            aligned = [None] * len(frames)
            for analysis_id, value in zip(analysis_frames, values):
                aligned[analysis_id] = value
            curves.append({"name": name, "field": field, "values": aligned,
                           "unit": series.get("unit", "unspecified") if field == "values" else "uncalibrated score"})

    events = dict(accuracy.get("events") or {})
    learned = accuracy.get("learned_phase_analysis") or {}
    learned_ids = learned.get("source_frame_indices", [])
    source_to_analysis = {source: index for index, source in enumerate(ids)}
    if any(type(source) is not int or source not in source_to_analysis for source in learned_ids):
        raise ValueError("Learned phase source frames disagree with timeline")
    for name, values in (learned.get("boundary_score_curves") or {}).items():
        if len(values) != len(learned_ids):
            raise ValueError("Learned boundary scores differ from their source-frame map")
        aligned = [None] * len(frames)
        for source, value in zip(learned_ids, values):
            aligned[source_to_analysis[source]] = value
        curves.append({"name": "learned/" + name, "field": "activity_score", "values": aligned,
                       "unit": "uncalibrated ordered sequence likelihood"})
    for name, event in (learned.get("events") or {}).items():
        events["learned/" + name] = {**event, "origin": "learned_coarse_phase_boundary"}

    legacy = bundle.get("legacy_phases") or {}
    legacy_ranges = legacy.get("phases", legacy) if isinstance(legacy, dict) else {}
    ranges = []
    for name, bounds in legacy_ranges.items():
        if isinstance(bounds, dict):
            bounds = [bounds.get("start_frame"), bounds.get("end_frame")]
        if (isinstance(bounds, (list, tuple)) and len(bounds) == 2
                and all(type(x) is int and 0 <= x < len(frames) for x in bounds)):
            ranges.append({"name": name, "start": ids[bounds[0]], "end": ids[bounds[1]]})
    joint_names = sorted({kp["name"] for f in frames for k in ("raw", "refined", "legacy") for kp in f[k]})
    return {
        "clip_id": str(bundle.get("clip_id", "Swing review")), "frames": frames,
        "timeline": timeline, "skeleton": SKELETON, "joint_names": joint_names,
        "engine_joint_names": names, "curves": curves, "legacy_ranges": ranges,
        "events": events, "candidates": accuracy.get("candidates", {}),
        "ground_truth_events": bundle.get("ground_truth_events", []),
        "diagnostics": {**(accuracy.get("diagnostics") or {}),
                        "analysis_scope": accuracy.get("analysis_scope"),
                        "engine_status": accuracy.get("status"),
                        "engine_reason": accuracy.get("reason"),
                        "learned_phase_status": learned.get("status"),
                        "learned_phase_reason": learned.get("reason")},
        "engine_version": accuracy.get("schema_version", "unavailable"),
        "has_refined": any(f["refined"] for f in frames),
        "source_verification": {
            "status": "unverified",
            "reason": (
                "Source identity unverified: no media_sha256 in the bundle."
                if "media_sha256" not in bundle else
                "Source identity unverified: decoded frames were supplied without source-file verification."
            ),
        },
    }


def _write_debug(payload: dict, output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    html = _HTML.replace("__SOURCE_VERIFICATION__", escape(payload["source_verification"]["reason"]))
    output.write_text(html.replace("__SWING_DATA__", _script_json(payload)), encoding="utf-8")


def render_debug(bundle: dict, source_frames: list[np.ndarray], output: Path) -> None:
    """Write an offline review from decoded frames, without claiming file verification.

    Frames alone cannot verify an encoded media hash. Use the CLI to verify the
    source file against the bundle's media_sha256 before decoding.
    """
    _write_debug(_payload(bundle, source_frames), output)


def _verify_source_media(bundle: dict, video: Path) -> dict:
    """Match encoded media bytes before OpenCV sees them; never trust a status field."""
    if "media_sha256" not in bundle:
        return {
            "status": "unverified",
            "reason": "Source identity unverified: no media_sha256 in the bundle.",
        }
    expected = bundle["media_sha256"]
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected)):
        raise ValueError("Bundle media_sha256 must be a 64-character SHA-256 hex digest")
    with video.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected.lower():
        raise ValueError("Source video media_sha256 does not match the analysis bundle")
    return {
        "status": "verified",
        "reason": "Source identity verified: media SHA-256 matches the bundle (checked before decoding).",
        "media_sha256": actual,
    }


_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>MySwing accuracy review</title>
<style>
:root{color-scheme:dark;--bg:#10161f;--panel:#192331;--line:#334254;--ink:#e9f0fa;--muted:#aabacf;--cyan:#55deef;--orange:#ffbc6b;--green:#9ce49e;--purple:#d7a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif}main{max-width:1700px;margin:auto;padding:24px}h1{font-size:24px;margin:0}h2{font-size:16px;margin:0 0 10px}h3{font-size:14px;margin:0 0 8px}.muted{color:var(--muted)}header{display:flex;gap:20px;align-items:baseline;justify-content:space-between}section,.pane{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px;margin-top:16px}.panes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.pane{min-width:0}.pane canvas{width:100%;height:auto;background:#06090d;border-radius:4px}button,select,input[type=number]{font:inherit;background:#26364a;color:var(--ink);border:1px solid #526581;border-radius:5px;padding:6px 10px}button{cursor:pointer}button:hover{background:#354b65}input[type=range]{width:100%;accent-color:var(--cyan)}.controls,.legend{display:flex;align-items:center;gap:15px;flex-wrap:wrap}.readout{font-size:18px;font-variant-numeric:tabular-nums;margin:10px 0}.legend{font-size:12px;color:var(--muted);margin-top:10px}.cyan{color:var(--cyan)}.orange{color:var(--orange)}.green{color:var(--green)}.purple{color:var(--purple)}.plots{display:grid;grid-template-columns:1fr 1fr;gap:12px}.plot canvas{display:block;width:100%;height:160px;cursor:crosshair}.plot small{display:block;color:var(--muted)}#phaseCanvas{width:100%;height:105px;display:block;cursor:crosshair}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:10px}.card{background:#101b28;border:1px solid var(--line);border-radius:7px;padding:12px}.card button{font-size:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:var(--muted);max-height:300px;overflow:auto;font-size:12px}summary{cursor:pointer;color:var(--muted)}.note{color:var(--orange);min-height:22px}.marker-list{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}label{cursor:pointer}table{border-collapse:collapse;width:100%;font-size:12px}td,th{padding:5px;text-align:left;border-bottom:1px solid var(--line)}.table-wrap{overflow:auto;max-height:260px}@media(max-width:900px){.panes{grid-template-columns:1fr}.plots{grid-template-columns:1fr}header{display:block}}
</style></head><body><main>
<header><div><h1>MySwing · accuracy review</h1><div id="clip" class="muted"></div></div><div class="muted">Local artifact · no network requests</div></header>
<div id="sourceVerification" class="note" role="status">__SOURCE_VERIFICATION__</div>
<section><div class="controls"><button id="previous" aria-label="Previous analyzed frame">←</button><button id="play">Play</button><button id="next" aria-label="Next analyzed frame">→</button><label>Source frame <input id="sourceInput" type="number" min="0" style="width:95px"></label><button id="go">Go to exact frame</button><label><input type="checkbox" id="poseToggle" checked> Pose</label><label><input type="checkbox" id="batToggle" checked> Bat</label><label><input type="checkbox" id="trailToggle"> Trails (last 20 samples)</label><label>Joint <select id="joint"></select></label></div>
<div id="readout" class="readout"></div><input id="scrubber" type="range" min="0" value="0" aria-label="Analyzed frame"><div id="timeNote" class="muted"></div><div id="notice" class="note" role="status"></div><small class="muted">Arrow keys: one analyzed sample · Shift + arrow: 10 · Home / End · Space: playback. Displayed source IDs remain exact when sampling is uneven.</small></section>
<div class="panes"><div class="pane"><h2>Original source</h2><canvas id="original"></canvas></div><div class="pane"><h2>Raw pose + bat evidence</h2><canvas id="raw"></canvas></div><div class="pane"><h2 id="refinedTitle">Refined pose + bat evidence</h2><canvas id="refined"></canvas></div></div>
<div class="legend"><span class="cyan">● observed pose / solid observed bat line</span><span class="orange">○ interpolated pose / dashed predicted bat</span><span class="purple">□ identity correction</span><span>× ambiguous or unusable identity</span><span class="green">reference annotation</span><span>Bat endpoints reconstructed from line geometry are not extra observations.</span></div>
<section><h2>Legacy phases, independent events, and reference annotations</h2><canvas id="phaseCanvas"></canvas><div id="referenceList" class="marker-list"></div><div id="referenceNote" class="muted"></div></section>
<div class="plots"><section class="plot"><h2>Event activity scores</h2><canvas id="scorePlot"></canvas><small id="scoreLegend"></small></section><section class="plot"><h2>Selected joint confidence</h2><canvas id="confidencePlot"></canvas><small>Detector confidence is not calibrated localization accuracy.</small></section><section class="plot"><h2>Joint velocity / apparent motion</h2><canvas id="velocityPlot"></canvas><small id="velocityLegend"></small></section><section class="plot"><h2>Joint acceleration / apparent motion</h2><canvas id="accelerationPlot"></canvas><small id="accelerationLegend"></small></section></div>
<section><h2>Independent event decisions</h2><div id="eventCards" class="cards"></div></section>
<section><h2>Candidate evidence and abstention diagnostics</h2><div id="candidateCards" class="cards"></div><details><summary>Full engine diagnostics</summary><pre id="diagnostics"></pre></details></section>
<section><h2>Selected-frame observations</h2><div class="table-wrap"><table><thead><tr><th>Joint</th><th>Raw source xy</th><th>Refined source xy</th><th>Confidence</th><th>Flags</th></tr></thead><tbody id="jointTable"></tbody></table></div><div id="batDetails" class="muted"></div></section>
</main><script type="application/json" id="swing-data">__SWING_DATA__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('swing-data').textContent), F=D.frames;
const el=id=>document.getElementById(id), finite=v=>typeof v==='number'&&Number.isFinite(v);
const colors=['#55deef','#ffbc6b','#d7a6ff','#9ce49e','#f397b7','#a9b9ef'];
let index=0, playing=false, timer=null, drawToken=0;
const sourceIds=F.map(f=>f.source_frame), first=sourceIds[0], last=sourceIds[sourceIds.length-1], span=Math.max(1,last-first);
const imageCache=new Map();
function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=String(text);if(cls)n.className=cls;return n;}
function message(text){el('notice').textContent=text;}
function nearest(source){let best=0;for(let i=1;i<F.length;i++)if(Math.abs(sourceIds[i]-source)<Math.abs(sourceIds[best]-source))best=i;return best;}
function seekSource(source,exact=false){if(!finite(source))return;const match=sourceIds.indexOf(source);if(exact&&match<0){message('Source frame '+source+' was not analyzed. Choose an exact analyzed frame.');return;}index=match>=0?match:nearest(source);message(match>=0?'':'Reference source '+source+'; showing nearest analyzed source '+sourceIds[index]+'.');render();}
function setIndex(value){index=Math.max(0,Math.min(F.length-1,Math.round(value)));message('');render();}
function xyText(p){return p?p.xy.map(x=>x.toFixed(1)).join(', '):'unavailable';}
function getPose(frame,key){return frame[key]||[];}
function refinedKey(){return D.has_refined?'refined':'legacy';}
function getImage(i){if(!imageCache.has(i)){imageCache.set(i,new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src=F[i].image;}));while(imageCache.size>6)imageCache.delete(imageCache.keys().next().value);}return imageCache.get(i);}
function drawPose(ctx,pose){const byName=new Map(pose.map(p=>[p.name,p]));ctx.lineWidth=2;for(const [a,b] of D.skeleton){const p=byName.get(a),q=byName.get(b);if(!p||!q)continue;ctx.strokeStyle='#55deef88';ctx.beginPath();ctx.moveTo(...p.xy);ctx.lineTo(...q.xy);ctx.stroke();}for(const p of pose){ctx.globalAlpha=finite(p.confidence)?Math.max(.25,p.confidence):.6;ctx.strokeStyle=p.interpolated?'#ffbc6b':p.corrected?'#d7a6ff':'#55deef';ctx.fillStyle=ctx.strokeStyle;ctx.lineWidth=2;const[x,y]=p.xy;if(p.ambiguous||p.usable===false){ctx.beginPath();ctx.moveTo(x-4,y-4);ctx.lineTo(x+4,y+4);ctx.moveTo(x-4,y+4);ctx.lineTo(x+4,y-4);ctx.stroke();}else if(p.corrected){ctx.strokeRect(x-4,y-4,8,8);}else{ctx.beginPath();ctx.arc(x,y,3.5,0,2*Math.PI);if(p.interpolated)ctx.stroke();else ctx.fill();}if(p.name===el('joint').value){ctx.globalAlpha=1;ctx.strokeStyle='#fff';ctx.beginPath();ctx.arc(x,y,7,0,2*Math.PI);ctx.stroke();}}ctx.globalAlpha=1;}
function drawBat(ctx,frame){for(const b of frame.bat){ctx.strokeStyle=b.predicted?'#ffbc6b':'#55deef';ctx.fillStyle=ctx.strokeStyle;ctx.lineWidth=3;ctx.setLineDash(b.predicted?[8,5]:[]);if(b.line&&b.line.every(Boolean)){ctx.beginPath();ctx.moveTo(...b.line[0]);ctx.lineTo(...b.line[1]);ctx.stroke();}const p=b.head||b.center;if(p){ctx.beginPath();ctx.arc(...p,5,0,2*Math.PI);b.predicted?ctx.stroke():ctx.fill();}ctx.setLineDash([]);}}
function drawTrails(ctx,key){const name=el('joint').value;ctx.lineWidth=2;ctx.strokeStyle='#ffffff99';let previous=null;for(let j=Math.max(0,index-20);j<=index;j++){const p=getPose(F[j],key).find(p=>p.name===name);if(previous&&p){ctx.beginPath();ctx.moveTo(...previous);ctx.lineTo(...p.xy);ctx.stroke();}previous=p?p.xy:null;}for(const predicted of [false,true]){ctx.strokeStyle=predicted?'#ffbc6b99':'#55deef99';ctx.setLineDash(predicted?[5,4]:[]);previous=null;for(let j=Math.max(0,index-20);j<=index;j++){const b=F[j].bat.find(b=>b.predicted===predicted),p=b&&(b.head||b.center);if(previous&&p){ctx.beginPath();ctx.moveTo(...previous);ctx.lineTo(...p);ctx.stroke();}previous=p||null;}ctx.setLineDash([]);}}
function canvas(id,height){const c=el(id),ratio=window.devicePixelRatio||1,w=c.clientWidth||700;c.width=Math.round(w*ratio);c.height=Math.round(height*ratio);const ctx=c.getContext('2d');ctx.scale(ratio,ratio);return{c,ctx,w,h:height};}
function xAt(source,w){return 44+(source-first)/span*(w-60);}
function plot(id,series,bounds=null){const{ctx,w,h}=canvas(id,160);ctx.clearRect(0,0,w,h);const nums=series.flatMap(s=>s.values.filter(finite));let lo=bounds?bounds[0]:Math.min(0,...nums),hi=bounds?bounds[1]:Math.max(0,...nums);if(hi<=lo)hi=lo+1;const y=v=>h-24-(v-lo)/(hi-lo)*(h-40);ctx.strokeStyle='#334254';ctx.beginPath();ctx.moveTo(44,10);ctx.lineTo(44,h-24);ctx.lineTo(w-10,h-24);ctx.stroke();ctx.font='11px system-ui';ctx.fillStyle='#aabacf';ctx.fillText(hi.toPrecision(3),2,16);ctx.fillText(lo.toPrecision(3),2,h-24);ctx.fillText(String(first),44,h-6);ctx.fillText(String(last),w-36,h-6);if(!nums.length)ctx.fillText('No available evidence for this trace',65,65);series.forEach((s,k)=>{ctx.strokeStyle=s.color||colors[k%colors.length];ctx.lineWidth=1.7;ctx.beginPath();let active=false;s.values.forEach((v,i)=>{if(!finite(v)){active=false;return;}const x=xAt(sourceIds[i],w);if(active)ctx.lineTo(x,y(v));else ctx.moveTo(x,y(v));active=true;});ctx.stroke();});ctx.strokeStyle='#fff9';ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(xAt(sourceIds[index],w),10);ctx.lineTo(xAt(sourceIds[index],w),h-24);ctx.stroke();ctx.setLineDash([]);}
function derived(key,name){const velocity=F.map(()=>null),acceleration=F.map(()=>null),vectors=F.map(()=>null);for(let i=1;i<F.length;i++){const p=getPose(F[i-1],key).find(p=>p.name===name),q=getPose(F[i],key).find(p=>p.name===name),dt=sourceIds[i]-sourceIds[i-1];if(p&&q&&p.usable!==false&&q.usable!==false){vectors[i]=q.xy.map((v,k)=>(v-p.xy[k])/dt);velocity[i]=Math.hypot(...vectors[i]);}if(i>1&&vectors[i]&&vectors[i-1])acceleration[i]=Math.hypot(...vectors[i].map((v,k)=>(v-vectors[i-1][k])/dt));}return{velocity,acceleration};}
function drawPlots(){const name=el('joint').value,raw=derived('raw',name),ref=derived(refinedKey(),name);const scores=D.curves.filter(s=>s.field==='activity_score'&&s.values.some(finite));plot('scorePlot',scores);el('scoreLegend').textContent=scores.length?scores.map((s,i)=>['cyan','orange','purple','green'][i%4]+': '+s.name).join(' · ')+' · uncalibrated activity scores':'No activity score curves emitted.';const confidence=F.map(f=>{const p=getPose(f,refinedKey()).find(p=>p.name===name);return p?p.confidence:null;});plot('confidencePlot',[{values:confidence}], [0,1]);const jointIndex=D.engine_joint_names.indexOf(name);for(const [key,id,kind] of [['joint_speed','velocityPlot','velocity'],['joint_acceleration','accelerationPlot','acceleration']]){const engine=D.curves.find(s=>s.name===key&&s.field==='values');const useEngine=engine&&jointIndex>=0;const series=useEngine?[{values:engine.values.map(row=>Array.isArray(row)?row[jointIndex]:null),color:colors[0]}]:[{values:raw[kind],color:colors[1]},{values:ref[kind],color:colors[0]}];plot(id,series);el(kind+'Legend').textContent=useEngine?'Engine trace: '+engine.unit+'; analysis pixel geometry.':'Orange: raw · cyan: '+(D.has_refined?'refined':'legacy tracked')+' · source pixels/source-frame'+(kind==='acceleration'?'²':'')+'; sampled apparent motion, not physical speed.';}}
function eventSource(e){if(finite(e.source_frame))return e.source_frame;if(Number.isInteger(e.frame_index)&&F[e.frame_index])return F[e.frame_index].source_frame;return null;}
function drawPhases(){const{ctx,w,h}=canvas('phaseCanvas',105);ctx.font='11px system-ui';ctx.fillStyle='#aabacf';ctx.fillText('Legacy',0,24);ctx.fillText('Events',0,60);ctx.fillText('Labels',0,93);for(const [i,r]of D.legacy_ranges.entries()){const x=xAt(r.start,w),end=xAt(r.end,w);ctx.fillStyle=colors[i%colors.length]+'66';ctx.fillRect(x,10,Math.max(3,end-x),22);ctx.fillStyle='#fff';ctx.fillText(r.name,x+3,25);}for(const e of Object.values(D.events)){const source=eventSource(e);if(finite(source)){ctx.fillStyle='#55deef';ctx.fillRect(xAt(source,w)-1,43,3,22);}}for(const e of D.ground_truth_events){const start=finite(e.source_frame)?e.source_frame:e.source_frame_start,end=finite(e.source_frame_end)?e.source_frame_end:start;if(finite(start)){ctx.fillStyle='#9ce49e77';ctx.fillRect(xAt(start,w)-1,77,Math.max(3,xAt(end,w)-xAt(start,w)),22);}}ctx.strokeStyle='#fff';ctx.beginPath();ctx.moveTo(xAt(sourceIds[index],w),0);ctx.lineTo(xAt(sourceIds[index],w),h);ctx.stroke();}
function attachEvidence(parent,value){const details=node('details'),summary=node('summary','Evidence / full record'),pre=node('pre',JSON.stringify(value,null,2));details.append(summary,pre);parent.append(details);}
function cards(){el('eventCards').replaceChildren();for(const[name,e]of Object.entries(D.events)){const card=node('div',undefined,'card');card.append(node('h3',name),node('div','Status: '+(e.status||'unspecified'),'muted'));const source=eventSource(e);if(finite(source)){const b=node('button','Source '+source+' · score '+(finite(e.score)?e.score.toFixed(3):'unavailable'));b.addEventListener('click',()=>seekSource(source));card.append(b);}card.append(node('p',e.reason||'No additional reason provided.'));if(e.temporal_support)card.append(node('small','Support '+e.temporal_support.source_frame_start+'–'+e.temporal_support.source_frame_end+' · '+e.temporal_support.kind,'muted'));attachEvidence(card,e);el('eventCards').append(card);}if(!Object.keys(D.events).length)el('eventCards').append(node('p','No new-engine event result in this bundle.','muted'));for(const[name,records]of Object.entries(D.candidates)){const card=node('div',undefined,'card');card.append(node('h3',name));for(const e of Array.isArray(records)?records:[]){const source=eventSource(e)??e.source_frame_start;if(finite(source)){const b=node('button','Source '+source+(finite(e.score)?' · '+e.score.toFixed(3):''));b.addEventListener('click',()=>seekSource(source));card.append(b);}}attachEvidence(card,records);el('candidateCards').append(card);}for(const e of D.ground_truth_events){const start=finite(e.source_frame)?e.source_frame:e.source_frame_start,kind=e.label_kind||e.provenance||'unknown provenance';const b=node('button',(e.name||e.event||'reference')+' · '+kind+(finite(start)?' · source '+start:''));if(finite(start))b.addEventListener('click',()=>seekSource(start));el('referenceList').append(b);}el('referenceNote').textContent=D.ground_truth_events.length?'Reference labels retain their supplied definitions. Public phase proxies are not physical-contact truth.':'No reference event labels supplied; these plots alone do not measure accuracy.';el('diagnostics').textContent=JSON.stringify(D.diagnostics,null,2);}
function observations(){const frame=F[index],a=new Map(frame.raw.map(p=>[p.name,p])),b=new Map(frame[refinedKey()].map(p=>[p.name,p]));el('jointTable').replaceChildren();for(const name of D.joint_names){const p=a.get(name),q=b.get(name),row=node('tr');const flags=q?['interpolated','corrected','ambiguous'].filter(k=>q[k]).concat(q.usable===false?['unusable']:[]):[];for(const text of [name,xyText(p),xyText(q),q&&finite(q.confidence)?q.confidence.toFixed(3):'unavailable',flags.join(', ')||'—'])row.append(node('td',text));el('jointTable').append(row);}el('batDetails').textContent=frame.bat.length?frame.bat.map(b=>(b.predicted?'Predicted/proxy bat':'Image-observed bat evidence')+' · confidence '+(finite(b.confidence)?b.confidence.toFixed(3):'unknown')+' · '+b.geometry).join(' | '):'No bat evidence at this source frame.';}
async function render(){const token=++drawToken,frame=F[index];el('scrubber').value=index;el('sourceInput').value=frame.source_frame;el('readout').textContent='Source frame '+frame.source_frame+' · analysis frame '+frame.analysis_frame+' / '+(F.length-1)+(finite(frame.pts)?' · playback PTS '+frame.pts.toFixed(4)+' s':'');drawPlots();drawPhases();observations();const image=await getImage(index);if(token!==drawToken)return;for(const[id,key]of[['original',null],['raw','raw'],['refined',refinedKey()]]){const c=el(id);c.width=frame.width;c.height=frame.height;const ctx=c.getContext('2d');ctx.drawImage(image,0,0);if(key){if(el('trailToggle').checked)drawTrails(ctx,key);if(el('poseToggle').checked)drawPose(ctx,getPose(frame,key));if(el('batToggle').checked)drawBat(ctx,frame);if(!getPose(frame,key).length){ctx.fillStyle='#000a';ctx.fillRect(0,0,c.width,28);ctx.fillStyle='#fff';ctx.font='15px system-ui';ctx.fillText('Pose unavailable on this frame',8,20);}}}}
function stop(){playing=false;clearTimeout(timer);el('play').textContent='Play';}
function tick(){if(!playing)return;if(index>=F.length-1){stop();return;}const current=index,next=index+1,delta=finite(F[next].pts)&&finite(F[current].pts)?1000*(F[next].pts-F[current].pts):100;timer=setTimeout(()=>{setIndex(next);tick();},Math.max(20,Math.min(2000,delta)));}
el('clip').textContent=D.clip_id+' · '+D.engine_version;
el('sourceVerification').className=D.source_verification.status==='verified'?'green':'note';
el('scrubber').max=F.length-1;
el('timeNote').textContent=D.timeline.verified_capture_fps?'Verified capture FPS: '+D.timeline.verified_capture_fps+'. Playback PTS is displayed separately.':'Capture FPS unknown. Source-frame units only; playback timestamps and viewer pacing are not physical timing.';
if(!D.has_refined)el('refinedTitle').textContent='Legacy tracked pose (new refinement unavailable)';
for(const name of D.joint_names){const option=node('option',name);option.value=name;el('joint').append(option);}if(D.joint_names.includes('left_wrist'))el('joint').value='left_wrist';
el('scrubber').addEventListener('input',e=>{stop();setIndex(Number(e.target.value));});
el('previous').addEventListener('click',()=>{stop();setIndex(index-1);});el('next').addEventListener('click',()=>{stop();setIndex(index+1);});
el('go').addEventListener('click',()=>{stop();seekSource(Number(el('sourceInput').value),true);});
el('play').addEventListener('click',()=>{if(playing){stop();return;}if(index===F.length-1)setIndex(0);playing=true;el('play').textContent='Pause';tick();});
for(const id of ['poseToggle','batToggle','trailToggle','joint'])el(id).addEventListener('change',render);
for(const id of ['phaseCanvas','scorePlot','confidencePlot','velocityPlot','accelerationPlot'])el(id).addEventListener('click',e=>{stop();const r=e.target.getBoundingClientRect(),fraction=Math.max(0,Math.min(1,(e.clientX-r.left-44)/(r.width-60)));seekSource(first+fraction*span);});
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA','BUTTON','SUMMARY'].includes(document.activeElement.tagName))return;if(['ArrowLeft','ArrowRight','Home','End',' '].includes(e.key)){e.preventDefault();if(e.key===' '){el('play').click();return;}stop();setIndex(e.key==='Home'?0:e.key==='End'?F.length-1:index+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?10:1));}});
window.addEventListener('resize',()=>{drawPlots();drawPhases();});cards();render().catch(error=>message('Rendering error: '+error.message));
</script></body></html>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.bundle.resolve(), args.video.resolve()}:
        parser.error("Debug output must not overwrite its source video or analysis bundle")
    bundle = json.loads(args.bundle.read_text())
    verification = _verify_source_media(bundle, args.video)
    import cv2
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open source video: {args.video}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    payload = _payload(bundle, frames)
    payload["source_verification"] = verification
    _write_debug(payload, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
