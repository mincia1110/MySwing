# Standalone accuracy debugger

[`scripts/render_swing_debug.py`](../scripts/render_swing_debug.py) creates an
offline HTML artifact with embedded source frames. Open the file in a browser;
it needs no API server, database, CDN, or network connection.

```sh
.venv/bin/python -m scripts.render_swing_debug \
  --bundle /path/to/analysis-bundle.json \
  --video /path/to/original-swing.avi \
  --output /tmp/swing-review.html
```

The video must be the **original decoded source**, before crop, resize,
mirroring, or frame sampling. The renderer applies
`timeline.analysis_to_source_matrix` to the overlays and embeds exactly the
frames named in `timeline.source_frame_indices`. Incorrect dimensions,
out-of-range frame indices, mismatched engine source IDs, and unknown coordinate
spaces raise errors instead of producing a plausibly aligned display.

If the bundle declares `media_sha256`, the CLI checks the original file bytes
**before decoding**. A different video is rejected even when its dimensions and
frame count match. A legacy bundle without that hash has a visible
**Source identity unverified** banner. The decoded-frame Python API below
cannot verify encoded-file identity and always reports that limitation.

The Python API is:

```python
from pathlib import Path
from scripts.render_swing_debug import render_debug

render_debug(bundle, original_bgr_frames, Path("/tmp/swing-review.html"))
```

`original_bgr_frames` is the full original `list[np.ndarray]` from OpenCV.
`bundle` contains the explicit `AnalysisTimeline.to_dict()` result, raw pose,
legacy tracked pose, bat trajectory, legacy phase ranges, and optionally the
new engine's `accuracy_analysis` result. Pose/bat frame indices are analysis
indices; the engine's `source_frame` fields map to the original video. A bundle
without new-engine output displays the legacy tracked sequence and labels that
fallback clearly. Rendering does not silently run models or invent new results.

## What to inspect

- The three panes synchronize original imagery, raw pose, and refined pose.
  Filled points and solid bat lines denote observations; hollow points and
  dashed lines denote interpolation/prediction. Identity corrections are square,
  and ambiguous/unusable points are crossed. Selecting a joint highlights it.
  A headless normalized bat length uses the analysis canvas height as its scale.
  Wrist-only predictions with the legacy unknown-orientation placeholder show
  only a center point, not an invented horizontal bat.
- The slider and arrow keys move through analyzed samples while displaying the
  exact original source frame. “Go to exact frame” rejects a source frame that
  was not analyzed. Clicking a curve or reference event selects the nearest
  available sample and says when the requested frame differs.
- Legacy phase ranges, independent event markers, event scores, confidence,
  joint velocity, and joint acceleration share the source-frame axis. Engine
  traces retain their units. Derived fallback traces use source pixels per
  source-frame; they are apparent image motion, not physical speed.
- Event cards expose status, abstention reason, support window, score, and full
  evidence. Candidate intervals remain inspectable alongside the selected event.
  A support window is not a statistical confidence interval. Detector confidence
  and uncalibrated activity scores are not measurement accuracy.
- When `accuracy_analysis.learned_phase_analysis` is supplied, its event cards
  and score curves appear with a `learned/` prefix. The learned contact boundary
  remains separate from the independent `contact` event and cannot overwrite a
  no-contact-evidence abstention.
- Container presentation timestamps, when supplied, are explicitly playback
  metadata. The viewer does not infer capture FPS from them. Playback pacing
  is for review and is not an experiment measuring physical timing.

Optional reference markers use explicit provenance:

```json
{
  "ground_truth_events": [
    {
      "name": "contact_boundary",
      "source_frame": 31,
      "label_kind": "public_phase_proxy"
    },
    {
      "name": "foot_plant",
      "source_frame_start": 22,
      "source_frame_end": 24,
      "label_kind": "human_adjudicated"
    }
  ]
}
```

These are schema examples, not annotations for a particular video. A Penn phase
boundary is displayed as a public proxy, never as independently established
physical contact. Without reference annotations the viewer cannot quantify
event accuracy.

The HTML embeds the original imagery. Keep it outside public commits unless
that video's redistribution is authorized. Clip IDs, event names, reasons, and
other data are inserted using `textContent`; embedded JSON escapes script
terminators. The page's content policy disallows network connections and uses
only embedded JPEGs, inline styles, and local script.
