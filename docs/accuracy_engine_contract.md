# Independent offline evidence engine: contract and limitations

The new `app.pipeline.accuracy.analyze_sequence` is an executable NumPy engine
for a complete, short clip. It is opt-in research/shadow functionality. It does
not replace the existing classifier by default, and passing its synthetic tests
does not establish improved accuracy on new baseball videos.

The purpose of this component is to remove specific failure dependencies before
learning or evaluating sport-specific event semantics: a missing load does not
prevent searching for foot movement; lateral movement does not require a
vertical leg lift; uncertain ankle identity does not become a high-speed step;
and a hand-speed maximum does not become physical ball contact.

## API and frame contract

```python
from app.pipeline.accuracy import AccuracyConfig, analyze_sequence

result = analyze_sequence(
    raw_pose_sequence,
    video_width=1280,
    video_height=720,
    source_frame_indices=original_frame_numbers,
    timestamps=None,  # only supply verified capture times in seconds
    batting_direction="right",
    bat_trajectory=bat_trajectory,
    config=AccuracyConfig(),
)
```

Input keypoints use normalized coordinates on the declared analysis canvas.
The engine converts them to pixels before computing distances, so a 16:9 image
does not treat a unit of normalized x as a unit of normalized y. Every output
event preserves three distinct indices:

| Field | Meaning |
| --- | --- |
| `sample_index` | Position in the supplied pose sequence and diagnostic arrays. |
| `frame_index` | The input `PoseResult.frame_index`, used by the existing pipeline. |
| `source_frame` | The corresponding original video frame number. |
| `timestamp_seconds` | Verified capture time, or `null`. |

Both frame sequences must be strictly increasing and unique. The engine rejects
ambiguous mappings rather than sorting or silently renumbering them. Regular
subsampling is supported: frame numbers `[100, 103, 106]` remain those source
frames, and differentiation divides by the actual interval of three source
frames. Gaps larger than the configured multiple of the nominal sampling
interval, or changes in tracked person ID, break continuity.

No FPS is inferred. Penn Action's generated AVI playback FPS must not be passed
as verified capture timing. With unknown capture timing, rates remain per source
frame and all event timestamps remain `null`. Frame support windows describe the
observations used; they are not statistical confidence intervals.

Algebraically reflecting an existing coordinate array while retaining its labels
does not change the source-side joint naming or the player's handedness. Actual
image reflection followed by fresh model inference is a different operation;
its label convention must also be restored, as the experiment below demonstrates.
The service's frame map owns crop, resize, and pixel-mirror provenance outside
this engine. Source-side naming remains a model convention, not verified
anatomical ground truth.

### Shared service/training inputs and selected swing scope

`app/services/accuracy_input.py` is the common cache/service validator. Raw
observations are canonical; a separate tracked `pose_sequence` can coexist but
cannot silently become the learned input. Canvas dimensions, original length,
per-pose source IDs, the full timeline, and mirror/name-restoration provenance
must agree. Explicit oracle studies use a separate, production-ineligible mode.

When the legacy report sets `swing_window.isolation_applied`, the service limits
raw/tracked poses and bat observations to those inclusive analysis-frame bounds.
Original `frame_index` values and the full source timeline are retained. Missing
pose rows become empty observations only inside the selected window.

A coherent isolated motion candidate does **not** establish that the window
contains all three phases required by the learned model. Such crops therefore
keep independent evidence but abstain from learned decoding with
`complete_swing_scope_unconfirmed`. Unknown full-clip scope uses
`single_swing_scope_unconfirmed`. A whole-clip caller declaration cannot validate
a cropped window or override explicitly detected multiplicity. These decisions
do not depend on successful load/stride phase detection.

The report API applies the same abstention policy to results saved before
`analysis_scope` existed. A missing/null scope needs positive legacy evidence:
explicit false isolation/multiplicity flags, exactly one candidate with valid
integer bounds and peak, an impact anchor inside that candidate, and an enclosing
legacy analysis window. Missing or contradictory evidence withholds only learned
boundaries with `single_swing_scope_unconfirmed`; independent body evidence stays
available. A malformed non-null scope is not upgraded using legacy metadata.
Recovered assurance is carried in a minimal public `full_clip_single_candidate`
scope so response serialization and repeated projection preserve the decision.
Legacy window bounds are not copied into source-frame or full-clip bounds.

### Actual pixels versus abstract coordinate reflection

The engine's algebraic mirror tests hold joint names fixed while reflecting x.
They do not show what RTMPose will predict when presented with a newly reflected
human image. A separate diagnostic used `cv2.flip(image, 1)` before fresh
RTMPose-m/ONNX CPU inference, then restored pixels with
`x_source = (width - 1) - x_mirrored`. The original-image prediction was the
reference; no Penn keypoint or event ground truth was read.

| Clip / source frame | Common qualified body joints | Keep names: RMS distance | Exchange bilateral names: RMS distance |
| --- | ---: | ---: | ---: |
| `0168 / 0` | 12/12 | 36.99 px | 1.27 px |
| `0170 / 27` | 12/12 | 46.62 px | 1.03 px |
| `0200 / 20` | 8/12 | 47.23 px | 8.03 px |

All three images were 480×270. Both hypotheses used the same joint intersection:
the original point, mirrored same-name point, and mirrored opposite-name point
had to be available and have confidence at least 0.5. Missing wrists/ankles in
the third pair were recorded as missing, not zero error. Across 32 returned
joints, pooled RMS was 43.43 px with names retained and 4.14 px with names
exchanged. These are consistency measurements against another model output,
not localization accuracy against anatomy. Three selected images do not
establish complete model equivariance or an accuracy benchmark.

The result rules out assuming that this image-mirror inference path preserves
the original-image joint names automatically. The pipeline now applies
`restore_source_joint_names` after inference on mirrored pixels and before
tracking. This exchanges bilateral names, while coordinates remain on the
analysis canvas. The original player handedness is retained; pixel coordinates
are mapped back separately by `AnalysisTimeline`. The transform is recorded as
`pose_label_transform="swap_bilateral_names_after_pixel_mirroring"`. The
experimental service rejects mirrored caches containing keypoints without that
provenance. Empty observations have no bilateral names to validate. No
additional name exchange is applied inside this engine. Unmirrored Penn caches
and their measured baseline are unaffected.

Reproduce the actual image experiment on locally prepared data with:

```sh
.venv/bin/python -m scripts.diagnose_pixel_mirror \
  --data-root /local/penn_action \
  --samples 0168:0 0170:27 0200:20 \
  --output /local/rtmpose_pixel_mirror_diagnostic.json
```

Indices after the colon are zero-based source frames; the script reads Penn's
one-based JPEG filenames. It creates/releases an estimator for each pair and
resets the primary-bbox state before each inference. It retains default CPU,
model, graph, and returned-point settings, and writes source/model SHA-256,
raw outputs, per-joint distances, common-cohort masks, and missing counts to
local JSON. It neither reads GT nor changes production configuration. The
unit tests verify comparison geometry and denominators without model inference;
they are not additional real-image experiment results.

## What the engine actually computes

### 1. Separate coordinate availability from trustworthy evidence

`refine_pose_sequence` retains raw coordinates and raw model confidences. Its
`observed_mask` means a finite, confidence-eligible model localization that was
not interpolated. It does **not** mean a human verified the localization. Its
`usable_mask` additionally excludes ambiguous identity and display interpolation.

A missing or low-confidence point may be linearly interpolated over a short
continuous gap for visual inspection. These values carry an interpolation mask
and never become event evidence. Derivatives require valid observations on both
ends, the same joint support, and a continuous source-frame edge. A switch from
two visible wrists to one cannot itself create an instantaneous hand velocity.

The conventional `refined_poses` interface assigns confidence zero to excluded
points, so downstream feature code cannot accidentally accept them merely
because their coordinates are finite. The richer diagnostic arrays preserve
the original confidence and exclusion reason. Inputs are never modified;
configuration is frozen and returned NumPy buffers are read-only.

### 2. Propose conservative ankle identity reassignment

For each continuous run of bilateral ankle observations, a two-state shortest
path considers the raw and exchanged ankle assignment. The full run contributes
to the decision. Transition costs use ankle displacement, knee-to-ankle vector
continuity, and hip-to-ankle vector continuity. Per-frame costs compare projected
shank lengths with an early observed reference from that same clip. A state
change incurs a penalty, preventing a nearest-neighbour rule from automatically
swapping names whenever real legs cross.

The alternative-path cost margin is retained as a diagnostic, not a probability.
A correction requires complete hip/knee/ankle support and a clear path margin.
Close ankle overlap, missing limb support, or conflicting chain evidence instead
marks the side-specific observation ambiguous. Raw coordinates and the proposed
reassignment remain separately available.

This method anchors identity to the first raw assignment in a continuous run.
It cannot prove anatomical left/right, repair an entirely mislabeled clip, or
resolve a simultaneous whole-limb label exchange from continuity alone. A
confident model can be consistently wrong. Named-identity agreement against
dataset annotations must therefore be evaluated separately from temporal
smoothness and from localization error.

### 3. Analyze relative motion in a projected body reference

The robust scale reference is the clip median of observed shoulder-to-hip
lengths in pixels. If no torso lengths are available, an observed hip-knee-ankle
chain length can serve as an explicitly named fallback. Neither reference is a
physical body measurement, and the fallback is not silently called torso length.
Without a reference, body-normalized metrics remain unavailable.

Three independent trajectories are constructed:

| Signal | Coordinates | What it suppresses and what it retains |
| --- | --- | --- |
| Hand | Mean visible wrists relative to bilateral shoulder/hip centre | Suppresses common image translation; retains projected hand motion. |
| Foot | Lead-labelled ankle minus the other ankle | Suppresses common translation; retains lateral and vertical ankle-separation motion. |
| Body | Both shoulders relative to hip centre | Retains projected body configuration changes without requiring foot movement. |

Joint confidence gates eligibility and contributes to evidence quality. It does
not continuously reweight coordinate centres: changing confidence on stationary
joints must not manufacture motion. Zoom, camera rotation, depth motion, and
perspective remain confounds. Foot separation also cannot by itself distinguish
movement of the lead foot from movement of the trailing foot. Unknown handedness
must be recorded as an input assumption, not inferred as confirmed anatomy.

### 4. Decode each motion interval over the complete run

Speeds are calculated using source-frame or verified-time differences. A centred
three-sample median reduces isolated speed spikes within continuous support.
Each signal estimates a background noise level from its lower-speed observations
and applies a body-relative noise floor. A two-state minimum-cost decoder chooses
moving/stable labels using both past and future frames, a transition cost, and
the entire observed run. Minimum supported duration and integrated travel reject
isolated spikes. These are versioned engineering defaults; they have not been
calibrated as human biomechanics or optimized on a test set.

Correct source-time differentiation and body normalization do not establish
invariance across recording cadence or swing speed. The noise floor still uses
`motion_noise_floor_scale / nominal_step`, and minimum moving/stable durations
are measured in samples. They remain engineering heuristics: a different sample
rate or a faster/slower swing can change which intervals pass them. The learned
head's context offsets are measured in source frames, so the same offsets do
not represent equal physical durations at different capture FPS. Cross-FPS,
cross-speed, and cross-style generalization has not been demonstrated. The
candidate defaults are frozen for quantitative comparison; these limitations
must be tested with additional data rather than hidden by normalization claims.

All accepted intervals are preserved. Body, hand, and foot intervals may overlap.
The strongest integrated hand-motion burst supplies hand timing proxies. Foot
settling candidates require preceding resolved motion and a continuous stable
suffix; their search is never restricted to a detected load interval. Distance
to the selected hand burst is a soft ranking preference, not a prerequisite or
hard temporal order. A gap at apparent settling prevents an event estimate.

The implementation does not impose six mutually exclusive swing phases. The
separate learned temporal head can estimate the two boundaries of the public
three-phase annotation protocol; it does not supply ground truth for all of
these independent signals.

## Event semantics

Every event has `status`, `sample_index`, `frame_index`, `source_frame`,
`timestamp_seconds`, `score`, `score_kind`, `temporal_support`, `semantic`,
`evidence`, and `reason`. Scores are uncalibrated ranking evidence. There is no
automatic `absent` claim: a static or occluded signal cannot establish that a
physical event did not occur.

| Event key | Implemented meaning | Not established by this output |
| --- | --- | --- |
| `body_motion_onset` | Onset of selected body configuration motion. | Biomechanical load, weight transfer, or 3D rotation onset. |
| `foot_motion_onset` | Onset of selected ankle-separation motion. | Foot leaving the ground. |
| `foot_plant_candidate` | Ankle separation settles after resolved movement. | First physical foot-ground contact. |
| `hand_motion_onset` | Onset of selected relative hand-motion burst. | A verified forward-swing or biomechanical acceleration event. |
| `peak_hand_speed` | Maximum smoothed projected hand speed in the selected burst. | Physical ball contact or bat velocity. |
| `bat_speed_peak` | Maximum image speed from non-predicted observed bat-head points. | Physical ball contact, 3D bat speed, or mph. |
| `motion_end` | Sustained low relative hand speed following the selected burst. | Completion of every body/foot movement. |
| `contact` | Always unavailable in this component. | Contact is not manufactured from other event proxies. |

Bat analysis accepts explicit pixel or normalized endpoint coordinates and
excludes `is_predicted=True` observations, including wrist-derived bat priors.
It can continue when all body keypoints are missing. A detector's
`is_predicted=False` flag establishes provenance from image processing, not the
correctness of a particular bat line. A false detected line can still generate
a misleading image-speed peak, which is why the event retains narrow semantics.

The service adapter expands an empty pose list into empty observations on the
selected swing window, or the declared full timeline when no isolation applies.
These are clock placeholders with no invented
keypoints; `pose_observations_status="unavailable"` and
`pose_observations_reason="no_pose_observations"` remain explicit. This lets
independently supplied image bat evidence retain its original source mapping.
The offline evidence wrapper also retains already collected observations if the
strict legacy classifier/predictor raises: the legacy prediction records
`status="unavailable"`, its exception type, and the reason. The frozen baseline
entry point remains strict. Backend failures before any observations are still
extraction errors.

Cached replay validates source indices against known decoded-frame counts and
checks that a stored pixel transform agrees with the declared geometry. A
conflicting cache fails before inference. The single-video CLI writes its final
JSON atomically after decoded-frame and debug-overlay validation succeeds. Its
default preserves all decoded frames; the service shadow path retains the
existing preprocessing policy of sampling high-FPS input to approximately
30 playback FPS. These paths therefore have explicit, potentially different
temporal sampling, even though they use the same evidence engine.

## Debug data and reproducibility

The offline engine's `schema_version` is `myswing.accuracy.v1`. Its result includes a frozen-config
version and SHA-256 fingerprint, frame map, coordinate/reference metadata,
independent events, overlapping intervals, and ranked foot-settle candidates.
`pose` contains raw/refined pixel coordinates, raw/refined confidences, and
per-keypoint masks. `curves` contains hand/foot/body/bat speeds, activity scores,
decision thresholds, joint velocity vectors, and joint acceleration vectors.
`bat` separates observed and predicted endpoint traces. Floating invalid values
serialize as JSON `null`, never `NaN` or infinity.

The web worker stores a separate `myswing.accuracy.public.v1` allowlisted
response. It exposes known events, source-frame/capture-time units, support
windows, selected scope, safe reason codes, and model version/hash. Raw arrays,
training cohort IDs, research provenance, paths, and exception strings remain
offline or in server diagnostics. The report API applies the same projection
to older persisted full research results. `run_accuracy_analysis` defaults to
public output; `analyze_cached_clip` explicitly requests offline detail.

External NPZ metadata must be an object with valid nested config/provenance
objects and finite JSON values; parameter checksums alone are insufficient.
Optional learned results and complete research results are checked with
`allow_nan=False` before persistence. Ordinary failures are isolated, while
Celery `SoftTimeLimitExceeded` propagates to the task's timeout failure path.

Run the component regression tests without loading service fixtures:

```sh
.venv/bin/python -m pytest -q --confcutdir=tests/unit \
  tests/unit/test_accuracy_engine.py
```

The initial suite contains 28 passing cases, including parameterized frame-map
checks. It covers low lateral stride before later hand movement, no-step swings,
missing joints, gaps, interpolation, persistent and transient high-confidence
ankle exchanges, ambiguous/real leg crossings, mirror and resolution invariance,
camera translation, confidence fluctuation, verified timing, bat provenance,
strict JSON, deterministic output, and input immutability.

A service-path smoke run on the first six extracted Penn clips (`0168`–`0173`,
314 frames) completed for all six. It produced hand peaks in five and foot-settle
candidates in four; contact remained unavailable in all six. No usable point
was interpolated or identity-ambiguous. These are execution/coverage diagnostics,
not event-accuracy results. In `0170`, the hand peak was 34, the foot-settle proxy
42, and the bat image-speed peak 14. The disagreement demonstrates why replacing
one of those names with “impact” or “ground contact” would be unjustified. No
defaults were tuned on those clips.

Promotion requires matched evaluation on frozen, appropriately separated data,
with all samples retained in detection/abstention denominators, direct pose
localization comparison where annotations permit it, and independent human
foot/contact labels where physical events are the intended target. Coverage,
smoothness, model confidence, and localization accuracy must remain separate.
