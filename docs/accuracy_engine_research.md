# Accuracy-first swing analysis: research and architecture decision

Research date: **2026-12-15**. Repository reviewed at
`ea5d91af8ef6ef77478cddee76c8ec1a0f735f20`. This document separates upstream
capabilities, findings in the existing repository, and design recommendations.
It does **not** report a new benchmark of the upstream models below. Runtime and
accuracy claims for this change belong in the accompanying evaluation results.

## Decision

Build an **offline hybrid evidence engine**: retain a runnable pose backend,
refine temporal identity conservatively, compute independently available event
evidence over the whole clip, and permit an explicitly trained compact temporal
head to contribute learned boundary evidence. Keep the legacy engine available
and retain its service default until independent evaluation supports promotion.

The decisive change is the representation of the task. A swing is a set of
partly overlapping movements and uncertain events, not a requirement to emit
six exclusive states. A missing stride event must not disable hand-motion or
bat-motion analysis. A stationary front foot does not prove an absent stride,
and a peak in wrist or bat speed does not prove ball contact. The engine should
return useful partial results with specific reasons for unavailable events.

The first implementation should operate on the existing model outputs and
ordinary CPU resources. Additional pose models and pretrained video encoders
are experiments with explicit adoption gates; they are not empty required
interfaces or prerequisites for running the engine.

## 1. What the repository actually establishes

| Finding | Evidence and scope | Design consequence |
| --- | --- | --- |
| The stride detector requires upward ankle displacement and searches after a detected load boundary. Rotation requires a detected stride boundary. | [`SwingPhaseClassifier`](../app/pipeline/swing_classifier.py), especially `_find_load_to_stride` and `_find_stride_to_rotation`. Missing load itself does not always stop stride: the failure is a detected late load restricting the search, or missing stride stopping rotation. | Detect foot movement/stabilization and torso movement independently; apply temporal relations after evidence extraction. |
| Seven of ten pilot clips did not produce a stride window. Six never crossed the lift threshold; one had qualifying lift before the load search start. | [Recorded stride diagnostics](../datasets/penn_action_baseball/pilot/admin/stride_diagnostics.ko.md). These are specific structural failures, not an estimated population failure rate. | Remove vertical lift as a universal prerequisite. Preserve these clips as regression/development cases, not independent test data. |
| High-confidence left/right ankle swaps occur. | The same diagnostics describe `0301`, including image review. [`PoseTracker`](../app/pipeline/pose_tracker.py) maintains person IDs by gaps and optionally smooths named trajectories; that is not anatomical left/right identity verification. | Identity repair must precede velocity calculation. Keep raw observations, proposed assignments, ambiguity, and accepted corrections inspectable. |
| Load uses absolute image-horizontal motion, despite backward-motion terminology. | `_compute_hip_backward_signal` and `_compute_hand_backward_signal` in the classifier. | Do not label an unsigned projected displacement as rearward weight transfer. |
| Additional direction, torso, and persistence rules worsened agreement on the small previously inspected holdout. | [Load ablation](../datasets/penn_action_baseball/pilot/admin/load_timing/ablation_findings.ko.md). The references are Sol reader intervals, not independently adjudicated human truth. | Do not treat more biomechanical-sounding rules or unchanged detection coverage as accuracy evidence. |
| At least one historical experiment mixes coordinate geometry. | [Classifier reproduction](../datasets/penn_action_baseball/pilot/admin/load_timing/classifier_method.ko.md) records original `480x360` dimensions with poses from a `480x271` crop. | Every feature must name its coordinate system and use the dimensions of that system; historical results are not silently rewritten. |
| Pose coverage improved without reliable contact localization. | [Existing two-video benchmark](pose_backend_benchmark.md): RTMPose-m has strong coverage but the broadcast contact error is 15 frames; all candidates abstain on the indoor clip. | Evaluate event error and coverage jointly. Confidence, segment stability, and coverage cannot replace labeled keypoint localization error. |
| The current branch already contains useful safeguards. | [`app/tasks/pipeline.py`](../app/tasks/pipeline.py) requires observed bat support or explicit contact input for contact-dependent analysis; normative evaluations are empty. [`BiomechanicsAnalyzer`](../app/pipeline/biomechanics_analyzer.py) marks unvalidated 3D kinematic sequence unavailable. | Preserve these protections. Do not describe the current system as indiscriminately publishing all legacy metrics. |

The speed-peak fallback in the task module also contains a preferred relative
trajectory window for long sequences. That is a clip-composition prior rather
than a visual observation of contact. Its effect requires a paired experiment;
source inspection alone does not establish how much of the measured error it
causes.

## 2. Candidate technologies verified against primary sources

“Cost” below is an engineering assessment, not a measured M4/RTX 3070 runtime.
Code, weights, and training-data permissions are separate. Upstream licensing
descriptions are recorded for selecting experiments; no restricted weights or
source datasets are redistributed by this document.

### Pose and temporal consistency

| Candidate | Available capability and potential benefit | Practical constraints and decision |
| --- | --- | --- |
| **RTMPose / RTMW / RTMW3D** | [MMPose](https://github.com/open-mmlab/mmpose) and [RTMLib](https://github.com/Tau-J/rtmlib) provide body/whole-body inference and published weights. RTMW adds foot landmarks useful for heel/toe motion; RTMW3D is a separate 3D whole-body option. | MMPose/RTMLib code is Apache-2.0; RTMLib explicitly distinguishes model training-data restrictions. Existing ONNX CPU execution is the lowest integration cost. Run body and whole-body on the same source frames and quantify feet/wrist errors before adopting. Merely adding landmarks does not establish contact or identity consistency. |
| **ViTPose / ViTPose++** | [Official repository](https://github.com/ViTAE-Transformer/ViTPose) provides configurations and pretrained checkpoints for transformer-based pose estimation. This is a meaningful per-frame localization challenger. | Apache-2.0 code; audit each selected checkpoint and datasets. Larger variants increase feature extraction cost; actual M4 and 3070 latency/fit must be measured. No inference that COCO ranking guarantees lower swing-event error. |
| **VideoPose3D** | [Official repository](https://github.com/facebookresearch/VideoPose3D) lifts temporal 2D trajectories to 3D using temporal convolutions. It demonstrates a concrete temporal model rather than independent-frame replacement. | [CC BY-NC](https://github.com/facebookresearch/VideoPose3D/blob/main/LICENSE), archived upstream, and pretrained-domain mismatch. Model-consistent depth is not physical 3D truth. Research comparator, not a default measurement source. |
| **BPPC: baseball-specific pose refinement** | [Oh and Kim, ICT Express 2025](https://doi.org/10.1016/j.icte.2025.03.008), [official code](https://github.com/OSHMOS/BPPC). Optimizes 2D pose using projected 3D standard swing motion and movement-aware confidence weighting. Particularly relevant to rapid/occluded joints. | Provided code uses a custom CUDA sampling extension and reference 3D motions. No clear project license was found in the inspected top-level README/tree; permission and data terms remain unresolved. Do not vendor it. Test the idea against unusual styles before accepting a standard-motion prior. |
| **SAM 3D Body** | [Official model](https://github.com/facebookresearch/sam-3d-body) supplies single-image full-body mesh recovery with feet/hands and optional keypoint/mask prompts. Checkpoints were released in November 2025. | Code and weights use the custom [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE); checkpoint access requires approval/authentication. The official model is single-image, not a guarantee of video consistency. Large pretrained models and rig dependencies add substantial integration cost. Defer metric use until baseball-specific 3D validation. |

A temporal refiner solves a different problem from choosing a larger pose model.
It can compare forward and backward evidence, test left/right assignments, and
reject isolated jumps. It can also erase real motion or smooth an incorrect
identity into a plausible trajectory. Therefore evaluate both localization and
event timing after refinement. Penalize implausible 2D segment changes softly:
projected limb lengths genuinely change under out-of-plane rotation. Never
enforce constant image-space bone length as a physical law.

### Bat, ball, and point evidence

| Candidate | Available capability and potential benefit | Practical constraints and decision |
| --- | --- | --- |
| **TAPIR / BootsTAPIR / TAPNext family** | [DeepMind TAP repository](https://github.com/google-deepmind/tapnet) supplies queried point tracking, visibility estimates, pretrained weights, and PyTorch/JAX implementations. Current upstream includes TAPNext/TAPNext++. Track verified handle/barrel seeds through multiple frames and compare forward/backward tracks. | Upstream explicitly licenses listed checkpoints and relevant code under Apache-2.0; dataset terms differ. Query points are required. A tracker follows a visual point, not the semantic concept “bat endpoint”; blur, occlusion, and endpoint drift still require evaluation. Prefer an optional offline experiment using small bat crops. |
| **CoTracker3** | [Official repository](https://github.com/facebookresearch/co-tracker) provides joint point tracking with offline and online use and pretrained checkpoints. Joint tracking is useful for checking nearby support points. | Most code is CC-BY-NC, with separately licensed components. Do not silently add it to a potentially commercial service. Sparse bat seeds and full-clip GPU memory need profiling. Research comparator if the intended use permits it. |
| **SAM 2.1 video segmentation** | [Official SAM 2 repository](https://github.com/facebookresearch/sam2) provides prompted masks, video propagation, and checkpoints. A mask can constrain a line/endpoint fit and distinguish a visible bat from an arm proxy. | Model/checkpoints are Apache-2.0; optional connected-component code has separate terms. Current requirements specify Python >=3.10 and PyTorch >=2.5.1; CUDA-oriented installation has an optional extension. Thin, blurred bats are a difficult transfer case. Mask propagation is not endpoint truth and needs prompt/initialization accounting. |
| **BaseballCV object models** | [Official project](https://github.com/BaseballCV/BaseballCV) lists pretrained bat and ball models plus baseball annotations. This is a more task-relevant detector candidate than generic person pose alone. | Current README describes AGPL/commercial licensing and per-folder exceptions, while top-level license listings are mixed. Audit the exact asset. Broadcast detections are boxes, not validated handle/barrel keypoints; amateur camera transfer and data rights must be checked. No automatic download/adoption in the core engine. |

For the first runtime, retain actual image-derived bat-line observations and
their quality flags when available. Keep wrist-derived geometry explicitly
marked as a proxy. For a follow-up endpoint dataset, label handle, barrel,
visibility, blur extent, and uncertain intervals on selected frames. Combine a
detector/mask proposal with local image edges and a temporal tracker, and
re-detect after occlusion. Do not allow predicted points to accumulate as fresh
independent observations.

Ball contact requires its own evidence. A visible bat trajectory plus a nearby
ball trajectory, abrupt ball direction change, and temporally aligned audio
can support a contact interval; none alone guarantees it. Audio can be delayed,
edited, or absent, and apparent 2D proximity can hide depth separation. When
these observations are absent, emit a swing-motion/contact-proxy candidate or
abstain rather than declare a physical collision.

### Temporal models and transfer

| Candidate | Useful idea and available artifacts | Data/cost/licensing decision |
| --- | --- | --- |
| **MS-TCN** | [Paper implementation](https://github.com/yabufarha/ms-tcn) demonstrates dilated temporal convolutions and refinement for action segmentation. A small noncausal temporal head can use full-clip pose, masks, and motion evidence. | No baseball event checkpoint is supplied. The original [license](https://github.com/yabufarha/ms-tcn/blob/master/LICENSE) is MIT **plus Commons Clause**, not plain MIT. Implement the compact head independently; do not copy restricted code. Train only events with labels. |
| **TCC / LAV** | [TCC, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Dwibedi_Temporal_Cycle-Consistency_Learning_CVPR_2019_paper.pdf) learns frame correspondence across action instances. [LAV, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Haresh_Learning_by_Aligning_Videos_in_Time_CVPR_2021_paper.pdf), [author-linked code](https://github.com/trquhuytin/LAV-CVPR21), adds video alignment and supplies Penn phase annotations. | Useful for progress/label efficiency, not a source of ground-truth foot plant. Alignment may force a leg kick onto a no-stride swing unless optional events and style differences are represented. LAV code license was not established from inspected top-level documentation; use published concepts and existing permitted annotations, not unlicensed vendoring. |
| **GolfDB / SwingNet** | [Official repository](https://github.com/wmcnally/golfdb) provides event localization in trimmed golf swings and a runnable PyTorch baseline. Shows that event localization can be learned directly from a complete sports clip. | CC BY-NC 4.0 code. Golf event definitions and physical timing do not transfer automatically to baseball. Architectural reference; not a baseball baseline or pretrained contact detector. |
| **V-JEPA 2 / 2.1 frozen video features** | [Official repository](https://github.com/facebookresearch/vjepa2) now includes V-JEPA 2.1, released March 2026, with pretrained video encoders and dense temporally consistent feature objectives. Frozen features could add image context missing from joints. | Most code MIT, some Apache-2.0; preserve model-specific terms when pinning weights. Feature extraction is substantially more involved than a compact head over cached coordinates; chunking must retain frame alignment. No swing-specific error or M4/3070 runtime established here. Evaluate only after the pose-only head and annotation protocol are functioning. |

An encoder trained on many videos may help recognize motion, but its token
stride can discard the frame precision needed for contact. Preserve the map
from every feature token to its source-frame support, then use high-resolution
local evidence to refine boundary timing. A clip classifier's correct action
label is not evidence of accurate internal event timing.

## 3. Three implementable architectures

| Architecture | Actual computation | Strengths | Main failure mode / data needed | Verdict |
| --- | --- | --- | --- | --- |
| **A. Deterministic spatiotemporal engine** | Existing pose inference; conservative bilateral assignment/refinement; body-scale-normalized motion; independently scored event candidates; optional partial-order decoding. | Runnable with current CPU resources; transparent evidence; easy ablation and failure review. | Rules still encode style/camera assumptions. Real human event labels are needed to validate thresholds and abstention. | Required executable foundation and comparator. |
| **B. Learned full-clip temporal engine** | Pose/masks/flow or frozen RGB features; small bidirectional TCN/Transformer; event heatmaps and optional segment head; held-out calibration. | Learns context jointly and avoids fixed one-frame displacement thresholds. | Small data can learn clip position or editing conventions; frame split leakage is severe. Labels for only two coarse boundaries cannot supervise six baseball events. | Implement a compact head for the labels that actually exist; do not make it the sole authority. |
| **C. Hybrid multi-evidence engine** | A's observations and geometry plus B's learned distributions; explicit missingness and provenance; global consistency checks; conservative measurement eligibility. | Can operate when a modality/event is missing, preserve independent evidence, and add learned features without fabricating observations. | Conflicting evidence and correlated model errors require calibrated arbitration. More components can increase debugging cost. | **Selected.** Start with the small runnable subset, grow only on measured gains. |

The selected hybrid has two separate outputs: **event candidates** and
**measurements**. A temporal head may improve where an action boundary lies;
that does not authorize a bat-speed value or a 3D rotation angle. Compatibility
phase ranges for the existing UI are a presentation view of supported events,
not the internal state of the engine.

The first trainable implementation in
[`accuracy/learned.py`](../app/pipeline/accuracy/learned.py) is deliberately a
small **bidirectional context softmax head**, implemented with NumPy/SciPy. It
uses body-relative coordinates, missingness/confidence features, source-frame
derivatives, and context offsets `[-4, -2, 0, 2, 4]`. Standardization is fitted on
training clips, and two ordered Penn boundaries are decoded jointly. This is
an executable learned comparator; it is not a trained TCN, Transformer, VLM, or
pretrained video encoder. More expressive models in the comparison table remain
experiments until their data and evaluation justify the additional complexity.

Feature version `body_relative_context.v3` also includes absolute horizontal
position relative to the hips and the magnitude of relative velocity. Equal-weight
horizontal mirror pairs make the convex linear-head objective symmetric in the
signed horizontal coefficients; those coefficients alone cannot retain horizontal
phase information under this training scheme. The explicit nonlinear descriptors
that remain unchanged under reflection address that structural issue. The
[pre-first-fit protocol amendment](../experiments/accuracy_v1/protocol.json)
records the algebraic reason and synthetic regression evidence; context offsets,
regularization and other fitting defaults were not selected on real validation
scores.

The implementation contract is:

1. Preserve source frame numbers and timestamps. Record playback FPS separately
   from verified capture FPS. Crops, resize, mirroring, and pose keypoint layouts
   are explicit metadata, not assumptions shared informally between functions.
2. Preserve raw pose and refined pose. Record interpolations, rejected points,
   swap proposals, and ambiguities. A repair never upgrades detector confidence
   into measured accuracy.
3. Extract torso-relative and body-scale-relative features with validity masks.
   Missing points are not zeros. Derivatives use source-frame gaps; physical
   time derivatives require verified timing. Camera motion and crop changes are
   separate from body motion.
4. Estimate each event from all available frames. Foot stabilization can exist
   without a visible vertical lift; torso/hand events can exist without a bat.
   Missing, unobservable, ambiguous, and truly absent are different states.
5. Permit a compact learned temporal head to contribute only its trained label
   definitions. Penn `phase_2_start` remains a labeled phase boundary/contact
   proxy, not an independently measured impact instant. Store checkpoint,
   feature version, training split, and label definition with its output.
6. Apply global temporal constraints only to events that are present and
   meaningful for that swing. A decoder can maximize summed event scores under
   an allowed partial order with explicit null states; it must not force a
   stride or make all later events disappear because one is missing. Keep both
   independent candidates and final choices for audit.
7. Use normalized score curves as **scores**. A narrow peak or low entropy is
   not a calibrated probability or a 95% confidence interval. Estimate coverage
   of uncertainty intervals on validation data before assigning probability
   language. Report exact abstention reasons.

## 4. Data strategy and honest evaluation

The [current Penn manifest documentation](../datasets/penn_action_baseball/README.md)
reports 173 swing clips / 7,561 frames and 170 matched phase annotations. Its
published split is 113 train / 57 validation clips; athlete independence is
unverified. The annotated phases supply two coarse boundaries, not a full
baseball biomechanics ontology. AVI 30 FPS is playback metadata. Unknown
capture FPS means **frame error only**, never millisecond error or physical
velocity derived from that value.

### Penn joint-name and coordinate audit

The intended left/right convention is **anatomical**. The Penn authors'
[VATIC-ACTION annotator instructions](https://github.com/dreamdragon/vatic/blob/master/public/instructions.js)
explicitly define the sides relative to the person and reject screen-side
labeling. The [public Penn page](https://dreamdragon.github.io/PennAction/)
lists each pair left first: shoulder columns 2/3 through ankle columns 12/13
(one-based column numbers). OpenMMLab's official
[Penn joint definition](https://github.com/open-mmlab/mmhuman3d/blob/main/mmhuman3d/core/conventions/keypoints_mapping/penn_action.py)
and [raw MAT converter](https://github.com/open-mmlab/mmhuman3d/blob/main/mmhuman3d/data/data_converters/penn_action.py)
use those same names without a side permutation. These establish the published
contract; they do not independently certify every label in the archive.

The original [ICCV 2013 paper, section 4](https://dreamdragon.github.io/papers/iccv13_acteme.pdf)
reports three independent annotations per video combined with outlier rejection
and averaging. It does not provide an alternative left/right definition. The
README and both visualization scripts in the downloaded original archive were
also inspected. `visualize.m` and `CreatePointLightDisplay.m` display unlabeled
joint dots, so they cannot resolve a side-name discrepancy. The latter rounds
MAT coordinates and passes them directly into MATLAB's `sub2ind`, with clamps
at index 1. This supports an intended one-based visualization convention;
zero/one-origin sensitivity is still reported rather than silently changing
coordinates to improve the metric. The inspected archive SHA-256 is
`e3e41bd99deb7b3beb9785f78b209de272bb0fa60ff4432ffa88118907a797de`.

Actual unmirrored Penn swing caches reveal a substantial disagreement between
published bilateral names and the RTMPose assignments. A single fixed global
left/right permutation changes the measured localization error considerably.
This is a **semantic compatibility finding**, not a measured improvement in
pose inference and not proof that Penn uses screen-side labels. No clean
author erratum or raw-data conversion rule establishing an alternate order
was found. DeepHAR's author implementation uses a right-first internal Penn
topology, but it loads separately converted annotations; that implementation
alone cannot establish the semantics of the original MAT columns.

Therefore keep strict published-name results as the primary conditional
agreement report, retain the unchanged labels, and show the fixed global
permutation only as a separately named sensitivity analysis. Never select a
better permutation per frame or reinterpret lower error after relabeling as an
algorithmic gain. Distinguish a persistent bilateral-name mismatch from an
actual temporal identity switch. Anatomical localization accuracy needs an
independent review across clear views and tracked limb identities before this
semantic mismatch can be considered resolved. Mirrored inference is a separate
audit: reversing coordinates alone does not establish preservation of semantic
left/right names. The current Penn extraction uses unmirrored input.

### Splits and evaluation scope

The already inspected pilot and old holdout must be development/regression
data. Before a claim about new athletes, establish subject/session groups,
duplicate groups, and a fresh locked test set. Keep mirrors, crops, multiple
encodings, and repeated views of the same swing in one group. If identity cannot
be established, say “clip-disjoint; athlete independence unknown.” Never split
frames from a clip across training and evaluation. Hyperparameters, confidence
thresholds, and temporal label widths are chosen without test-set access.

Recommended evaluation contract:

| Quantity | Suitable truth / denominator | Required report |
| --- | --- | --- |
| Keypoint localization | Visible annotated joints; explicit mapping between Penn and model keypoint definitions | Pixel error and body-scale-normalized error/PCK; visible-joint denominator; missing-joint rate. |
| Identity and jitter | Human-verified joint identities or annotated trajectories | Swap counts with definitions; raw/refined paired localization; jitter as a diagnostic, since genuine fast motion is not noise. |
| Event timing | Independently reviewed event frame or uncertainty interval | Signed error, MAE, median, P90; interval-distance semantics; counts; accuracy at declared frame tolerances. |
| Misses and false events | All labeled applicable clips, including event-absent clips | Detection coverage, missed-event rate, false-positive rate on absent events, abstention reasons. Conditional error alone is insufficient. |
| Confidence | Validation/test predictions, including abstentions | Coverage versus accuracy/risk curve and interval coverage; no probability claims from an uncalibrated score. |
| Segmentation | Actual labels for the same segment ontology | Frame accuracy and segment overlap; do not compare six UI phases to Penn's three phases as if definitions matched. |
| Bat/ball trajectories | Manually labeled visible endpoints/ball centers, with occlusion and blur flags | Endpoint error, track coverage, endpoint swaps, false tracks; “not measured” until labels exist. |
| Robustness | Left/right mirrored pairs and grouped view/occlusion/resolution metadata | Prediction equivariance, per-group counts/errors, and real-camera tests; mirror tests alone cannot establish generalization. |
| Physical time and performance | Verified capture timing; actual runtime environment | Time error only when valid; wall time, peak memory, model/cache warm/cold status. No conversion from Penn playback FPS. |

A useful next annotation batch contains clear strides, low strides, no-stride
swings, toe taps, left/right batters, occluded feet, and uncertain/no visible
contact. Use the [existing independent foot-plant protocol](foot_plant_labeling.ko.md)
as a starting point. Include disagreement rather than forcing a precise frame.
Active learning should prioritize model disagreement, uncertain assignments,
and missing-view coverage. VLMs may suggest review candidates or draft labels;
their outputs remain unverified model annotations until human review and
adjudication. They are not used as live numerical measurement authorities.

[OpenBiomechanics](https://github.com/drivelineresearch/openbiomechanics) is a
relevant source of motion-capture priors, but its data/documentation use
CC BY-NC-SA with additional professional-sports/financial-firm exclusions;
code is separately licensed. It is not a freely redistributable synchronized
video/contact dataset for this repository. Penn raw images, MAT files, downloaded
weights, and private videos remain outside public commits unless their specific
redistribution rights are established.

## 5. What one camera can legitimately measure

Perspective projection maps multiple 3D configurations to the same image.
Temporal smoothness and learned body priors can reduce ambiguity but cannot
remove it in every swing. Camera position, camera movement, rolling shutter,
motion blur, unknown lens geometry, body scale, and out-of-plane motion all
matter. Knowing a player's height or a bat's nominal length alone does not
recover every point's depth or true 3D speed.

| Output | Meaning under ordinary monocular input | Eligibility |
| --- | --- | --- |
| Visible bat/foot image coordinates | Direct image evidence, with detector and blur uncertainty | Retain source frame, coordinate space, visibility, and provenance. |
| Image-plane joint angle, displacement, trajectory direction | Calculated **2D projection**, potentially view dependent | Name it as projected; require valid geometry and observations. |
| Pixel/frame or body-length/frame motion | Apparent image motion | Appropriate when capture FPS and metric scale are unknown; not km/h. |
| Metric 2D bat speed | Projected speed assuming a valid local scale, camera geometry, and verified timing | Show those assumptions; it is not automatically 3D barrel speed. |
| Attack angle | Image-plane bat-path direction unless a calibrated physical plane is known | A bat's line orientation is different from its velocity direction. A 2D view does not generally give the pitch-plane attack angle. |
| Hip–shoulder separation | Projected relationship of landmark lines | Do not label it true transverse 3D separation or compare against 3D norms without validation. |
| Weight transfer / center of pressure | Not observed from pose alone | Pelvis translation is a kinematic proxy, not foot loading, force, or mass distribution. |
| Kinematic sequence | Timing of estimated 2D signals, if available | Not verified pelvis/thorax/arm 3D segment angular velocities; keep the current unavailable status for that physical claim. |
| Monocular 3D/mesh output | Model estimate conditioned on training and geometric priors | Retain model provenance and validate against suitable 3D truth before numerical coaching use. |

Recent progress does not justify blanket dismissal or blanket trust of
monocular 3D. [OpenCap Monocular (2026)](https://utahmobl.github.io/OpenCap-monocular-project-page/)
combines WHAM estimates, biomechanical optimization, and simulation, and reports
validation for walking, squatting, and sit-to-stand. Those results are evidence
for those tasks and capture conditions, not baseball hitting. Its own guidance
identifies unvalidated activities and limitations. A comparable baseball claim
requires synchronized bat/body motion capture or another appropriate reference.

## 6. Execution priority and promotion gate

1. Freeze the legacy code revision, input hashes, preprocessing settings, and
   event definitions. Reproduce whichever historical artifacts the available
   videos/caches actually support; distinguish archived results from new runs.
2. Run the deterministic foundation and compact temporal head on identical
   feature/label contracts. Perform separate raw/refined pose and
   with/without-learned-head ablations. Report an oracle-keypoint experiment
   separately from estimated-pose end-to-end performance.
3. Obtain human labels for event absence, foot stabilization/contact, and
   physical contact intervals before claiming these measurements improve.
4. Compare RTMW whole-body and ViTPose on a small but locked pose annotation
   set. Then test a selected TAPIR/SAM endpoint path on bat labels. Add frozen
   video features only if a pose-only error analysis identifies missing visual
   context as a concrete bottleneck.
5. Benchmark the actual M4 CPU/available accelerator path and actual external
   CUDA environment. An upstream Colab notebook or suggested 3070 setup is not
   evidence that this session has access to that device. Pin versions and
   checkpoint hashes; measure memory and timing rather than promise throughput.
6. Promote only after a frozen, independently labeled evaluation shows a useful
   coverage–accuracy trade-off, no unacceptable increase in false events on
   absent cases, stable per-view results, and correctly constrained
   measurements. Until then, keep the new engine opt-in and the PR explicit
   about what was executed, what improved, and what remains unmeasured.

This architecture supports partial analysis without inventing missing evidence
and allows learned components to improve through measured experiments. Every
physical claim remains traceable to the observations and assumptions that can
actually support it.

## 7. Learned-head source-frame cadence limitation

The temporal features in [`learned.py`](../app/pipeline/accuracy/learned.py) use
**original source-frame units** for both context offsets and the maximum
derivative gap. The fixed context is `[-4, -2, 0, 2, 4]`, and a derivative is
masked when either neighboring source-frame gap exceeds `3`. These masks preserve
missing evidence but do not establish invariance to the sampling cadence.

For example, uniformly sampling a 120 FPS source at 30 analyzed frames per second
produces source IDs `0, 4, 8, ...`. Under the current contract, every velocity
feature is masked, and the context entries at offsets `-2` and `+2` are absent.
Other geometry can still be supplied to the head. The existing service can
produce this input through its downsampling path. The
[standalone offline CLI](../scripts/analyze_swing_accuracy.py)
preserves all decoded frames by default, but preserving frames alone does not
prove that a model trained on Penn's unknown capture cadence generalizes to a
different camera or swing speed.

Model results expose `median_source_frame_step`, `direct_velocity_joint_samples`,
`velocity_feature_coverage_all_joint_slots`, and `sampling_warnings`. A median
step above the derivative gap limit produces an explicit warning; no full
velocity-support claim should be made for that result. The diagnostics do not
change the feature math or fill gaps. Before adopting a different sampling
protocol, retrain or evaluate that protocol separately with the same source-frame
mapping and fixed independent annotations. Keep the learned component optional
and disabled by default until cadence and capture-domain generalization are
established.
