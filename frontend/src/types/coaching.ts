export interface Pose3DFrame {
  frame_index: number;
  timestamp_sec: number | null;
  joints: [number, number, number, number][];
}

export interface Pose3DDescriptors {
  pelvis_rotation_deg_range: number | null;
  shoulder_rotation_deg_range: number | null;
  peak_hip_shoulder_separation_deg: number | null;
  kinematic_sequence_hint:
    | "pelvis_first"
    | "simultaneous"
    | "upper_first"
    | "unclear";
  trunk_tilt_deg_median: number | null;
  com_shift_direction:
    | "toward_pitcher"
    | "neutral"
    | "away_from_pitcher"
    | "unclear";
  head_stability_ratio: number | null;
  coverage_ratio: number;
  caveats: string[];
}

export interface Pose3DData {
  schema_version: "myswing.pose3d.v1";
  status: "available" | "unavailable";
  reason: string | null;
  backend: string | null;
  coordinate_space: string;
  batting_direction: "left" | "right" | null;
  fps: number | null;
  joint_names: string[];
  bones: [number, number][];
  frames: Pose3DFrame[];
  descriptors: Pose3DDescriptors | null;
}

export interface KeyframeItem {
  keyframe_id: string;
  label: string;
  frame_index: number;
  timestamp_sec: number | null;
  image_url: string | null;
}

export interface KeyframesData {
  status: "available" | "unavailable";
  reason: string | null;
  items: KeyframeItem[];
}

export interface CoachingObservation {
  title: string;
  detail: string;
  evidence_frames: number[];
  confidence: "high" | "medium" | "low";
}

export interface CoachingPriority {
  rank: number;
  title: string;
  observation: string;
  why_it_matters: string;
  cue: string;
  evidence_frames: number[];
  confidence: "high" | "medium" | "low";
}

export interface CoachingDrill {
  name: string;
  target_priority: string;
  instructions: string;
  reps_or_focus: string;
}

export interface CoachingReportData {
  schema_version: "myswing.coaching.v1";
  status: "available" | "unavailable";
  language: "ko" | "en";
  reason: string | null;
  provider_model: string | null;
  input_mode: "multimodal" | "text_only" | null;
  generated_at: string | null;
  available_languages: string[];
  summary: string | null;
  strengths: CoachingObservation[];
  priorities: CoachingPriority[];
  drills: CoachingDrill[];
  limitations: string[];
  abstained_topics: string[];
}
