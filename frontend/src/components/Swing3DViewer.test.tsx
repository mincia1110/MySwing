import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, it, expect, vi, afterEach } from "vitest";
import type { Pose3DData } from "../types/coaching";
import { Swing3DViewer } from "./Swing3DViewer";

const data: Pose3DData = {
  schema_version: "myswing.pose3d.v1",
  status: "available",
  reason: null,
  backend: "pseudo_3d_kinematic",
  coordinate_space: "canonical_rhb_camera_centered",
  batting_direction: "right",
  fps: 20,
  joint_names: [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine",
    "thorax",
    "neck",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
  ],
  bones: [
    [0, 1],
    [1, 13],
    [13, 15],
    [0, 2],
    [2, 14],
    [14, 16],
    [0, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [4, 7],
    [7, 9],
    [9, 11],
    [4, 8],
    [8, 10],
    [10, 12],
  ],
  frames: [0, 4, 10].map((frame_index) => ({
    frame_index,
    timestamp_sec: frame_index / 20,
    joints: [
      [0, 0, 0, 1],
      [1, 0, 0, 1],
      [-1, 0, 0, 1],
      [0, -2, 0, 1],
      [0, -4, 0, 1],
      [0, -5, 0, 1],
      [0, -6, 0, 1],
      [1, -4, 0, 1],
      [-1, -4, 0, 1],
      [2, -3, 1, 1],
      [-2, -3, 1, 1],
      [frame_index / 4, -4, 2, 1],
      [0, -4, 2, 0.3],
      [1, 2, 1, 1],
      [-1, 2, 1, 1],
      [2, 4, 0, 1],
      [-2, 4, 0, 1],
    ],
  })),
  descriptors: {
    coverage_ratio: 0.91,
    caveats: ["monocular_depth_uncertain"],
    kinematic_sequence_hint: "pelvis_first",
    com_shift_direction: "toward_pitcher",
    pelvis_rotation_deg_range: null,
    shoulder_rotation_deg_range: null,
    peak_hip_shoulder_separation_deg: null,
    trunk_tilt_deg_median: null,
    head_stability_ratio: null,
  },
};
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Swing3DViewer", () => {
  it("shows localized empty states and supplied reasons", () => {
    const { rerender } = render(<Swing3DViewer pose3d={null} />);
    expect(screen.getByRole("status")).toHaveTextContent("표시할 수 없습니다");
    rerender(
      <Swing3DViewer
        language="en"
        pose3d={{
          ...data,
          status: "unavailable",
          reason: "insufficient_pose_coverage",
        }}
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      "insufficient_pose_coverage",
    );
    rerender(<Swing3DViewer language="en" pose3d={{ ...data, frames: [] }} />);
    expect(screen.getByText("3D motion unavailable")).toBeVisible();
    expect(screen.queryByRole("slider")).toBeNull();
  });

  it("projects the skeleton upright and changes projection when WebGL fails", () => {
    vi.stubGlobal("WebGL2RenderingContext", class {});
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(
      () => {
        throw Error("no GPU");
      },
    );
    const { container } = render(<Swing3DViewer pose3d={data} language="en" />);
    const circles = () => container.querySelectorAll("svg circle");
    expect(circles()).toHaveLength(17);
    expect(container.querySelectorAll("svg g:last-of-type line")).toHaveLength(
      16,
    );
    const views = new Set();
    for (const name of ["Side", "Front", "Top", "3/4"]) {
      const button = screen.getByRole("button", { name });
      fireEvent.click(button);
      expect(button).toHaveAttribute("aria-pressed", "true");
      views.add(container.querySelector("svg")?.innerHTML);
      if (name === "Side")
        expect(Number(circles()[6].getAttribute("cy"))).toBeLessThan(
          Number(circles()[0].getAttribute("cy")),
        );
    }
    expect(views.size).toBe(4);
  });

  it("translates descriptors and depth warning", () => {
    const { rerender } = render(<Swing3DViewer pose3d={data} />);
    for (const text of [
      /골반 먼저/,
      /투수 방향/,
      /분석 범위 · 91%/,
      /단일 카메라/,
    ])
      expect(screen.getByText(text)).toBeVisible();
    rerender(<Swing3DViewer pose3d={data} language="en" />);
    for (const text of [
      /Pelvis first/,
      /Toward pitcher/,
      /Coverage · 91%/,
      /Depth is estimated/,
      /pseudo_3d_kinematic/,
    ])
      expect(screen.getByText(text)).toBeVisible();
  });

  it("scrubs sparse source indices and pauses on nearest or exact external jumps", () => {
    vi.useFakeTimers();
    const onFrameChange = vi.fn();
    const props = { pose3d: data, onFrameChange };
    const { rerender } = render(<Swing3DViewer {...props} />);
    fireEvent.change(screen.getByRole("slider"), { target: { value: "1" } });
    expect(screen.getByText("프레임 4 · 0.200 s")).toBeVisible();
    expect(onFrameChange).toHaveBeenCalledWith(4);
    fireEvent.click(screen.getByText("재생"));
    rerender(<Swing3DViewer {...props} selectedFrameIndex={0} />);
    act(() => vi.advanceTimersByTime(1000));
    expect(screen.getByText("프레임 0 · 0.000 s")).toBeVisible();
    expect(screen.getByText("재생")).toBeVisible();
    rerender(<Swing3DViewer {...props} selectedFrameIndex={8} />);
    expect(screen.getByRole("slider")).toHaveValue("2");
    expect(onFrameChange).toHaveBeenCalledTimes(1);
  });

  it("plays at the chosen rate, pauses, finishes and restarts", () => {
    vi.useFakeTimers();
    const onFrameChange = vi.fn();
    render(
      <Swing3DViewer
        pose3d={data}
        language="en"
        onFrameChange={onFrameChange}
      />,
    );
    fireEvent.change(screen.getByRole("combobox"), {
      target: { value: "0.5" },
    });
    fireEvent.click(screen.getByText("Play"));
    act(() => vi.advanceTimersByTime(399));
    expect(onFrameChange).not.toHaveBeenCalled();
    act(() => vi.advanceTimersByTime(1));
    fireEvent.click(screen.getByText("Pause"));
    act(() => vi.advanceTimersByTime(1000));
    expect(onFrameChange.mock.calls).toEqual([[4]]);
    fireEvent.click(screen.getByText("Play"));
    act(() => vi.advanceTimersByTime(600));
    expect(onFrameChange).toHaveBeenLastCalledWith(10);
    fireEvent.click(screen.getByText("Play"));
    expect(onFrameChange).toHaveBeenLastCalledWith(0);
  });
});
