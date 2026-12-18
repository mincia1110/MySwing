import { fireEvent, render, screen } from "@testing-library/react";
import { it, expect, vi } from "vitest";
import type { CoachingReportData } from "../types/coaching";
import { CoachingReportCard } from "./CoachingReportCard";

const coaching: CoachingReportData = {
  schema_version: "myswing.coaching.v1",
  status: "available",
  language: "en",
  reason: null,
  provider_model: "Coach model",
  input_mode: "multimodal",
  generated_at: null,
  available_languages: ["en"],
  summary: "A balanced swing",
  priorities: [
    {
      rank: 1,
      title: "Stay level",
      observation: "Your head rises.",
      why_it_matters: "Track the pitch.",
      cue: "Eyes level",
      confidence: "high",
      evidence_frames: [15],
    },
  ],
  strengths: [
    {
      title: "Stable base",
      detail: "Your feet stay planted.",
      confidence: "medium",
      evidence_frames: [0],
    },
  ],
  drills: [
    {
      name: "Tee drill",
      target_priority: "Balance",
      instructions: "Use a low tee.",
      reps_or_focus: "5 reps",
    },
  ],
  limitations: ["Single view"],
  abstained_topics: ["Bat speed"],
};

it("shows coaching, confidence, drills and limitations with working evidence and regeneration", () => {
  const onSelectFrame = vi.fn(),
    onRegenerate = vi.fn();
  render(
    <CoachingReportCard
      coaching={coaching}
      language="en"
      onSelectFrame={onSelectFrame}
      onRegenerate={onRegenerate}
    />,
  );
  for (const text of [
    /A balanced swing/,
    /Coach model/,
    /Images and text/,
    /Your head rises/,
    /Track the pitch/,
    /Eyes level/,
    /High confidence/,
    /Medium confidence/,
    /Stable base/,
    /Tee drill/,
    /Balance/,
    /Use a low tee/,
    /5 reps/,
    /Single view/,
    /Bat speed/,
  ])
    expect(screen.getByText(text)).toBeVisible();
  fireEvent.click(screen.getByText("#15"));
  fireEvent.click(screen.getByText("#0"));
  expect(onSelectFrame.mock.calls).toEqual([[15], [0]]);
  fireEvent.click(screen.getByText("Regenerate coaching"));
  expect(onRegenerate).toHaveBeenCalledWith({ language: "en", force: true });
});

it.each([
  ["language_not_generated", /한국어 코칭/, false],
  ["llm_not_configured", /설정되지/, true],
  ["llm_timeout", /초과/, true],
  ["llm_error", /오류/, true],
] as const)(
  "explains %s and sends the right retry mode",
  (reason, message, force) => {
    const onRegenerate = vi.fn();
    render(
      <CoachingReportCard
        language="ko"
        coaching={{ ...coaching, status: "unavailable", reason }}
        onRegenerate={onRegenerate}
      />,
    );
    expect(screen.getByText(message)).toBeVisible();
    fireEvent.click(screen.getByRole("button"));
    expect(onRegenerate).toHaveBeenCalledWith({ language: "ko", force });
  },
);

it("keeps an empty report accessible while generating or after an error", () => {
  render(
    <CoachingReportCard
      language="en"
      coaching={null}
      isRegenerating
      regenerateError="Retry later"
      onRegenerate={vi.fn()}
    />,
  );
  expect(screen.getByRole("button")).toBeDisabled();
  expect(screen.getByRole("alert")).toHaveTextContent("Retry later");
  expect(screen.getByText(/No coaching report/)).toBeVisible();
});
