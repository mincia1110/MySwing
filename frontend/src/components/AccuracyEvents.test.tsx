import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AccuracyEvents } from "./AccuracyEvents";
import { I18nProvider } from "../i18n";

describe("AccuracyEvents", () => {
  it("leaves legacy reports without an experimental panel", () => {
    render(<I18nProvider><AccuracyEvents /></I18nProvider>);
    expect(screen.queryByTestId("accuracy-events")).toBeNull();
  });

  it("shows frame zero as a candidate and keeps contact unavailable", () => {
    render(<I18nProvider><AccuracyEvents analysis={{ status: "completed", events: {
      peak_hand_speed: { status: "estimated", source_frame: 0, score: .98 },
      contact: { status: "unavailable", source_frame: null },
    } }} /></I18nProvider>);
    const panel = screen.getByTestId("accuracy-events");
    expect(panel.textContent).toMatch(/(?:Candidate frame|후보 프레임) 0/);
    expect(panel.textContent).toMatch(/Insufficient evidence|판단할 근거 부족/);
    expect(panel.textContent).not.toContain("98%");
    expect(panel.textContent).not.toContain("0.98");
  });

  it("shows the same selected source window and withholds ambiguous learned results", () => {
    render(<I18nProvider><AccuracyEvents analysis={{
      status: "completed", events: {},
      analysis_scope: {
        status: "isolated_window_unconfirmed", isolation_applied: true,
        learned_eligible: false, source_frame_start: 40, source_frame_end: 92,
      },
      learned_phase_analysis: {
        status: "unavailable", reason_code: "single_swing_scope_unconfirmed",
        events: { contact_boundary: { status: "estimated", source_frame: 199 } },
      },
    }} /></I18nProvider>);
    expect(screen.getByTestId("accuracy-scope").textContent).toContain("40–92");
    expect(screen.getByTestId("accuracy-learned-unavailable").textContent)
      .toMatch(/보류|withheld/);
    expect(screen.getByTestId("accuracy-events").textContent).not.toContain("199");
  });

  it("does not render arbitrary model failure strings", () => {
    render(<I18nProvider><AccuracyEvents analysis={{
      status: "completed", events: {}, reason: "/private/model.npz",
      learned_phase_analysis: {
        status: "unavailable", reason_code: "temporal_model_unavailable",
      },
    }} /></I18nProvider>);
    const text = screen.getByTestId("accuracy-events").textContent;
    expect(text).toMatch(/사용할 수 없습니다|unavailable/);
    expect(text).not.toContain("/private/");
  });

  it("explains why one isolated motion candidate is not a complete learned swing", () => {
    render(<I18nProvider><AccuracyEvents analysis={{
      status: "completed", events: {},
      analysis_scope: {
        status: "isolated_single_candidate", isolation_applied: true,
        learned_eligible: false, source_frame_start: 0, source_frame_end: 11,
      },
      learned_phase_analysis: {
        status: "unavailable", reason_code: "complete_swing_scope_unconfirmed",
      },
    }} /></I18nProvider>);
    expect(screen.getByTestId("accuracy-scope").textContent).toContain("0–11");
    expect(screen.getByTestId("accuracy-learned-unavailable").textContent)
      .toMatch(/완전한 스윙|complete swing/);
  });
});
