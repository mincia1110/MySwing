import { render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it } from "vitest";
import { AccuracyEvents } from "./AccuracyEvents";
import { I18nProvider } from "../i18n";

const originalLocalStorage = Object.getOwnPropertyDescriptor(
  window,
  "localStorage",
);

function renderInLanguage(component: ReactNode, language: "ko" | "en" = "ko") {
  let storedLanguage = language;
  Object.defineProperty(window, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) =>
        key === "myswing.language" ? storedLanguage : null,
      setItem: (key: string, value: string) => {
        if (key === "myswing.language") storedLanguage = value as "ko" | "en";
      },
    },
  });
  return render(<I18nProvider>{component}</I18nProvider>);
}

afterEach(() => {
  if (originalLocalStorage) {
    Object.defineProperty(window, "localStorage", originalLocalStorage);
  }
});

describe("AccuracyEvents", () => {
  it("leaves legacy reports without an experimental panel", () => {
    renderInLanguage(<AccuracyEvents />);
    expect(screen.queryByTestId("accuracy-events")).toBeNull();
  });

  it("shows frame zero as a candidate and keeps contact unavailable", () => {
    renderInLanguage(<AccuracyEvents analysis={{ status: "completed", events: {
      peak_hand_speed: { status: "estimated", source_frame: 0, score: .98 },
      contact: { status: "unavailable", source_frame: null },
    } }} />, "ko");
    const panel = screen.getByTestId("accuracy-events");
    expect(panel.textContent).toContain("후보 프레임 0");
    expect(panel.textContent).toContain("판단할 근거 부족");
    expect(panel.textContent).not.toContain("98%");
    expect(panel.textContent).not.toContain("0.98");
  });

  it("shows the same selected source window and withholds ambiguous learned results", () => {
    renderInLanguage(<AccuracyEvents analysis={{
      status: "completed", events: {},
      analysis_scope: {
        status: "isolated_window_unconfirmed", isolation_applied: true,
        learned_eligible: false, source_frame_start: 40, source_frame_end: 92,
      },
      learned_phase_analysis: {
        status: "unavailable", reason_code: "single_swing_scope_unconfirmed",
        events: { contact_boundary: { status: "estimated", source_frame: 199 } },
      },
    }} />, "en");
    expect(screen.getByTestId("accuracy-scope").textContent).toContain("40–92");
    expect(screen.getByTestId("accuracy-learned-unavailable").textContent)
      .toContain("withheld");
    expect(screen.getByTestId("accuracy-events").textContent).not.toContain("199");
  });

  it("does not render arbitrary model failure strings", () => {
    renderInLanguage(<AccuracyEvents analysis={{
      status: "completed", events: {}, reason: "/private/model.npz",
      learned_phase_analysis: {
        status: "unavailable", reason_code: "temporal_model_unavailable",
      },
    }} />, "ko");
    const text = screen.getByTestId("accuracy-events").textContent;
    expect(text).toContain("사용할 수 없습니다");
    expect(text).not.toContain("/private/");
  });

  it("explains why one isolated motion candidate is not a complete learned swing", () => {
    renderInLanguage(<AccuracyEvents analysis={{
      status: "completed", events: {},
      analysis_scope: {
        status: "isolated_single_candidate", isolation_applied: true,
        learned_eligible: false, source_frame_start: 0, source_frame_end: 11,
      },
      learned_phase_analysis: {
        status: "unavailable", reason_code: "complete_swing_scope_unconfirmed",
      },
    }} />, "en");
    expect(screen.getByTestId("accuracy-scope").textContent).toContain("0–11");
    expect(screen.getByTestId("accuracy-learned-unavailable").textContent)
      .toContain("complete swing");
  });

  it("accepts nullable fields serialized by the public Pydantic response model", () => {
    renderInLanguage(<AccuracyEvents analysis={{
      schema_version: "myswing.accuracy.public.v1",
      status: "completed",
      mode: "shadow",
      engine_version: "0.1.0",
      reason_code: null,
      events: {
        peak_hand_speed: {
          status: "estimated",
          source_frame: 12,
          score: 0.75,
          score_kind: "uncalibrated_evidence",
          reason_code: null,
          timestamp_seconds: null,
          timestamp_verified: false,
          temporal_support: null,
        },
      },
      analysis_scope: null,
      learned_phase_analysis: null,
    }} />, "en");
    expect(screen.getByTestId("accuracy-events").textContent)
      .toContain("Candidate frame 12");
  });
});
