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
});
