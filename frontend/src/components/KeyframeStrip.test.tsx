import { fireEvent, render, screen } from "@testing-library/react";
import { it, expect, vi } from "vitest";
import { KeyframeStrip } from "./KeyframeStrip";

const item = {
  keyframe_id: "start",
  frame_index: 0,
  label: "Start",
  timestamp_sec: 0,
  image_url: "/start.jpg",
};

it("selects source frame zero, shows time and recovers from an expired image", () => {
  const onSelectFrame = vi.fn();
  render(
    <KeyframeStrip
      keyframes={{ status: "available", reason: null, items: [item] }}
      onSelectFrame={onSelectFrame}
    />,
  );
  const button = screen.getByRole("button", { name: /Start #0 · 0.000 s/ });
  fireEvent.click(button);
  expect(button).toHaveAttribute("aria-pressed", "true");
  expect(onSelectFrame).toHaveBeenCalledWith(0);
  fireEvent.error(screen.getByRole("presentation"));
  expect(screen.queryByRole("presentation")).toBeNull();
  expect(button).toHaveTextContent("#0");
});

it("handles unavailable strips and missing URLs", () => {
  const { rerender } = render(<KeyframeStrip keyframes={null} />);
  expect(screen.getByText(/주요 장면이 없습니다/)).toBeVisible();
  rerender(
    <KeyframeStrip
      keyframes={{ status: "unavailable", reason: null, items: [item] }}
    />,
  );
  expect(screen.queryByRole("button")).toBeNull();
  rerender(
    <KeyframeStrip
      keyframes={{
        status: "available",
        reason: null,
        items: [{ ...item, label: "impact_proxy", image_url: null }],
      }}
      selectedFrameIndex={0}
    />,
  );
  expect(screen.queryByRole("presentation")).toBeNull();
  expect(screen.getByText("추정 임팩트")).toBeVisible();
  expect(screen.getByRole("button")).toHaveAttribute("aria-pressed", "true");
});
