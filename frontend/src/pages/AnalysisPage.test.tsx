import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useNavigate } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  getAnalysisReport,
  getUserTrends,
  regenerateCoaching,
} from "../api/analysis";
import { I18nProvider, useTranslation } from "../i18n";
import { AnalysisPage } from "./AnalysisPage";
import type { AnalysisReportProps } from "../components/AnalysisReport";
import type { CoachingReportData } from "../types/coaching";
import type { AnalysisReportResponse } from "../types/analysis";

vi.mock("../api/analysis", () => ({
  getAnalysisReport: vi.fn(),
  regenerateCoaching: vi.fn(),
  getUserTrends: vi.fn(),
}));

vi.mock("../components/AnalysisStatusPolling", () => ({
  AnalysisStatusPolling: ({
    analysisId,
    onCompleted,
  }: {
    analysisId: string;
    onCompleted: (status: unknown) => void;
  }) => {
    setTimeout(
      () => onCompleted({ analysis_id: analysisId, status: "completed" }),
      0,
    );
    return <div data-testid="mock-analysis-polling" />;
  },
}));

vi.mock("../components/AnalysisReport", async () => {
  const { CoachingReportCard } =
    await import("../components/CoachingReportCard");
  return {
    AnalysisReport: ({
      report,
      trendData,
      onRegenerateCoaching,
      isRegenerating,
      regenerateError,
    }: AnalysisReportProps) => {
      const { language } = useTranslation();
      return (
        <div
          data-testid="analysis-report"
          data-analysis-id={report.analysis_id}
          data-has-trends={trendData ? "true" : "false"}
        >
          <CoachingReportCard
            coaching={report.coaching}
            language={language}
            onRegenerate={onRegenerateCoaching}
            isRegenerating={isRegenerating}
            regenerateError={regenerateError}
          />
        </div>
      );
    },
  };
});

const report: AnalysisReportResponse = {
  analysis_id: "abc",
  user_id: "user-1",
  created_at: "2025-01-01T00:00:00Z",
  status: "completed",
  video_metadata: {},
  quality_check: {},
  analysis_metadata: {},
  swing_phases: [],
  biomechanics: null,
  metric_evaluations: [],
  improvements: [],
  drill_recommendations: [],
  overlay_video_url: null,
  trend_data: null,
};

function AnalysisRoutes() {
  const navigate = useNavigate();
  return (
    <>
      <button type="button" onClick={() => navigate("/analyses/def")}>
        open def
      </button>
      <Routes>
        <Route path="/analyses/:analysisId" element={<AnalysisPage />} />
      </Routes>
    </>
  );
}

function LanguageControl() {
  const { setLanguage } = useTranslation();
  return (
    <button type="button" onClick={() => setLanguage("en")}>
      switch to English
    </button>
  );
}

describe("AnalysisPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the report when trend fetch fails", async () => {
    vi.mocked(getAnalysisReport).mockResolvedValue(report);
    vi.mocked(getUserTrends).mockRejectedValue(new Error("trend unavailable"));

    render(
      <MemoryRouter initialEntries={["/analyses/abc"]}>
        <Routes>
          <Route path="/analyses/:analysisId" element={<AnalysisPage />} />
        </Routes>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByTestId("analysis-report")).toHaveAttribute(
        "data-analysis-id",
        "abc",
      );
    });

    expect(screen.getByTestId("analysis-report")).toHaveAttribute(
      "data-has-trends",
      "false",
    );
    expect(screen.queryByTestId("analysis-page-error")).not.toBeInTheDocument();
  });

  it("ignores a report response from the previous route", async () => {
    let resolveOldReport: (value: AnalysisReportResponse) => void = () =>
      undefined;
    vi.mocked(getAnalysisReport).mockImplementation((analysisId) => {
      if (analysisId === "abc") {
        return new Promise((resolve) => {
          resolveOldReport = resolve;
        });
      }
      return Promise.resolve({ ...report, analysis_id: analysisId });
    });
    vi.mocked(getUserTrends).mockResolvedValue({
      metrics_history: {},
      total_recordings: 0,
    });
    const user = userEvent.setup();

    render(
      <MemoryRouter initialEntries={["/analyses/abc"]}>
        <AnalysisRoutes />
      </MemoryRouter>,
    );

    await waitFor(() =>
      expect(getAnalysisReport).toHaveBeenCalledWith("abc", "ko"),
    );
    await user.click(screen.getByRole("button", { name: "open def" }));
    await waitFor(() => {
      expect(screen.getByTestId("analysis-report")).toHaveAttribute(
        "data-analysis-id",
        "def",
      );
    });

    await act(async () => {
      resolveOldReport(report);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(screen.getByTestId("analysis-report")).toHaveAttribute(
      "data-analysis-id",
      "def",
    );
  });

  it("reloads a completed report when the locale changes", async () => {
    const languageStore = new Map<string, string>([["myswing.language", "ko"]]);
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        getItem: (key: string) => languageStore.get(key) ?? null,
        setItem: (key: string, value: string) => languageStore.set(key, value),
      },
    });
    vi.mocked(getAnalysisReport).mockResolvedValue(report);
    vi.mocked(getUserTrends).mockResolvedValue({
      metrics_history: {},
      total_recordings: 0,
    });
    const user = userEvent.setup();

    render(
      <I18nProvider>
        <MemoryRouter initialEntries={["/analyses/abc"]}>
          <LanguageControl />
          <Routes>
            <Route path="/analyses/:analysisId" element={<AnalysisPage />} />
          </Routes>
        </MemoryRouter>
      </I18nProvider>,
    );

    await waitFor(() =>
      expect(getAnalysisReport).toHaveBeenCalledWith("abc", "ko"),
    );
    await user.click(screen.getByRole("button", { name: "switch to English" }));
    await waitFor(() =>
      expect(getAnalysisReport).toHaveBeenCalledWith("abc", "en"),
    );
  });
});

const generated: CoachingReportData = {
  schema_version: "myswing.coaching.v1",
  status: "available",
  language: "ko",
  reason: null,
  provider_model: null,
  input_mode: null,
  generated_at: null,
  available_languages: ["ko"],
  summary: "New coaching",
  priorities: [],
  strengths: [],
  drills: [],
  limitations: [],
  abstained_topics: [],
};

it("updates only coaching and preserves the last report on retry errors", async () => {
  const user = userEvent.setup();
  vi.mocked(getAnalysisReport).mockResolvedValue({
    ...report,
    coaching: {
      ...generated,
      status: "unavailable",
      reason: "language_not_generated",
    },
  });
  vi.mocked(regenerateCoaching)
    .mockResolvedValueOnce(generated)
    .mockResolvedValueOnce({
      ...generated,
      status: "unavailable",
      reason: "llm_timeout",
    })
    .mockRejectedValueOnce(new Error("network"));
  render(
    <MemoryRouter initialEntries={["/analyses/abc"]}>
      <AnalysisRoutes />
    </MemoryRouter>,
  );
  await user.click(await screen.findByText("코칭 생성"));
  expect(regenerateCoaching).toHaveBeenCalledWith("abc", {
    language: "ko",
    force: false,
  });
  expect(await screen.findByText("New coaching")).toBeVisible();
  await user.click(screen.getByText("코칭 다시 생성"));
  expect(regenerateCoaching).toHaveBeenLastCalledWith("abc", {
    language: "ko",
    force: true,
  });
  expect(await screen.findByRole("alert")).toHaveTextContent("시간이 초과");
  expect(screen.getByText("New coaching")).toBeVisible();
  await user.click(screen.getByText("코칭 다시 생성"));
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "코칭을 생성하지 못했습니다",
  );
  expect(screen.getByText("New coaching")).toBeVisible();
  expect(screen.getByText("코칭 다시 생성")).toBeEnabled();
});

afterEach(() => vi.unstubAllGlobals());

it.each(["route", "language"])(
  "ignores stale coaching after a %s change",
  async (change) => {
    const user = userEvent.setup();
    let finish!: (result: CoachingReportData) => void;
    vi.mocked(regenerateCoaching).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
    vi.mocked(getAnalysisReport).mockImplementation(async (id) => ({
      ...report,
      analysis_id: id,
    }));
    vi.stubGlobal("localStorage", { getItem: () => "ko", setItem: vi.fn() });
    render(
      <I18nProvider>
        <MemoryRouter initialEntries={["/analyses/abc"]}>
          <LanguageControl />
          <AnalysisRoutes />
        </MemoryRouter>
      </I18nProvider>,
    );
    await user.click(await screen.findByText("코칭 생성"));
    expect(screen.getByText("코칭 생성 중…")).toBeDisabled();
    await user.click(
      screen.getByText(change === "route" ? "open def" : "switch to English"),
    );
    expect(
      await screen.findByText(
        change === "route" ? "코칭 생성" : "Generate coaching",
      ),
    ).toBeEnabled();
    await act(async () => finish(generated));
    expect(screen.queryByText("New coaching")).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  },
);
