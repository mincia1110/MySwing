import {
  coachingUnavailableMessage,
  coachingLabels,
  type Language,
} from "../i18n";
import type { CoachingReportData } from "../types/coaching";
import "./CoachingReportCard.css";

export interface CoachingReportCardProps {
  coaching: CoachingReportData | null | undefined;
  language: Language;
  isRegenerating?: boolean;
  regenerateError?: string | null;
  onRegenerate?: (options: { language: Language; force: boolean }) => void;
  onSelectFrame?: (frameIndex: number) => void;
}

export function CoachingReportCard({
  coaching,
  language,
  isRegenerating,
  regenerateError,
  onRegenerate,
  onSelectFrame,
}: CoachingReportCardProps) {
  const text = coachingLabels[language];
  const data = coaching?.status === "available" ? coaching : null;
  const reason = coaching?.reason;
  const message = coachingUnavailableMessage(language, reason);
  const action = data
    ? text.regenerate
    : !coaching || reason === "language_not_generated"
      ? text.generate
      : text.retry;
  function evidence(frames: number[]) {
    return [...new Set(frames)].map((index) => (
      <button
        type="button"
        key={index}
        disabled={!onSelectFrame}
        onClick={() => onSelectFrame?.(index)}
      >
        #{index}
      </button>
    ));
  }
  return (
    <section
      className="coaching"
      aria-label={text.title}
      aria-busy={!!isRegenerating}
    >
      <header>
        <h3>{text.title}</h3>
        {data?.provider_model && <small>{data.provider_model}</small>}
        {data?.input_mode && <small>{text[data.input_mode]}</small>}
        {onRegenerate && (
          <button
            type="button"
            disabled={isRegenerating}
            onClick={() =>
              onRegenerate({
                language,
                force: reason !== "language_not_generated",
              })
            }
          >
            {isRegenerating ? text.busy : action}
          </button>
        )}
      </header>
      {regenerateError && <p role="alert">{regenerateError}</p>}
      {!data ? (
        <p>{message}</p>
      ) : (
        <>
          {data.summary && <p className="coaching__summary">{data.summary}</p>}
          {data.priorities.length > 0 && (
            <>
              <h4>{text.priorities}</h4>
              <div className="coaching__grid">
                {[...data.priorities]
                  .sort((a, b) => a.rank - b.rank)
                  .slice(0, 2)
                  .map((p) => (
                    <article className="coaching__priority" key={p.rank}>
                      <h5>
                        <span>{p.rank}</span>
                        {p.title}
                      </h5>
                      <p>{p.observation}</p>
                      <p>
                        <strong>{text.why}</strong> · {p.why_it_matters}
                      </p>
                      <p className="coaching__cue">
                        <strong>{text.cue}</strong> · {p.cue}
                      </p>
                      <footer>
                        <small>{text[p.confidence]}</small>
                        {evidence(p.evidence_frames)}
                      </footer>
                    </article>
                  ))}
              </div>
            </>
          )}
          {data.strengths.length > 0 && (
            <>
              <h4>{text.strengths}</h4>
              <div className="coaching__grid">
                {data.strengths.map((s, i) => (
                  <article key={i}>
                    <h5>{s.title}</h5>
                    <p>{s.detail}</p>
                    <footer>
                      <small>{text[s.confidence]}</small>
                      {evidence(s.evidence_frames)}
                    </footer>
                  </article>
                ))}
              </div>
            </>
          )}
          {data.drills.length > 0 && (
            <>
              <h4>{text.drills}</h4>
              <div className="coaching__grid">
                {data.drills.map((d, i) => (
                  <article key={i}>
                    <h5>{d.name}</h5>
                    <p>
                      <strong>{text.target}</strong> · {d.target_priority}
                    </p>
                    <p>{d.instructions}</p>
                    <p>
                      <strong>{text.focus}</strong> · {d.reps_or_focus}
                    </p>
                  </article>
                ))}
              </div>
            </>
          )}
          {(data.limitations.length > 0 ||
            data.abstained_topics.length > 0) && (
            <aside>
              {data.limitations.length > 0 && (
                <p>
                  <strong>{text.limits}</strong> ·{" "}
                  {data.limitations.join(" · ")}
                </p>
              )}
              {data.abstained_topics.length > 0 && (
                <p>
                  <strong>{text.abstained}</strong> ·{" "}
                  {data.abstained_topics.join(" · ")}
                </p>
              )}
            </aside>
          )}
        </>
      )}
    </section>
  );
}
