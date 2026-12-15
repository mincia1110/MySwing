import type { AccuracyAnalysis } from "../types/analysis";
import { useTranslation } from "../i18n";

const labels: Record<string, [string, string]> = {
  body_motion_onset: ["몸통 이동 시작 후보", "Body motion onset candidate"],
  foot_motion_onset: ["발 이동 시작 후보", "Foot motion onset candidate"],
  foot_plant_candidate: ["발 안정화 후보", "Ankle settling candidate"],
  hand_motion_onset: ["손 이동 시작 후보", "Hand motion onset candidate"],
  peak_hand_speed: ["영상상 손 이동 속도 정점", "Peak projected hand speed"],
  bat_speed_peak: ["영상 속 배트선 후보의 속도 정점", "Peak projected bat-line candidate speed"],
  motion_end: ["동작 종료 후보", "Motion end candidate"],
  contact: ["배트와 공의 접촉 확인", "Confirmed bat–ball contact"],
  backswing_end: ["학습된 백스윙 경계", "Learned backswing boundary"],
  contact_boundary: ["학습된 후반 스윙 경계", "Learned late-swing boundary"],
};

export function AccuracyEvents({ analysis }: { analysis?: AccuracyAnalysis | null }) {
  const { language } = useTranslation();
  if (!analysis) return null;
  const ko = language === "ko";
  const scope = analysis.analysis_scope;
  const learned = analysis.learned_phase_analysis;
  const events = {
    ...analysis.events,
    ...(learned?.status === "completed" ? learned.events : {}),
  };
  return (
    <section className="analysis-report__section" data-testid="accuracy-events">
      <h3>{ko ? "실험적 동작 근거" : "Experimental motion evidence"}</h3>
      <p>{ko
        ? "이벤트를 각각 추정한 결과입니다. 발의 안정화가 착지를, 학습된 경계가 실제 접촉을 확인해 주는 것은 아닙니다."
        : "Events are estimated separately. Ankle settling does not confirm ground contact; a learned boundary does not confirm bat–ball contact."}</p>
      {scope?.isolation_applied && typeof scope.source_frame_start === "number"
        && typeof scope.source_frame_end === "number" && <p data-testid="accuracy-scope">
          {ko ? "기존 리포트와 같은 스윙 구간: 원본 프레임 " : "Same swing window as the existing report: source frames "}
          {scope.source_frame_start}–{scope.source_frame_end}
        </p>}
      {scope?.status === "full_clip_unconfirmed" && <p>
        {ko ? "단일 스윙 범위가 확인되지 않았습니다. 독립 동작 후보는 전체 영상 기준입니다."
          : "A single swing window is unconfirmed. Independent motion candidates refer to the full clip."}
      </p>}
      {learned?.status === "unavailable" && <p data-testid="accuracy-learned-unavailable">
        {learned.reason_code === "complete_swing_scope_unconfirmed"
          ? ko ? "선택 구간이 완전한 스윙을 포함하는지 확인되지 않아 학습된 경계 추정을 보류했습니다."
            : "Learned boundaries are withheld because the selected window is not verified to contain a complete swing."
          : learned.reason_code === "single_swing_scope_unconfirmed"
          ? ko ? "단일 스윙 구간을 확인하지 못해 학습된 경계 추정을 보류했습니다."
            : "Learned boundaries are withheld because a single swing window could not be established."
          : ko ? "학습된 단계 경계 분석을 사용할 수 없습니다."
            : "Learned phase boundary analysis is unavailable."}
      </p>}
      {analysis.status === "unavailable" ? <p>{ko ? "추가 분석을 사용할 수 없습니다." : "Additional analysis is unavailable."}</p> : (
        <table>
          <caption>{ko ? "원본 프레임 번호는 0부터 시작합니다." : "Original source frames are numbered from zero."}</caption>
          <thead><tr><th>{ko ? "이벤트" : "Event"}</th><th>{ko ? "결과" : "Result"}</th></tr></thead>
          <tbody>{Object.entries(events).map(([name, event]) => (
            <tr key={name}>
              <th scope="row">{labels[name]?.[ko ? 0 : 1] ?? name}</th>
              <td>{event.status === "estimated" && typeof event.source_frame === "number"
                ? `${ko ? "후보 프레임" : "Candidate frame"} ${event.source_frame}`
                : ko ? "판단할 근거 부족" : "Insufficient evidence"}</td>
            </tr>
          ))}</tbody>
        </table>
      )}
    </section>
  );
}
