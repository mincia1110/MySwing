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
  const events = { ...analysis.events, ...analysis.learned_phase_analysis?.events };
  return (
    <section className="analysis-report__section" data-testid="accuracy-events">
      <h3>{ko ? "실험적 동작 근거" : "Experimental motion evidence"}</h3>
      <p>{ko
        ? "이벤트를 각각 추정한 결과입니다. 발의 안정화가 착지를, 학습된 경계가 실제 접촉을 확인해 주는 것은 아닙니다."
        : "Events are estimated separately. Ankle settling does not confirm ground contact; a learned boundary does not confirm bat–ball contact."}</p>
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
