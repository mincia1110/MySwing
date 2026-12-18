import { useState } from "react";
import { useTranslation } from "../i18n";
import type { KeyframesData } from "../types/coaching";
import "./KeyframeStrip.css";

interface Props {
  keyframes: KeyframesData | null | undefined;
  selectedFrameIndex?: number | null;
  onSelectFrame?: (frameIndex: number) => void;
}

function Thumbnail({ url, index }: { url: string | null; index: number }) {
  const [failed, setFailed] = useState(false);
  return url && !failed ? (
    <img src={url} alt="" loading="lazy" onError={() => setFailed(true)} />
  ) : (
    <span aria-hidden="true">#{index}</span>
  );
}

export function KeyframeStrip({
  keyframes,
  selectedFrameIndex,
  onSelectFrame,
}: Props) {
  const { t } = useTranslation();
  const [local, setLocal] = useState<number | null>(null);
  function phaseLabel(label: string) {
    const key = "phases." + label;
    const value = t(key);
    return value === key ? label : value;
  }
  const selected =
    selectedFrameIndex === undefined ? local : selectedFrameIndex;
  return (
    <section className="keyframes" aria-label={t("evidence.title")}>
      <h3>{t("evidence.title")}</h3>
      {keyframes?.status === "available" && keyframes.items.length > 0 ? (
        <div className="keyframes__track">
          {keyframes.items.map((item) => (
            <button
              type="button"
              key={item.keyframe_id}
              aria-pressed={selected === item.frame_index}
              onClick={() => {
                setLocal(item.frame_index);
                onSelectFrame?.(item.frame_index);
              }}
            >
              <Thumbnail
                key={item.image_url}
                url={item.image_url}
                index={item.frame_index}
              />
              <strong>{phaseLabel(item.label)}</strong>
              <small>
                #{item.frame_index}
                {item.timestamp_sec != null &&
                  ` · ${item.timestamp_sec.toFixed(3)} s`}
              </small>
            </button>
          ))}
        </div>
      ) : (
        <p>{t("evidence.empty")}</p>
      )}
    </section>
  );
}
