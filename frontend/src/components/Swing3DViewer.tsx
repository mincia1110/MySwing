import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { Pose3DData, Pose3DFrame } from "../types/coaching";
import "./Swing3DViewer.css";

interface Props {
  pose3d: Pose3DData | null | undefined;
  selectedFrameIndex?: number | null;
  onFrameChange?: (frameIndex: number) => void;
  language?: "ko" | "en";
}

const labels = {
  en: {
    title: "3D swing replay",
    empty: "3D motion unavailable",
    side: "Side",
    front: "Front",
    top: "Top",
    play: "Play",
    pause: "Pause",
    speed: "Playback speed",
    frame: "Frame",
    coverage: "Coverage",
    pelvis_first: "Pelvis first",
    simultaneous: "Simultaneous",
    upper_first: "Upper body first",
    unclear: "Unclear",
    toward_pitcher: "Toward pitcher",
    neutral: "Neutral",
    away_from_pitcher: "Away from pitcher",
    sequence: "Sequence",
    shift: "Center of mass",
    lead: "Lead",
    trail: "Trail",
    weak: "Low confidence",
    depth:
      "Depth is estimated from one camera. Use this view for qualitative review only.",
    help: "Drag to orbit · Scroll to zoom",
  },
  ko: {
    title: "3D 스윙 재생",
    empty: "3D 동작을 표시할 수 없습니다",
    side: "측면",
    front: "정면",
    top: "위",
    play: "재생",
    pause: "일시 정지",
    speed: "재생 속도",
    frame: "프레임",
    coverage: "분석 범위",
    pelvis_first: "골반 먼저",
    simultaneous: "동시",
    upper_first: "상체 먼저",
    unclear: "불확실",
    toward_pitcher: "투수 방향",
    neutral: "중립",
    away_from_pitcher: "투수 반대 방향",
    sequence: "회전 순서",
    shift: "무게중심 이동",
    lead: "앞쪽",
    trail: "뒤쪽",
    weak: "낮은 신뢰도",
    depth: "단일 카메라로 추정한 깊이이므로 동작 참고용으로만 사용하세요.",
    help: "드래그로 회전 · 스크롤로 확대/축소",
  },
};
const presets = {
  side: [0, 0],
  front: [Math.PI / 2, 0],
  top: [0, Math.PI / 2],
  "3/4": [Math.PI / 4, 0.28],
};
const colors = {
  lead: "#2dd4bf",
  trail: "#fb923c",
  weak: "#94a3b8",
  torso: "#f8fafc",
};
type Point = THREE.Vector3;
type Segment = [Point, Point];

// Normalize once over the whole clip to preserve translation between frames.
function fit(frames: Pose3DFrame[]) {
  // Camera space is Y down and Z away. Three.js uses Y up and Z toward us.
  const box = new THREE.Box3();
  for (const frame of frames)
    for (const [x, y, z, c] of frame.joints)
      if (c > 0) box.expandByPoint(new THREE.Vector3(x, -y, -z));
  const center = box.getCenter(new THREE.Vector3());
  const scale = 1.8 / (box.getSize(new THREE.Vector3()).length() || 1);
  const floor = box.isEmpty() ? -1 : (box.min.y - center.y) * scale - 0.04;
  const grid: Segment[] = [];
  for (let i = -10; i <= 10; i++) {
    grid.push(
      [new THREE.Vector3(i / 5, floor, -2), new THREE.Vector3(i / 5, floor, 2)],
      [new THREE.Vector3(-2, floor, i / 5), new THREE.Vector3(2, floor, i / 5)],
    );
  }
  return { center, scale, grid };
}

function createRenderer(canvas: HTMLCanvasElement) {
  if (typeof WebGL2RenderingContext === "undefined") return null;
  try {
    const context = canvas.getContext("webgl2", {
      antialias: true,
      alpha: true,
    });
    if (!context) return null;
    const renderer = new THREE.WebGLRenderer({ canvas, context, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    return renderer;
  } catch {
    return null;
  }
}

function Viewport({
  data,
  frame,
  t,
}: {
  data: Pose3DData;
  frame: Pose3DFrame;
  t: typeof labels.en;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const [renderer, setRenderer] = useState<THREE.WebGLRenderer | null>(null);
  const [size, setSize] = useState({ aspect: 1 });
  const [[yaw, pitch], setAngles] = useState(presets["3/4"]);
  const [zoom, setZoom] = useState(1);
  const { center, scale, grid } = useMemo(
    () => fit(data.frames),
    [data.frames],
  );

  useEffect(() => {
    const node = canvas.current!;
    const gl = createRenderer(node);
    setRenderer(gl);
    const resize = () => {
      const { clientWidth: w, clientHeight: h } = node;
      if (w && h) {
        gl?.setSize(w, h, false);
        setSize({ aspect: w / h });
      }
    };
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      setZoom((z) =>
        THREE.MathUtils.clamp(z * Math.exp(-event.deltaY * 0.001), 0.5, 4),
      );
    };
    node.addEventListener("wheel", wheel, { passive: false });
    const observer =
      typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
    observer?.observe(node);
    resize();
    return () => {
      observer?.disconnect();
      node.removeEventListener("wheel", wheel);
      gl?.dispose();
    };
  }, []);

  const { aspect } = size;
  const camera = useMemo(() => {
    const width = Math.max(1, aspect) / zoom,
      height = width / aspect;
    const cam = new THREE.OrthographicCamera(
      -width,
      width,
      height,
      -height,
      0.1,
      12,
    );
    cam.position.setFromSphericalCoords(5, Math.PI / 2 - pitch, yaw);
    cam.up.set(
      -Math.sin(yaw) * Math.sin(pitch),
      Math.cos(pitch),
      -Math.cos(yaw) * Math.sin(pitch),
    );
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld();
    return cam;
  }, [aspect, yaw, pitch, zoom]);

  const { joints, bones } = useMemo(() => {
    const lead = data.batting_direction === "left" ? "right" : "left";
    const joints = frame.joints.map(([x, y, z, c], i) => {
      if (c <= 0) return null;
      const side = data.joint_names[i]?.split("_")[0];
      const color =
        c < 0.5
          ? colors.weak
          : !data.batting_direction || (side !== "left" && side !== "right")
            ? colors.torso
            : side === lead
              ? colors.lead
              : colors.trail;
      return {
        point: new THREE.Vector3(x, -y, -z).sub(center).multiplyScalar(scale),
        color,
      };
    });
    const bones: Segment[] = [];
    for (const [a, b] of data.bones) {
      const start = joints[a],
        end = joints[b];
      if (start && end) bones.push([start.point, end.point]);
    }
    return { joints, bones };
  }, [data, frame, center, scale]);

  // Keep GPU buffers alive across frame changes, including missing joints.
  const model = useMemo(() => {
    if (!renderer) return null;
    const scene = new THREE.Scene();
    const ground = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(grid.flat()),
      new THREE.LineBasicMaterial({ color: "#293950" }),
    );
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(data.bones.length * 6), 3),
    );
    const skeleton = new THREE.LineSegments(
      geometry,
      new THREE.LineBasicMaterial({ color: "#cbd5e1" }),
    );
    skeleton.frustumCulled = false;
    const sphere = new THREE.SphereGeometry(0.033, 16, 12);
    const markers = data.joint_names.map(
      () => new THREE.Mesh(sphere, new THREE.MeshBasicMaterial()),
    );
    scene.add(ground, skeleton, ...markers);
    return {
      scene,
      markers,
      geometry,
      dispose() {
        ground.geometry.dispose();
        ground.material.dispose();
        geometry.dispose();
        skeleton.material.dispose();
        sphere.dispose();
        markers.forEach((m) => m.material.dispose());
      },
    };
  }, [renderer, grid, data.bones.length, data.joint_names]);
  useEffect(() => () => model?.dispose(), [model]);
  useEffect(() => {
    if (!model || !renderer) return;
    model.markers.forEach((mesh, i) => {
      const joint = joints[i];
      mesh.visible = !!joint;
      if (joint) {
        mesh.position.copy(joint.point);
        mesh.material.color.set(joint.color);
      }
    });
    const positions = model.geometry.getAttribute("position");
    bones.flat().forEach((p, i) => positions.setXYZ(i, p.x, p.y, p.z));
    positions.needsUpdate = true;
    model.geometry.setDrawRange(0, bones.length * 2);
    renderer.render(model.scene, camera);
  }, [renderer, model, camera, joints, bones, size]);

  function line([a, b]: Segment, i: number) {
    const p = a.clone().project(camera),
      q = b.clone().project(camera);
    return (
      <line key={i} x1={p.x * aspect} y1={-p.y} x2={q.x * aspect} y2={-q.y} />
    );
  }
  return (
    <>
      <div className="swing3d-row">
        {(Object.keys(presets) as (keyof typeof presets)[]).map((key) => (
          <button
            key={key}
            type="button"
            aria-pressed={yaw === presets[key][0] && pitch === presets[key][1]}
            onClick={() => {
              setAngles(presets[key]);
              setZoom(1);
            }}
          >
            {key === "3/4" ? key : t[key]}
          </button>
        ))}
      </div>
      <div className="swing3d-stage" role="img" aria-label={t.title}>
        {!renderer && (
          <svg viewBox={`${-aspect} -1 ${2 * aspect} 2`}>
            <g stroke="#293950" strokeWidth=".006">
              {grid.map(line)}
            </g>
            <g stroke="#cbd5e1" strokeWidth=".014">
              {bones.map(line)}
            </g>
            {joints.map((j, i) => {
              if (!j) return null;
              const p = j.point.clone().project(camera);
              return (
                <circle
                  key={i}
                  cx={p.x * aspect}
                  cy={-p.y}
                  r={0.033 / camera.top}
                  fill={j.color}
                />
              );
            })}
          </svg>
        )}
        <canvas
          ref={canvas}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            drag.current = { id: e.pointerId, x: e.clientX, y: e.clientY };
          }}
          onLostPointerCapture={() => (drag.current = null)}
          onPointerMove={(e) => {
            const prev = drag.current;
            if (!prev || prev.id !== e.pointerId) return;
            const dx = e.clientX - prev.x,
              dy = e.clientY - prev.y;
            prev.x = e.clientX;
            prev.y = e.clientY;
            setAngles(([a, b]) => [
              a - dx * 0.01,
              THREE.MathUtils.clamp(b + dy * 0.01, -Math.PI / 2, Math.PI / 2),
            ]);
          }}
        />
      </div>
      <div className="swing3d-row">
        {data.batting_direction && (
          <>
            <span style={{ color: colors.lead }}>● {t.lead}</span>
            <span style={{ color: colors.trail }}>● {t.trail}</span>
          </>
        )}
        <span style={{ color: colors.weak }}>● {t.weak}</span>
        <small>{t.help}</small>
      </div>
    </>
  );
}

function Summary({ data, t }: { data: Pose3DData; t: typeof labels.en }) {
  const d = data.descriptors;
  const extra =
    "caveats" in data && Array.isArray(data.caveats)
      ? data.caveats.filter((c): c is string => typeof c === "string")
      : [];
  const notes = new Set([...extra, ...(d?.caveats ?? [])]);
  const depth = /pseudo|monocular/i.test(
    [data.backend, data.coordinate_space, ...notes].join(" "),
  );
  notes.delete("monocular_depth_uncertain");
  notes.delete("depth_estimated_from_2d_monocular_pose");
  return (
    <>
      <div className="swing3d-row swing3d-summary">
        {data.backend && <span>{data.backend}</span>}
        {d && (
          <>
            <span>
              {t.sequence} · {t[d.kinematic_sequence_hint]}
            </span>
            <span>
              {t.shift} · {t[d.com_shift_direction]}
            </span>
            <span>
              {t.coverage} · {Math.round(d.coverage_ratio * 100)}%
            </span>
          </>
        )}
      </div>
      {depth && <small>{t.depth}</small>}
      {notes.size > 0 && <small>{[...notes].join(" · ")}</small>}
    </>
  );
}

function Replay({
  pose3d: data,
  selectedFrameIndex,
  onFrameChange,
  language = "ko",
}: Props & { pose3d: Pose3DData }) {
  const t = labels[language];
  const { frames, fps } = data;
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const index = Math.min(position, frames.length - 1);
  const frame = frames[index];
  const last = frames.length - 1;

  useEffect(() => {
    setPlaying(false);
    if (selectedFrameIndex == null) {
      setPosition(0);
      return;
    }
    const distance = (f: Pose3DFrame) =>
      Math.abs(f.frame_index - selectedFrameIndex);
    setPosition(
      frames.reduce(
        (best, f, i) => (distance(f) < distance(frames[best]) ? i : best),
        0,
      ),
    );
  }, [frames, selectedFrameIndex]);

  const callback = useRef(onFrameChange);
  useEffect(() => {
    callback.current = onFrameChange;
  }, [onFrameChange]);
  useEffect(() => {
    if (!playing) return;
    const next = frames[index + 1];
    if (!next) return;
    const seconds =
      next.timestamp_sec != null &&
      frame.timestamp_sec != null &&
      next.timestamp_sec > frame.timestamp_sec
        ? next.timestamp_sec - frame.timestamp_sec
        : Math.max(1, next.frame_index - frame.frame_index) /
          (fps && fps > 0 ? fps : 30);
    const timer = window.setTimeout(
      () => {
        setPosition(index + 1);
        if (index + 1 === last) setPlaying(false);
        callback.current?.(next.frame_index);
      },
      (1000 * seconds) / speed,
    );
    return () => window.clearTimeout(timer);
  }, [playing, index, last, frame, frames, speed, fps]);

  function seek(i: number) {
    setPosition(i);
    onFrameChange?.(frames[i].frame_index);
  }
  const time =
    frame.timestamp_sec ?? (fps && fps > 0 ? frame.frame_index / fps : null);
  return (
    <>
      <Viewport data={data} frame={frame} t={t} />
      <input
        aria-label={t.frame}
        type="range"
        min={0}
        max={last}
        value={index}
        aria-valuetext={String(frame.frame_index)}
        onChange={(e) => {
          setPlaying(false);
          seek(Number(e.target.value));
        }}
      />
      <div className="swing3d-row">
        <button
          type="button"
          disabled={!last}
          onClick={() => {
            if (!playing && index === last) seek(0);
            setPlaying(!playing);
          }}
        >
          {playing ? t.pause : t.play}
        </button>
        <select
          aria-label={t.speed}
          value={speed}
          onChange={(e) => setSpeed(Number(e.target.value))}
        >
          {[0.25, 0.5, 1].map((s) => (
            <option key={s} value={s}>
              {s}x
            </option>
          ))}
        </select>
        <output>
          {t.frame} {frame.frame_index} ·{" "}
          {time == null ? "—" : time.toFixed(3) + " s"}
        </output>
      </div>
      <Summary data={data} t={t} />
    </>
  );
}

export function Swing3DViewer(props: Props) {
  const t = labels[props.language ?? "ko"];
  const data = props.pose3d;
  return (
    <section className="swing3d" aria-label={t.title}>
      <h3>{t.title}</h3>
      {data?.status === "available" && data.frames.length ? (
        <Replay {...props} pose3d={data} />
      ) : (
        <div role="status">
          {t.empty}
          {data?.reason && <small>{data.reason}</small>}
        </div>
      )}
    </section>
  );
}
