import { useEffect, useRef, useState } from "react";
import { Button } from "./Panel";
import type { HandFrame, useHandTracking } from "@/hooks/useHandTracking";

const LINKS: [number, number][] = [
  [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17],
];

/** Draws only the landmarks MediaPipe actually returned this frame. The
 *  vermilion joints are the app's one claim of genuine live capture. */
function Landmarks({ frame, on }: { frame: HandFrame | null; on: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    const ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    ctx.clearRect(0, 0, c.width, c.height);
    if (!on || !frame) return;
    const { width: w, height: h } = c;
    for (const pts of Object.values(frame.screen)) {
      ctx.lineCap = "round";
      ctx.strokeStyle = "rgba(0,0,0,.85)";
      ctx.lineWidth = 7;
      for (const [a, b] of LINKS) {
        if (!pts[a] || !pts[b]) continue;
        ctx.beginPath();
        ctx.moveTo(pts[a].x * w, pts[a].y * h);
        ctx.lineTo(pts[b].x * w, pts[b].y * h);
        ctx.stroke();
      }
      ctx.strokeStyle = "#F6F4EE";
      ctx.lineWidth = 3;
      for (const [a, b] of LINKS) {
        if (!pts[a] || !pts[b]) continue;
        ctx.beginPath();
        ctx.moveTo(pts[a].x * w, pts[a].y * h);
        ctx.lineTo(pts[b].x * w, pts[b].y * h);
        ctx.stroke();
      }
      ctx.fillStyle = "#D0452F";
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, [frame, on]);
  return <canvas ref={ref} width={640} height={480} className="absolute inset-0 size-full" />;
}

/* ------------------------------------------------------------------ */
/* Framing guide: tells the signer to move closer, back or to the     */
/* centre, using the pose landmarks MediaPipe already returns.        */
/* All values are fractions of the camera image (0..1).               */

const SHOULDER_MIN = 0.17;   // shoulders narrower than this: too far away
const SHOULDER_MAX = 0.42;   // wider than this: too close, hands leave the frame
const CENTRE_MIN = 0.33;     // shoulder midpoint should sit in the middle third
const CENTRE_MAX = 0.67;
const HEAD_TOP = 0.05;       // nose above this line: head is cut off
const CHEST_LOW = 0.74;      // shoulders below this line: chest is out of view
const EDGE = 0.015;          // hand points this close to the border are leaving the frame
const HOLD_MS = 450;         // a problem must last this long before it is shown

type Framing = { ok: boolean; message: string };

function judgeFraming(frame: HandFrame | null): Framing {
  const p = frame?.poseImage;
  if (!p || p.length < 13) return { ok: false, message: "Step into the frame so your upper body is visible" };
  const [ls, rs, nose] = [p[11], p[12], p[0]];
  const width = Math.abs(ls[0] - rs[0]);
  const mid = (ls[0] + rs[0]) / 2;
  const shouldersY = (ls[1] + rs[1]) / 2;

  if (width < SHOULDER_MIN) return { ok: false, message: "Too far — move closer to the camera" };
  if (width > SHOULDER_MAX) return { ok: false, message: "Too close — move back a little" };
  if (mid < CENTRE_MIN || mid > CENTRE_MAX) return { ok: false, message: "Move to the centre of the frame" };
  if (nose[1] < HEAD_TOP) return { ok: false, message: "Your head is cut off — move down or tilt the camera up" };
  if (shouldersY > CHEST_LOW) return { ok: false, message: "Move up so your chest is in view" };

  for (const pts of Object.values(frame.screen)) {
    if (pts.some((q) => q.x < EDGE || q.x > 1 - EDGE || q.y < EDGE || q.y > 1 - EDGE)) {
      return { ok: false, message: "Keep your hands inside the frame" };
    }
  }
  return { ok: true, message: "Good position" };
}

/** Debounced framing verdict, so a single noisy frame never flashes a warning. */
function useFraming(frame: HandFrame | null, live: boolean): Framing | null {
  const [shown, setShown] = useState<Framing | null>(null);
  const pending = useRef<{ msg: string; since: number } | null>(null);
  useEffect(() => {
    if (!live) { setShown(null); pending.current = null; return; }
    const v = judgeFraming(frame);
    const now = performance.now();
    if (shown?.message === v.message) { pending.current = null; return; }
    if (!pending.current || pending.current.msg !== v.message) {
      pending.current = { msg: v.message, since: now };
    } else if (now - pending.current.since >= (v.ok ? 250 : HOLD_MS) || shown === null) {
      setShown(v);
      pending.current = null;
    }
  }, [frame, live, shown]);
  return shown;
}

export function CameraMirror({
  tracking, frame, cameraDenied,
}: {
  tracking: ReturnType<typeof useHandTracking>;
  frame: HandFrame | null;
  cameraDenied: boolean;
}) {
  const [showLandmarks, setShowLandmarks] = useState(true);

  const state = tracking.cameraOn ? "live"
    : cameraDenied || tracking.state === "error" ? "denied"
    : tracking.state === "loading" ? "loading" : "off";

  const badge = { live: "recording", denied: "blocked", loading: "starting", off: "off" }[state];
  const framing = useFraming(frame, state === "live");
  const zoneTone = !framing ? "border-[rgba(246,244,238,.55)]" : framing.ok ? "border-[#3E9B5A]" : "border-accent";

  const overlay = state === "live" ? null : {
    title: state === "denied" ? "Camera access was blocked"
      : state === "loading" ? "Starting the camera" : "Your camera is off",
    body: state === "denied"
      ? "Allow the camera in your browser's site settings, then start it again. Video never leaves this page — only hand landmarks are sent."
      : state === "loading"
        ? "Loading the hand tracker. This takes a few seconds the first time."
        : "Turn it on and frame yourself so both hands and your face are in view.",
    action: state === "loading" ? null : state === "denied" ? "Try again" : "Start camera",
  };

  return (
    <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[2px] bg-black">
      <video
        ref={tracking.videoRef} playsInline muted
        className="absolute inset-0 size-full -scale-x-100 object-cover"
      />
      <div className="pointer-events-none absolute inset-0 -scale-x-100">
        <Landmarks frame={frame} on={showLandmarks} />
      </div>

      {/* Signing zone: where the head, shoulders and hands should sit. */}
      {state === "live" && (
        <div
          aria-hidden
          className={`pointer-events-none absolute top-[6%] bottom-[3%] left-[18%] right-[18%] rounded-[4px] border-2 border-dashed transition-colors ${zoneTone}`}
        />
      )}

      {state === "live" && framing && (
        <div
          role="status" aria-live="polite"
          className={`absolute bottom-3 left-1/2 -translate-x-1/2 rounded-[2px] px-3 py-1.5 text-[13px] font-bold whitespace-nowrap shadow ${
            framing.ok ? "bg-[#3E9B5A] text-surface" : "bg-accent text-ink"
          }`}
        >
          {framing.ok ? "✓ " : "⚠ "}{framing.message}
        </div>
      )}

      <div className={`absolute top-3 left-3 flex items-center gap-[7px] rounded-[2px] bg-[rgba(244,243,239,.94)] px-2.5 py-1.5 text-[12px] font-bold ${
        state === "live" || state === "denied" ? "text-live" : "text-ink-dim"
      }`}>
        <span className={`size-2 rounded-full ${state === "live" ? "bg-live" : "bg-transparent"}`} aria-hidden />
        {badge}
      </div>

      <button
        type="button" onClick={() => setShowLandmarks((v) => !v)}
        aria-pressed={showLandmarks}
        className="absolute top-3 right-3 flex h-8 items-center gap-[7px] rounded-[2px] bg-[rgba(244,243,239,.94)] px-[11px] text-[12px] font-semibold text-ink"
      >
        <span className={`size-2 border-[1.5px] border-ink ${showLandmarks ? "bg-ink" : "bg-transparent"}`} aria-hidden />
        {showLandmarks ? "Landmarks on" : "Landmarks off"}
      </button>

      {overlay && (
        <div className="absolute inset-0 flex flex-col items-start justify-end gap-1.5 bg-[rgba(0,0,0,.62)] p-5">
          <p className="text-[19px] font-bold text-surface">{overlay.title}</p>
          <p className="max-w-[330px] text-[13.5px] leading-[1.5] text-[#C9CED6]">{overlay.body}</p>
          {overlay.action && (
            <Button tone="primary" className="mt-2" onClick={() => void tracking.start()}>
              {overlay.action}
            </Button>
          )}
        </div>
      )}
    </div>
  );
}
