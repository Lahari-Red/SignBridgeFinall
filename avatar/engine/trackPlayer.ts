import type { Quat, SignDefinition } from "./signTypes";

/** Milliseconds of blend into and out of the clip, so a sign never pops on. */
const LEAD_IN_MS = 160;
const LEAD_OUT_MS = 220;

export type SignPhase =
  | "neutral"
  | "transition"
  | "handshape"
  | "movement"
  | "final"
  | "neutral-return";

export type SignSample = {
  /** Parent-relative target rotation per bone. */
  bones: Map<string, Quat>;
  /** 0 at rest, 1 fully in the sign — drives the blend against the rest pose. */
  weight: number;
  phase: SignPhase;
  progress: number;
  done: boolean;
};

const IDENTITY: Quat = [0, 0, 0, 1];

function slerp(a: Quat, b: Quat, t: number): Quat {
  let [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  let dot = ax * bx + ay * by + az * bz + aw * bw;
  if (dot < 0) {
    ax = -ax; ay = -ay; az = -az; aw = -aw;
    dot = -dot;
  }
  if (dot > 0.9995) {
    const x = ax + (bx - ax) * t;
    const y = ay + (by - ay) * t;
    const z = az + (bz - az) * t;
    const w = aw + (bw - aw) * t;
    const n = Math.hypot(x, y, z, w) || 1;
    return [x / n, y / n, z / n, w / n];
  }
  const theta = Math.acos(dot);
  const s = Math.sin(theta);
  const k0 = Math.sin((1 - t) * theta) / s;
  const k1 = Math.sin(t * theta) / s;
  return [ax * k0 + bx * k1, ay * k0 + by * k1, az * k0 + bz * k1, aw * k0 + bw * k1];
}

/** Sample one sparse bone track at time `t` seconds, clamping at both ends. */
function sampleTrack(times: number[], quats: Quat[], t: number): Quat {
  if (times.length === 0) return IDENTITY;
  if (t <= times[0]) return quats[0];
  if (t >= times[times.length - 1]) return quats[times.length - 1];
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi - 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= t) lo = mid;
    else hi = mid;
  }
  const span = times[hi] - times[lo];
  const alpha = span > 1e-6 ? (t - times[lo]) / span : 0;
  return slerp(quats[lo], quats[hi], alpha);
}

function smoothstep(x: number): number {
  const c = Math.min(1, Math.max(0, x));
  return c * c * (3 - 2 * c);
}

/** Where in the six-phase envelope this sign currently is. */
function phaseAt(progress: number, elapsedMs: number, durationMs: number): SignPhase {
  if (elapsedMs < LEAD_IN_MS) return "transition";
  if (elapsedMs > durationMs - LEAD_OUT_MS) return "neutral-return";
  if (progress < 0.25) return "handshape";
  if (progress < 0.8) return "movement";
  return "final";
}

/**
 * Sample a sign at `elapsedMs`. Returns identity-weighted rest when the sign is
 * unverified or has no track — the caller renders "Animation unavailable"
 * rather than substituting another sign.
 */
export function sampleSign(def: SignDefinition | null, elapsedMs: number): SignSample {
  const empty: SignSample = {
    bones: new Map(),
    weight: 0,
    phase: "neutral",
    progress: 0,
    done: true,
  };
  if (!def || !def.verified || !def.track || def.durationMs <= 0) return empty;

  const duration = def.durationMs;
  const t = Math.max(0, Math.min(duration, elapsedMs));
  const progress = t / duration;

  const bones = new Map<string, Quat>();
  for (const [bone, track] of Object.entries(def.track.bones)) {
    bones.set(bone, sampleTrack(track.times, track.quats as Quat[], t / 1000));
  }

  const fadeIn = smoothstep(t / LEAD_IN_MS);
  const fadeOut = smoothstep((duration - t) / LEAD_OUT_MS);

  return {
    bones,
    weight: Math.min(fadeIn, fadeOut),
    phase: phaseAt(progress, t, duration),
    progress,
    done: elapsedMs >= duration,
  };
}

export const restQuat = IDENTITY;
export { slerp };
