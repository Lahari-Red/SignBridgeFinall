/**
 * Deterministic check that every playable sign actually articulates the avatar.
 *
 *   node --experimental-strip-types tools/verify_avatar.ts
 *
 * This drives the exact player the renderer uses (avatar/engine/trackPlayer),
 * so it verifies the animation data and interpolation without needing a GPU or
 * a visible browser tab. It is not a substitute for looking at the avatar — it
 * proves the joints move, not that the sign is correct ISL.
 */
import { readFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

import { sampleSign } from "../avatar/engine/trackPlayer.ts";
import { REST_POSE } from "../avatar/engine/restPose.ts";
import type { Quat, SignDefinition } from "../avatar/engine/signTypes.ts";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const SIGNS = join(ROOT, "avatar", "signs");

const IDENTITY: Quat = [0, 0, 0, 1];
const SAMPLES = 120;
/** Below this a joint is indistinguishable from noise; above it, it visibly moves. */
const MOVE_THRESHOLD_DEG = 8;

/** Angle between two rotations, in degrees. */
function angleBetween(a: Quat, b: Quat): number {
  const dot = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return (2 * Math.acos(Math.min(1, dot)) * 180) / Math.PI;
}

const GROUPS: Record<string, RegExp> = {
  "upper arm": /UpperArm$/,
  "lower arm": /LowerArm$/,
  "wrist/palm": /Hand$/,
  thumb: /Thumb/,
  index: /Index/,
  middle: /Middle/,
  ring: /Ring/,
  little: /Little/,
};

let failures = 0;

const files = readdirSync(SIGNS).filter((f) => f.endsWith(".json") && f !== "registry.json");
for (const file of files.sort()) {
  const def = JSON.parse(readFileSync(join(SIGNS, file), "utf8")) as SignDefinition;

  if (!def.verified) {
    const s = sampleSign(def, 100);
    const ok = s.bones.size === 0 && s.weight === 0;
    console.log(`${def.id.padEnd(10)} unverified → plays nothing: ${ok ? "PASS" : "FAIL"}`);
    if (!ok) failures++;
    continue;
  }

  // Peak deviation from the rest pose for every driven bone across the clip.
  const peak = new Map<string, number>();
  for (let i = 0; i <= SAMPLES; i++) {
    const s = sampleSign(def, (def.durationMs * i) / SAMPLES);
    for (const [bone, q] of s.bones) {
      const rest = REST_POSE[bone] ?? IDENTITY;
      const d = angleBetween(q, rest);
      peak.set(bone, Math.max(peak.get(bone) ?? 0, d));
    }
  }

  const parts: string[] = [];
  let signOk = true;
  for (const [label, re] of Object.entries(GROUPS)) {
    let best = 0;
    let bestBone = "";
    for (const [bone, d] of peak) {
      if (re.test(bone) && d > best) { best = d; bestBone = bone; }
    }
    const ok = best >= MOVE_THRESHOLD_DEG;
    if (!ok) { signOk = false; }
    parts.push(`${label}=${best.toFixed(0)}°${ok ? "" : "✗"}${bestBone && !ok ? `(${bestBone})` : ""}`);
  }

  // Motion must be continuous: no teleporting between adjacent samples.
  let maxStep = 0;
  let prev: Map<string, Quat> | null = null;
  for (let i = 0; i <= SAMPLES; i++) {
    const s = sampleSign(def, (def.durationMs * i) / SAMPLES);
    if (prev) {
      for (const [bone, q] of s.bones) {
        const p = prev.get(bone);
        if (p) maxStep = Math.max(maxStep, angleBetween(q, p));
      }
    }
    prev = s.bones;
  }
  const stepMs = def.durationMs / SAMPLES;
  const continuous = maxStep < 25;
  if (!continuous) signOk = false;

  console.log(
    `${def.id.padEnd(10)} ${signOk ? "PASS" : "FAIL"}  ${parts.join(" ")}  ` +
      `maxStep=${maxStep.toFixed(1)}°/${stepMs.toFixed(0)}ms${continuous ? "" : " ✗discontinuous"}`,
  );
  if (!signOk) failures++;
}

// An unknown sign must animate nothing at all, never a substitute.
const unknown = sampleSign(null, 500);
const unknownOk = unknown.bones.size === 0 && unknown.done;
console.log(`${"(unknown)".padEnd(10)} plays nothing: ${unknownOk ? "PASS" : "FAIL"}`);
if (!unknownOk) failures++;

console.log(failures === 0 ? "\nAll avatar checks passed." : `\n${failures} check(s) FAILED.`);
process.exit(failures === 0 ? 0 : 1);
