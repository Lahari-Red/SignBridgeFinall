import type { Quat } from "./signTypes";

/**
 * Idle pose. A VRM's bind pose is a T-pose, which reads as "broken avatar" when
 * nothing is playing, so bones relax to this instead of to identity.
 *
 * Authored as XYZ eulers (radians) and converted once at module load. Values
 * follow the measured rest axes of the rig: the left arm lies along +X and the
 * right along -X, so a negative/positive Z rotation respectively brings each
 * arm down to the side.
 */
const REST_EULER: Record<string, [number, number, number]> = {
  leftUpperArm: [0, 0, -1.32],
  rightUpperArm: [0, 0, 1.32],
  leftLowerArm: [0, -0.22, 0],
  rightLowerArm: [0, 0.22, 0],
  leftHand: [0, 0, 0],
  rightHand: [0, 0, 0],
  spine: [0.02, 0, 0],
  chest: [0.01, 0, 0],
  head: [0, 0, 0],
};

// A softly closed hand at rest — fully straight fingers look like a mannequin.
const REST_FINGER_CURL = 0.22;
for (const side of ["left", "right"] as const) {
  const sign = side === "right" ? 1 : -1; // +Z curls the right hand, -Z the left
  for (const finger of ["Index", "Middle", "Ring", "Little"] as const) {
    for (const [seg, k] of [["Proximal", 1], ["Intermediate", 1.2], ["Distal", 0.8]] as const) {
      REST_EULER[`${side}${finger}${seg}`] = [0, 0, sign * REST_FINGER_CURL * k];
    }
  }
  REST_EULER[`${side}ThumbMetacarpal`] = [0, 0, sign * 0.12];
  REST_EULER[`${side}ThumbProximal`] = [0, 0, sign * 0.1];
  REST_EULER[`${side}ThumbDistal`] = [0, 0, sign * 0.1];
}

/** XYZ euler → quaternion, matching three.js `Euler(x, y, z, "XYZ")`. */
function eulerToQuat([x, y, z]: [number, number, number]): Quat {
  const c1 = Math.cos(x / 2), c2 = Math.cos(y / 2), c3 = Math.cos(z / 2);
  const s1 = Math.sin(x / 2), s2 = Math.sin(y / 2), s3 = Math.sin(z / 2);
  return [
    s1 * c2 * c3 + c1 * s2 * s3,
    c1 * s2 * c3 - s1 * c2 * s3,
    c1 * c2 * s3 + s1 * s2 * c3,
    c1 * c2 * c3 - s1 * s2 * s3,
  ];
}

export const REST_POSE: Record<string, Quat> = Object.fromEntries(
  Object.entries(REST_EULER).map(([bone, e]) => [bone, eulerToQuat(e)]),
);

/** Every humanoid bone the player is allowed to drive. */
export const DRIVEN_BONES: string[] = (() => {
  const out = ["spine", "chest", "head", "neck"];
  for (const side of ["left", "right"]) {
    out.push(`${side}Shoulder`, `${side}UpperArm`, `${side}LowerArm`, `${side}Hand`);
    for (const f of ["Thumb", "Index", "Middle", "Ring", "Little"]) {
      const chain = f === "Thumb"
        ? ["Metacarpal", "Proximal", "Distal"]
        : ["Proximal", "Intermediate", "Distal"];
      for (const seg of chain) out.push(`${side}${f}${seg}`);
    }
  }
  return out;
})();
