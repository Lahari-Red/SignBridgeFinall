import { useEffect, useMemo, useRef, useState } from "react";
import { useFrame, useLoader } from "@react-three/fiber";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { Quaternion } from "three";
import { VRM, VRMLoaderPlugin, type VRMHumanBoneName } from "@pixiv/three-vrm";
import { DRIVEN_BONES, REST_POSE } from "@avatar/engine/restPose";
import { sampleSign, type SignPhase } from "@avatar/engine/trackPlayer";
import type { Quat, SignDefinition } from "@avatar/engine/signTypes";

const VRM_URL = "/avatar/models/vaani.vrm";

/** How fast bones chase their target. Fingers settle faster than limbs so
 *  handshapes read crisply while arm motion stays weighty. */
const BODY_RATE = 14;
const FINGER_RATE = 22;

function isFinger(bone: string): boolean {
  return /Thumb|Index|Middle|Ring|Little/.test(bone);
}

export type AvatarTelemetry = {
  phase: SignPhase;
  progress: number;
  /** Bones actually written this frame — used by verification, not decoration. */
  drivenBones: number;
};

export function VRMAvatar({
  sign,
  playToken,
  onTelemetry,
  onLoaded,
}: {
  sign: SignDefinition | null;
  /** Changing this restarts playback, even for the same sign. */
  playToken: number;
  onTelemetry?: (t: AvatarTelemetry) => void;
  onLoaded?: (vrm: VRM) => void;
}) {
  const gltf = useLoader(GLTFLoader, VRM_URL, (loader) => {
    loader.register((parser) => new VRMLoaderPlugin(parser));
  });
  const vrm = (gltf.userData as { vrm?: VRM }).vrm ?? null;

  const startRef = useRef<number>(0);
  const tmpTarget = useMemo(() => new Quaternion(), []);
  const restQuats = useMemo(() => {
    const m = new Map<string, Quaternion>();
    for (const bone of DRIVEN_BONES) {
      const q = REST_POSE[bone] ?? ([0, 0, 0, 1] as Quat);
      m.set(bone, new Quaternion(q[0], q[1], q[2], q[3]));
    }
    return m;
  }, []);

  useEffect(() => {
    startRef.current = performance.now();
  }, [playToken]);

  useEffect(() => {
    if (!vrm) return;
    // VRM 1.0 characters already face +Z, which is toward a default three.js
    // camera. Rotating here would turn the signer's back to the viewer.
    onLoaded?.(vrm);
  }, [vrm, onLoaded]);

  useFrame((_, dt) => {
    if (!vrm?.humanoid) return;
    const elapsed = performance.now() - startRef.current;
    const s = sampleSign(sign, elapsed);

    let driven = 0;
    for (const bone of DRIVEN_BONES) {
      const node = vrm.humanoid.getNormalizedBoneNode(bone as VRMHumanBoneName);
      if (!node) continue;

      const rest = restQuats.get(bone)!;
      const clip = s.bones.get(bone);
      if (clip && s.weight > 0) {
        tmpTarget.set(clip[0], clip[1], clip[2], clip[3]);
        // Blend the captured rotation against rest by the envelope weight so
        // the sign eases in and out instead of snapping.
        tmpTarget.slerp(rest, 1 - s.weight);
        driven += 1;
      } else {
        tmpTarget.copy(rest);
      }

      const rate = isFinger(bone) ? FINGER_RATE : BODY_RATE;
      node.quaternion.slerp(tmpTarget, Math.min(1, rate * dt));
    }

    vrm.update(dt);
    onTelemetry?.({ phase: s.phase, progress: s.progress, drivenBones: driven });
  });

  if (!vrm) return null;
  return <primitive object={vrm.scene} position={[0, -1.28, 0]} />;
}

/** Fetch one sign definition. Returns null (never a substitute sign) on failure. */
export function useSignDefinition(file: string | null) {
  const [def, setDef] = useState<SignDefinition | null>(null);
  useEffect(() => {
    let cancelled = false;
    if (!file) {
      setDef(null);
      return;
    }
    void (async () => {
      try {
        const res = await fetch(file);
        if (!res.ok) throw new Error(String(res.status));
        const data = (await res.json()) as SignDefinition;
        if (!cancelled) setDef(data);
      } catch {
        if (!cancelled) setDef(null);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [file]);
  return def;
}
