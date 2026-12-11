/** The data contract between the model/dataset side and the avatar side.
 *
 * Nothing in here mentions a classifier, a dataset label, or a training run.
 * That is deliberate: swapping the development dataset for iSign must not
 * require touching the avatar. */

export type Quat = [x: number, y: number, z: number, w: number];

export type BoneTrack = {
  /** Seconds from clip start. Sparse: a bone is keyed only where it was tracked. */
  times: number[];
  /** Parent-relative rotations, hemisphere-aligned for safe interpolation. */
  quats: Quat[];
};

export type SignProvenance = {
  source: string | null;
  method: string | null;
  video_file: string | null;
  captured_at: string | null;
  /** Set only once a human has compared the avatar against the reference. */
  human_signoff: { by: string; date: string } | null;
};

export type SignDefinition = {
  id: string;
  gloss: string;
  /** False → the UI must show "Animation unavailable" and play nothing. */
  verified: boolean;
  unavailable_reason?: string | null;
  provenance: SignProvenance;
  durationMs: number;
  phases: string[];
  coverage?: {
    frames: number;
    frames_with_arms: number;
    bones: number;
    finger_bones: number;
    has_arms: boolean;
  };
  track: { type: "mocap"; format: "quat"; bones: Record<string, BoneTrack> } | null;
};

export type SignRegistryEntry = {
  file: string;
  gloss: string;
  verified: boolean;
  durationMs: number;
  source: string | null;
  human_signoff: { by: string; date: string } | null;
  unavailable_reason: string | null;
};

export type SignRegistry = {
  canonical_signs: string[];
  signs: Record<string, SignRegistryEntry>;
  aliases: Record<string, string>;
};
