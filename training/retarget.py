"""MediaPipe landmarks → VRM humanoid bone rotations.

Every bone is solved the same way: take the bone's rest direction from the VRM
itself (see vrm_rig.py), find where that direction needs to point this frame,
and apply the minimal rotation that gets it there — then express the result in
the parent's frame so it composes down the chain.

Output eulers use XYZ order to match three.js `new Euler(x, y, z, "XYZ")`,
which is what the avatar player feeds into `Quaternion.setFromEuler`.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from vrm_rig import VrmRig

# MediaPipe Pose landmark indices.
P_L_SHOULDER, P_R_SHOULDER = 11, 12
P_L_ELBOW, P_R_ELBOW = 13, 14
P_L_WRIST, P_R_WRIST = 15, 16

# MediaPipe Hand landmark indices, as (bone suffix, from_idx, to_idx) chains.
FINGER_CHAINS: dict[str, list[tuple[str, int, int]]] = {
    "Thumb":  [("Metacarpal", 1, 2), ("Proximal", 2, 3), ("Distal", 3, 4)],
    "Index":  [("Proximal", 5, 6), ("Intermediate", 6, 7), ("Distal", 7, 8)],
    "Middle": [("Proximal", 9, 10), ("Intermediate", 10, 11), ("Distal", 11, 12)],
    "Ring":   [("Proximal", 13, 14), ("Intermediate", 14, 15), ("Distal", 15, 16)],
    "Little": [("Proximal", 17, 18), ("Intermediate", 18, 19), ("Distal", 19, 20)],
}
H_WRIST, H_INDEX_MCP, H_PINKY_MCP, H_MIDDLE_MCP = 0, 5, 17, 9

IDENTITY = R.identity()


def mp_to_vrm(v: np.ndarray) -> np.ndarray:
    """MediaPipe world axes (x right, y down, z away from camera) → VRM
    (x = character's left, y up, z = character forward / toward camera)."""
    out = np.asarray(v, dtype=float).copy()
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else None


def align(a: np.ndarray, b: np.ndarray) -> R:
    """Shortest-arc rotation taking unit vector a onto unit vector b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d > 1.0 - 1e-9:
        return IDENTITY
    if d < -1.0 + 1e-9:
        # Antiparallel: rotate pi about any perpendicular axis.
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        return R.from_rotvec(_unit(axis) * np.pi)
    axis = np.cross(a, b)
    return R.from_rotvec(_unit(axis) * np.arccos(d))


def frame_from(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray | None:
    """Orthonormal 3x3 basis whose first axis is `primary` and whose second lies
    in the primary/secondary plane. Columns are the axes."""
    e1 = _unit(primary)
    if e1 is None:
        return None
    proj = secondary - np.dot(secondary, e1) * e1
    e2 = _unit(proj)
    if e2 is None:
        return None
    return np.column_stack([e1, e2, np.cross(e1, e2)])


class Retargeter:
    """Solves one frame of landmarks into VRM local bone rotations."""

    def __init__(self, rig: VrmRig):
        self.rig = rig
        self._rest_dir: dict[str, np.ndarray] = {}
        for bone in rig.human_bones:
            d = rig.rest_direction(bone)
            if d is not None:
                self._rest_dir[bone] = d

    # -- helpers ----------------------------------------------------------

    def _chain_bone(self, bone: str, parent_world: R, target_dir: np.ndarray) -> R:
        """World rotation for `bone` that points it at `target_dir`, adding the
        least twist on top of the parent's rotation."""
        rest = self._rest_dir.get(bone)
        if rest is None:
            return parent_world
        current = parent_world.apply(rest)
        return align(_unit(current), target_dir) * parent_world

    def _rest_palm_normal(self, side: str) -> np.ndarray | None:
        """Palm normal in the rest pose, taken from the model's own geometry so
        the sign is correct per hand without hardcoding handedness."""
        hand = self.rig.position(f"{side}Hand")
        idx = self.rig.position(f"{side}IndexProximal")
        lit = self.rig.position(f"{side}LittleProximal")
        if hand is None or idx is None or lit is None:
            return None
        return _unit(np.cross(idx - hand, lit - hand))

    # -- solving ----------------------------------------------------------

    def solve_arms(self, pose_world: np.ndarray) -> dict[str, R]:
        """Upper/lower arm world rotations from pose world landmarks."""
        pts = mp_to_vrm(pose_world)
        out: dict[str, R] = {}
        for side, sh, el, wr in (
            ("left", P_L_SHOULDER, P_L_ELBOW, P_L_WRIST),
            ("right", P_R_SHOULDER, P_R_ELBOW, P_R_WRIST),
        ):
            d_upper = _unit(pts[el] - pts[sh])
            d_lower = _unit(pts[wr] - pts[el])
            if d_upper is None or d_lower is None:
                continue
            w_upper = self._chain_bone(f"{side}UpperArm", IDENTITY, d_upper)
            w_lower = self._chain_bone(f"{side}LowerArm", w_upper, d_lower)
            out[f"{side}UpperArm"] = w_upper
            out[f"{side}LowerArm"] = w_lower
        return out

    def solve_hand(self, side: str, hand_world: np.ndarray, w_lower: R) -> dict[str, R]:
        """Hand orientation (including palm roll) plus every finger joint."""
        pts = mp_to_vrm(hand_world)
        out: dict[str, R] = {}

        rest_dir = self._rest_dir.get(f"{side}Hand")
        rest_n = self._rest_palm_normal(side)
        t_dir = _unit(pts[H_MIDDLE_MCP] - pts[H_WRIST])
        t_n = _unit(
            np.cross(pts[H_INDEX_MCP] - pts[H_WRIST], pts[H_PINKY_MCP] - pts[H_WRIST])
        )
        if rest_dir is None or rest_n is None or t_dir is None or t_n is None:
            return out

        rest_frame = frame_from(rest_dir, rest_n)
        targ_frame = frame_from(t_dir, t_n)
        if rest_frame is None or targ_frame is None:
            return out
        w_hand = R.from_matrix(targ_frame @ rest_frame.T)
        out[f"{side}Hand"] = w_hand

        for finger, chain in FINGER_CHAINS.items():
            parent_world = w_hand
            for suffix, a, b in chain:
                d = _unit(pts[b] - pts[a])
                if d is None:
                    break
                bone = f"{side}{finger}{suffix}"
                w = self._chain_bone(bone, parent_world, d)
                out[bone] = w
                parent_world = w
        return out

    @staticmethod
    def localize(world: dict[str, R], parents: dict[str, str | None]) -> dict[str, list[float]]:
        """World rotations → parent-relative quaternions [x, y, z, w].

        Quaternions rather than eulers on purpose: euler components wrap at ±pi,
        and the player interpolates between keyframes. Interpolating across a
        wrap makes a limb spin the long way round. Quaternions slerp cleanly.
        """
        local: dict[str, list[float]] = {}
        for bone, w in world.items():
            parent = parents.get(bone)
            pw = world.get(parent, IDENTITY) if parent else IDENTITY
            q = (pw.inv() * w).as_quat()  # scipy returns [x, y, z, w]
            local[bone] = [round(float(v), 5) for v in q]
        return local
