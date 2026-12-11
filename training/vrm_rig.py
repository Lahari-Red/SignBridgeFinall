"""Read the VRM's humanoid rest pose directly from the file.

Rather than assuming axis conventions ("the left arm points +X"), we derive
each bone's rest direction from the model's own bind pose. That makes the
retargeter correct for this avatar by construction, and portable to another
VRM without re-deriving constants by hand.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

# Parent of each humanoid bone we drive, within the humanoid hierarchy.
HUMANOID_PARENT: dict[str, str | None] = {
    "hips": None,
    "spine": "hips",
    "chest": "spine",
    "upperChest": "chest",
    "neck": "upperChest",
    "head": "neck",
}
for _side in ("left", "right"):
    HUMANOID_PARENT[f"{_side}Shoulder"] = "upperChest"
    HUMANOID_PARENT[f"{_side}UpperArm"] = f"{_side}Shoulder"
    HUMANOID_PARENT[f"{_side}LowerArm"] = f"{_side}UpperArm"
    HUMANOID_PARENT[f"{_side}Hand"] = f"{_side}LowerArm"
    for _f in ("Thumb", "Index", "Middle", "Ring", "Little"):
        chain = ["Metacarpal", "Proximal", "Distal"] if _f == "Thumb" else [
            "Proximal", "Intermediate", "Distal"
        ]
        HUMANOID_PARENT[f"{_side}{_f}{chain[0]}"] = f"{_side}Hand"
        HUMANOID_PARENT[f"{_side}{_f}{chain[1]}"] = f"{_side}{_f}{chain[0]}"
        HUMANOID_PARENT[f"{_side}{_f}{chain[2]}"] = f"{_side}{_f}{chain[1]}"

# The bone whose rest position defines a bone's "pointing" direction.
CHILD_FOR_DIRECTION: dict[str, str] = {}
for _bone, _parent in HUMANOID_PARENT.items():
    if _parent is not None:
        CHILD_FOR_DIRECTION.setdefault(_parent, _bone)
# Arms must point down the arm chain, not into the first finger registered.
for _side in ("left", "right"):
    CHILD_FOR_DIRECTION[f"{_side}Shoulder"] = f"{_side}UpperArm"
    CHILD_FOR_DIRECTION[f"{_side}UpperArm"] = f"{_side}LowerArm"
    CHILD_FOR_DIRECTION[f"{_side}LowerArm"] = f"{_side}Hand"
    CHILD_FOR_DIRECTION[f"{_side}Hand"] = f"{_side}MiddleProximal"


def _trs(node: dict) -> np.ndarray:
    """Local 4x4 matrix for a glTF node."""
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    m = np.eye(4)
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        m[:3, :3] = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
    if "scale" in node:
        m[:3, :3] = m[:3, :3] @ np.diag(node["scale"])
    if "translation" in node:
        m[:3, 3] = node["translation"]
    return m


class VrmRig:
    """Humanoid bone rest positions and directions, in model space."""

    def __init__(self, path: str | Path):
        data = Path(path).read_bytes()
        off, gltf = 12, None
        while off < len(data):
            clen, ctype = struct.unpack("<II", data[off : off + 8])
            if ctype == 0x4E4F534A:
                gltf = json.loads(data[off + 8 : off + 8 + clen].decode("utf-8"))
                break
            off += 8 + clen
        if gltf is None:
            raise ValueError(f"{path}: no glTF JSON chunk")
        self.gltf = gltf

        vrm = gltf["extensions"]["VRMC_vrm"]
        self.human_bones = {
            name: spec["node"] for name, spec in vrm["humanoid"]["humanBones"].items()
        }

        # Accumulate world matrices over the whole node tree.
        nodes = gltf["nodes"]
        self.world: dict[int, np.ndarray] = {}

        def walk(idx: int, parent: np.ndarray) -> None:
            m = parent @ _trs(nodes[idx])
            self.world[idx] = m
            for child in nodes[idx].get("children", []):
                walk(child, m)

        scene = gltf["scenes"][gltf.get("scene", 0)]
        for root in scene["nodes"]:
            walk(root, np.eye(4))

    def position(self, bone: str) -> np.ndarray | None:
        idx = self.human_bones.get(bone)
        if idx is None:
            return None
        return self.world[idx][:3, 3].copy()

    def rest_direction(self, bone: str) -> np.ndarray | None:
        """Unit vector from this bone toward its chain child, in model space."""
        child = CHILD_FOR_DIRECTION.get(bone)
        if child is None:
            return None
        a, b = self.position(bone), self.position(child)
        if a is None or b is None:
            return None
        d = b - a
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-9 else None


if __name__ == "__main__":
    import sys

    rig = VrmRig(sys.argv[1] if len(sys.argv) > 1 else "../avatar/models/vaani.vrm")
    print(f"humanoid bones: {len(rig.human_bones)}")
    for b in (
        "leftUpperArm", "leftLowerArm", "leftHand",
        "rightUpperArm", "rightLowerArm", "rightHand",
        "rightIndexProximal", "rightMiddleProximal", "rightThumbMetacarpal",
        "leftIndexProximal", "leftThumbMetacarpal",
    ):
        d = rig.rest_direction(b)
        p = rig.position(b)
        if d is None:
            print(f"  {b:24} MISSING")
        else:
            print(f"  {b:24} pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})  restDir=({d[0]:+.3f},{d[1]:+.3f},{d[2]:+.3f})")
