"""Rebuild avatar/signs/registry.json from the sign definition files.

The registry is the mapping layer the rest of the app talks to:
    dataset label → canonical sign ID → sign definition
Keeping it generated means a sign can never be listed as available unless its
definition file actually says so.
"""
from __future__ import annotations

import json
from pathlib import Path

SIGNS_DIR = Path(__file__).resolve().parent.parent / "avatar" / "signs"

# Alternate spellings that should resolve to a canonical ID. Extend freely —
# this is the only place text variants are mapped.
ALIASES: dict[str, str] = {
    "HI": "HELLO",
    "HELLO": "HELLO",
    "THANKS": "THANK_YOU",
    "THANK YOU": "THANK_YOU",
    "THANK-YOU": "THANK_YOU",
    "THANKYOU": "THANK_YOU",
    "YES": "YES",
    "YEAH": "YES",
    "NO": "NO",
    "NOPE": "NO",
    "HELP": "HELP",
}


def main() -> None:
    signs = {}
    for path in sorted(SIGNS_DIR.glob("*.json")):
        if path.name == "registry.json":
            continue
        d = json.loads(path.read_text())
        signs[d["id"]] = {
            "file": f"/avatar/signs/{path.name}",
            "gloss": d.get("gloss", d["id"]),
            "verified": bool(d.get("verified")),
            "durationMs": d.get("durationMs", 0),
            "source": (d.get("provenance") or {}).get("source"),
            "human_signoff": (d.get("provenance") or {}).get("human_signoff"),
            "unavailable_reason": d.get("unavailable_reason"),
            "coverage": d.get("coverage"),
        }

    registry = {
        "canonical_signs": sorted(signs),
        "signs": signs,
        "aliases": {k: v for k, v in sorted(ALIASES.items()) if v in signs},
    }
    out = SIGNS_DIR / "registry.json"
    out.write_text(json.dumps(registry, indent=2) + "\n")
    ok = [s for s, v in signs.items() if v["verified"]]
    bad = [s for s, v in signs.items() if not v["verified"]]
    print(f"registry.json → {len(signs)} signs; playable={ok}; unavailable={bad}")


if __name__ == "__main__":
    main()
