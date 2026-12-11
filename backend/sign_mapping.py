"""The mapping layer: dataset label → canonical sign ID → sign definition.

This indirection is the reason the avatar survives a dataset swap. A model
trained on iSign will emit different label strings; only `DATASET_LABEL_MAP`
and models/label_map.json need to change, never the sign definitions or the
avatar engine.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from paths import SIGN_REGISTRY

# Dataset-specific label spellings → canonical sign IDs. The development
# dataset records its classes with canonical names already, so this is an
# identity map today; it exists as the seam for the next dataset.
DATASET_LABEL_MAP: dict[str, str] = {
    "HELLO": "HELLO",
    "YES": "YES",
    "NO": "NO",
    "HELP": "HELP",
    "THANK_YOU": "THANK_YOU",
    # Not a sign: the resting class that stops the classifier from firing on
    # idle hands. It deliberately maps to nothing.
    "NEUTRAL": "",
}


@lru_cache(maxsize=1)
def registry() -> dict[str, Any]:
    if not SIGN_REGISTRY.is_file():
        return {"canonical_signs": [], "signs": {}, "aliases": {}}
    return json.loads(SIGN_REGISTRY.read_text())


def canonical_from_dataset_label(label: str) -> str | None:
    """Model output → canonical sign ID (None for 'no sign')."""
    return DATASET_LABEL_MAP.get(label.strip().upper()) or None


def canonical_from_text(word: str) -> str | None:
    """A written word → canonical sign ID, or None when we have no such sign."""
    key = re.sub(r"[^A-Z ]", "", word.strip().upper()).strip()
    if not key:
        return None
    reg = registry()
    if key in reg["signs"]:
        return key
    alias = reg["aliases"].get(key)
    if alias:
        return alias
    return reg["aliases"].get(key.replace(" ", "_")) or None


def definition_entry(sign_id: str) -> dict[str, Any] | None:
    return registry()["signs"].get(sign_id)


def tokenize(text: str) -> list[dict[str, Any]]:
    """Split a sentence into playable / unplayable tokens.

    Multi-word signs win over single words ("thank you" → THANK_YOU), and any
    word we cannot map is returned explicitly as unsupported rather than being
    silently dropped or approximated with a different sign.
    """
    words = [w for w in re.split(r"[^A-Za-z']+", text) if w]
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(words):
        matched = False
        # Try the longest phrase first (up to 3 words).
        for span in (3, 2, 1):
            if i + span > len(words):
                continue
            phrase = " ".join(words[i : i + span])
            sign_id = canonical_from_text(phrase)
            if sign_id:
                entry = definition_entry(sign_id) or {}
                out.append(
                    {
                        "text": phrase,
                        "sign": sign_id,
                        "playable": bool(entry.get("verified")),
                        "reason": None
                        if entry.get("verified")
                        else entry.get("unavailable_reason")
                        or "No verified ISL reference for this sign.",
                        "file": entry.get("file"),
                        "durationMs": entry.get("durationMs", 0),
                    }
                )
                i += span
                matched = True
                break
        if not matched:
            out.append(
                {
                    "text": words[i],
                    "sign": None,
                    "playable": False,
                    "reason": "Not in the SIGNBRIDGE vocabulary.",
                    "file": None,
                    "durationMs": 0,
                }
            )
            i += 1
    return out
