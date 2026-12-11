"""Synthetic continuous ISL sentences stitched from real ISL word clips.

Following PoseStitch-SLT (Joshi et al. 2025, the iSign authors): English
sentences are generated from templates over a word vocabulary, and the
landmark clips of each word — signed by real ISL signers — are trimmed and
joined into one continuous sequence. This gives the translation model what
iSign lacks: many examples of each word inside different sentences, with
word boundaries implicitly known. Indian Sign Language data only:
INCLUDE (isolated words, ~7 Deaf signers) and iSign's single-word clips.

Sentences are generated on the fly, so every epoch sees new combinations.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seqdata import BODY_DIM, FEATURE_DIM, SplitData  # noqa: E402
from vocab import normalise_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
P_L_WRIST, P_R_WRIST = 15, 16

# INCLUDE folder labels that name more than one word, or carry notes.
INCLUDE_ALIASES = {
    "big large": ["big", "large"], "small little": ["small", "little"],
    "street or road": ["street", "road"], "store or shop": ["shop", "store"],
    "you plural": ["you"], "ex monsoon": ["monsoon"], "race ethnicity": ["race"],
    "cell phone": ["phone", "cell phone", "mobile"], "t shirt": ["t shirt"],
    "train ticket": ["ticket", "train ticket"], "mean": ["mean"],
}


def include_words(label: str) -> list[str]:
    key = normalise_text(re.sub(r"[()]", " ", label))
    return INCLUDE_ALIASES.get(key, [key])


# ---------------------------------------------------------------- clips

def wrist_motion(clip: np.ndarray) -> float:
    body = clip[:, :BODY_DIM].reshape(-1, 33, 3)
    idx = np.flatnonzero(np.abs(body).sum((1, 2)) > 0)
    if len(idx) < 3:
        return 0.0
    w = body[idx][:, [P_L_WRIST, P_R_WRIST], :2].reshape(len(idx), -1)
    return float(np.abs(np.diff(w, axis=0)).sum(1).mean())


def trim_active(clip: np.ndarray, reach: float = 0.15, pad: int = 1) -> np.ndarray:
    """Drop the rest pose before and after the sign (hands near where they
    started), as dictionary-stitching methods do."""
    body = clip[:, :BODY_DIM].reshape(-1, 33, 3)
    idx = np.flatnonzero(np.abs(body).sum((1, 2)) > 0)
    if len(idx) < 4:
        return clip
    w = body[idx][:, [P_L_WRIST, P_R_WRIST], :2]
    rest_a, rest_b = w[:2].mean(0), w[-2:].mean(0)
    far = (np.linalg.norm(w - rest_a, axis=-1).max(1) > reach) & \
          (np.linalg.norm(w - rest_b, axis=-1).max(1) > reach)
    act = idx[far]
    if len(act) < 3:
        return clip
    return clip[max(0, act[0] - pad): act[-1] + pad + 1]


class WordBank:
    """word -> list of trimmed clips, per split ('train' / 'test')."""

    def __init__(self, include_dir: Path, isign_dir: Path, isign_min_motion: float = 0.06):
        self.clips: dict[str, dict[str, list[np.ndarray]]] = {"train": {}, "test": {}}
        self.source: dict[str, str] = {}
        self._load_include(include_dir)
        self._load_isign_words(isign_dir, isign_min_motion)

    def _add(self, split: str, word: str, clip: np.ndarray, src: str) -> None:
        self.clips[split].setdefault(word, []).append(clip)
        self.source.setdefault(word, src)

    def _load_include(self, d: Path) -> None:
        meta = np.load(d / "include_meta.npz")
        feats = np.load(d / "include_feats.npy", mmap_mode="r")
        off, uids, texts = meta["offsets"], meta["uid"], meta["text"]
        # Signer-approximate split: within each word folder, videos come in
        # runs of consecutive recording numbers (one signer's repetitions);
        # the last two runs of every word are held out as unseen signers.
        by_label: dict[str, list[tuple[int, int]]] = {}
        texts = list(texts)
        for i, u in enumerate(uids):
            parts = str(u).split("__")
            if texts[i] == "extra" and len(parts) >= 3:
                # "<Category>/<n. word>/Extra/<file>": extra takes of that word
                texts[i] = re.sub(r"^\s*\d+\s*[.)]?\s*", "", parts[-3]).strip().lower()
        for i, (u, t) in enumerate(zip(uids, texts)):
            m = re.findall(r"(\d+)", str(u).split("__")[-1])
            n = int(m[-1]) if m else 0
            n = n + 10000 if n < 1000 else n  # camera counter wrapped past 9999
            by_label.setdefault(str(t), []).append((n, i))
        for label, items in by_label.items():
            items.sort()
            runs, last = [], None
            for n, i in items:
                if last is None or n - last > 2:
                    runs.append([])
                runs[-1].append(i)
                last = n
            held = set(k for k in range(len(runs)) if k >= len(runs) - 2) if len(runs) >= 4 else set()
            for k, run in enumerate(runs):
                split = "test" if k in held else "train"
                for i in run:
                    clip = trim_active(np.asarray(feats[off[i]: off[i + 1]], np.float32))
                    for w in include_words(label):
                        self._add(split, w, clip, "include")

    def _load_isign_words(self, d: Path, min_motion: float) -> None:
        sd = SplitData(d, "train")
        for i, t in enumerate(sd.text):
            w = normalise_text(t)
            if not w or " " in w:
                continue
            clip = sd.clip(i)
            m = wrist_motion(clip)
            if len(clip) < 6 or m < min_motion or m > 0.5:
                continue
            self._add("train", w, trim_active(clip), self.source.get(w, "isign"))

    def words(self, split: str) -> set[str]:
        return set(self.clips[split])


# ------------------------------------------------------------ templates

PRON = ["i", "you", "he", "she", "we", "they"]
BE = {"i": "am", "you": "are", "he": "is", "she": "is", "we": "are", "they": "are"}
PEOPLE = ["mother", "father", "son", "daughter", "brother", "sister", "friend", "baby", "man",
          "woman", "boy", "girl", "child", "family", "grandfather", "grandmother", "husband",
          "wife", "neighbour", "king", "queen", "president", "player", "adult", "parent"]
JOBS = ["teacher", "student", "lawyer", "doctor", "patient", "waiter", "secretary", "priest",
        "police", "soldier", "artist", "author", "manager", "reporter", "actor"]
PLACES = ["school", "market", "hospital", "office", "house", "city", "park", "library",
          "temple", "bank", "restaurant", "university", "court", "shop", "street", "ground",
          "train station", "india"]
TIMES = ["today", "tomorrow", "yesterday", "morning", "afternoon", "evening", "night",
         "sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]
ADJ = ["happy", "sad", "sick", "healthy", "rich", "poor", "tall", "short", "big", "small",
       "hot", "cold", "warm", "good", "bad", "beautiful", "ugly", "new", "old", "young",
       "strong", "weak", "fast", "slow", "clean", "dirty", "heavy", "light", "loud", "quiet",
       "famous", "deaf", "blind", "expensive", "cheap", "nice", "cool", "wet", "dry", "soft",
       "hard", "long", "high", "low", "thick", "thin", "dead", "alive"]
OBJ = ["book", "pen", "pencil", "bag", "phone", "car", "bus", "key", "money", "gift", "box",
       "table", "chair", "bed", "door", "window", "clock", "lamp", "fan", "computer", "laptop",
       "camera", "television", "radio", "shirt", "dress", "hat", "shoes", "ball", "letter",
       "paper", "newspaper", "medicine", "ticket", "bicycle", "train", "plane", "boat", "truck"]
ANIMALS = ["dog", "cat", "fish", "bird", "cow", "mouse", "horse"]
COLOURS = ["red", "green", "blue", "yellow", "brown", "pink", "orange", "black", "white", "grey"]
GREET = ["hello", "how are you", "good morning", "good afternoon", "good evening",
         "good night", "thank you", "alright", "pleased"]
VERB_OBJ = ["read", "write", "take", "find", "make", "see", "watch", "look", "call"]
VERB_INTRANS = ["run", "walk", "work", "talk", "learn", "stand", "eat"]


class TemplateGenerator:
    """English sentence + the sequence of signs, using only signable words.

    Signs keep English order (PoseStitch-SLT found same-order stitching best
    on iSign) and drop words ISL does not sign (articles, forms of "be",
    "to", "of"). Each word list is filtered to words the bank can sign.
    """

    def __init__(self, bank_words: set[str], rng: np.random.Generator):
        self.rng = rng
        f = lambda xs: [x for x in xs if x in bank_words]  # noqa: E731
        self.pron, self.people, self.jobs = f(PRON), f(PEOPLE), f(JOBS)
        self.places, self.times, self.adj = f(PLACES), f(TIMES), f(ADJ)
        self.obj, self.animals, self.colours = f(OBJ), f(ANIMALS), f(COLOURS)
        self.greet, self.vobj, self.vint = f(GREET), f(VERB_OBJ), f(VERB_INTRANS)
        self.has = {w: w in bank_words for w in ("go", "went", "where", "what", "when", "why",
                                                 "has", "and", "with", "here", "please",
                                                 "sorry", "yes", "no", "that", "her")}
        self.templates = [t for t in (
            self.t_pron_adj, self.t_person_adj, self.t_person_job, self.t_go_place,
            self.t_where, self.t_obj_colour, self.t_greet_person, self.t_person_verb_obj,
            self.t_person_verb, self.t_has_animal, self.t_what_time, self.t_adj_noun,
            self.t_person_and_person, self.t_yes_no, self.t_please_obj) if t() is not None]

    def c(self, xs):
        return xs[self.rng.integers(len(xs))]

    def subj(self):
        """(english subject, sign, is_pronoun)"""
        if self.pron and self.rng.random() < 0.5:
            p = self.c(self.pron)
            return p, p, True
        n = self.c(self.people + self.jobs)
        return "the " + n, n, False

    def t_pron_adj(self):
        if not (self.pron and self.adj):
            return None
        p, a = self.c(self.pron), self.c(self.adj)
        return f"{p} {BE[p]} {a}", [p, a]

    def t_person_adj(self):
        if not (self.people and self.adj):
            return None
        n, a = self.c(self.people + self.animals), self.c(self.adj)
        return f"the {n} is {a}", [n, a]

    def t_person_job(self):
        if not (self.jobs and (self.people or self.pron)):
            return None
        s, sign, pron = self.subj()
        j = self.c(self.jobs)
        be = BE[s] if pron else "is"
        if s in ("we", "they"):
            return f"{s} are {j}s", [sign, j]
        art = "an" if j[0] in "aeiou" else "a"
        return f"{s} {be} {art} {j}", [sign, j]

    def t_go_place(self):
        if not (self.places and self.has["go"]):
            return None
        s, sign, pron = self.subj()
        pl = self.c(self.places)
        t = self.c(self.times) if self.times and self.rng.random() < 0.6 else None
        dest = pl if pl == "india" else f"the {pl}"
        if t == "yesterday" and self.has["went"]:
            return f"{s} went to {dest} yesterday", [sign, "went", pl, t]
        verb = "go" if pron and s not in ("he", "she") else "goes"
        verb_sign = "go"
        if t in ("tomorrow",):
            eng = f"{s} will go to {dest} tomorrow"
        elif t:
            eng = f"{s} {verb} to {dest} on {t}" if t.endswith("day") and t not in ("today",) else f"{s} {verb} to {dest} {t}" if t in ("today",) else f"{s} {verb} to {dest} in the {t}" if t in ("morning", "afternoon", "evening") else f"{s} {verb} to {dest} at {t}"
        else:
            eng = f"{s} {verb} to {dest}"
        signs = [sign, verb_sign, pl] + ([t] if t else [])
        if t and self.rng.random() < 0.3:  # ISL often puts time first
            signs = [t] + signs[:-1]
        return eng, signs

    def t_where(self):
        if not self.has["where"]:
            return None
        n = self.c(self.places + self.obj + self.people)
        return f"where is the {n}", [n, "where"] if self.rng.random() < 0.5 else ["where", n]

    def t_obj_colour(self):
        if not (self.obj and self.colours):
            return None
        o, col = self.c(self.obj + self.animals), self.c(self.colours)
        return f"the {o} is {col}", [o, col]

    def t_greet_person(self):
        if not self.greet:
            return None
        g = self.c(self.greet)
        if self.rng.random() < 0.6 and (self.people or self.jobs):
            n = self.c(self.people + self.jobs)
            return f"{g} {n}", [g, n]
        return g, [g]

    def t_person_verb_obj(self):
        if not (self.vobj and self.obj):
            return None
        s, sign, pron = self.subj()
        v, o = self.c(self.vobj), self.c(self.obj)
        v3 = v if (pron and s not in ("he", "she")) else v + "s"
        return f"{s} {v3} the {o}", [sign, o, v] if self.rng.random() < 0.3 else [sign, v, o]

    def t_person_verb(self):
        if not self.vint:
            return None
        s, sign, pron = self.subj()
        v = self.c(self.vint)
        v3 = v if (pron and s not in ("he", "she")) else v + "s"
        t = self.c(self.times) if self.times and self.rng.random() < 0.4 else None
        return (f"{s} {v3} {t}" if t in ("today", "tomorrow", "yesterday") else f"{s} {v3}"), \
            [sign, v] + ([t] if t in ("today", "tomorrow", "yesterday") else [])

    def t_has_animal(self):
        if not (self.has["has"] and self.animals + self.obj):
            return None
        n = self.c(self.people + self.jobs) if self.people else None
        if not n:
            return None
        o = self.c(self.animals + self.obj)
        return f"the {n} has a {o}", [n, "has", o]

    def t_what_time(self):
        if not self.has["what"]:
            return None
        if "time" in self.times + ["time"] and self.rng.random() < 0.5:
            return "what is the time", ["what", "time"]
        n = self.c(self.obj + self.animals)
        return f"what is that {n}" if self.has["that"] else f"what {n}", ["what", n]

    def t_adj_noun(self):
        if not (self.adj and self.people + self.obj):
            return None
        a, n = self.c(self.adj), self.c(self.people + self.obj + self.animals)
        return f"the {a} {n}", [a, n] if self.rng.random() < 0.5 else [n, a]

    def t_person_and_person(self):
        if not (self.has["and"] and len(self.people) > 1):
            return None
        a, b = self.c(self.people), self.c(self.people)
        if self.adj and self.rng.random() < 0.5:
            x = self.c(self.adj)
            return f"the {a} and the {b} are {x}", [a, "and", b, x]
        return f"the {a} and the {b}", [a, "and", b]

    def t_yes_no(self):
        if not (self.has["yes"] and self.has["no"]):
            return None
        w = "yes" if self.rng.random() < 0.5 else "no"
        if self.adj and self.pron and self.rng.random() < 0.6:
            p, a = self.c(self.pron), self.c(self.adj)
            return f"{w} {p} {BE[p]} {a}", [w, p, a]
        return w, [w]

    def t_please_obj(self):
        if not (self.has["please"] and self.obj):
            return None
        o = self.c(self.obj)
        v = self.c(self.vobj) if self.vobj else None
        return (f"please {v} the {o}", ["please", v, o]) if v else (f"{o} please", [o, "please"])

    def sample(self) -> tuple[str, list[str]]:
        return self.c(self.templates)()


# --------------------------------------------------------------- stitch

def resample(clip: np.ndarray, factor: float) -> np.ndarray:
    n = max(3, int(round(len(clip) * factor)))
    idx = np.clip(np.round(np.linspace(0, len(clip) - 1, n)).astype(int), 0, len(clip) - 1)
    return clip[idx]


def transition(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """n linearly interpolated frames from a to b, per block present in both."""
    out = np.zeros((n, FEATURE_DIM), np.float32)
    for s, e in ((0, BODY_DIM), (BODY_DIM, BODY_DIM + 63), (BODY_DIM + 63, FEATURE_DIM)):
        if np.abs(a[s:e]).sum() > 0 and np.abs(b[s:e]).sum() > 0:
            for k in range(n):
                t = (k + 1) / (n + 1)
                out[k, s:e] = (1 - t) * a[s:e] + t * b[s:e]
    return out


ROBUST = False  # set by train_seq2seq --robust: a learner pauses between words


def stitch(clips: list[np.ndarray], rng: np.random.Generator, max_frames: int = 240) -> np.ndarray:
    parts = []
    for k, c in enumerate(clips):
        c = resample(c, rng.uniform(0.85, 1.15))
        if parts:
            gap = int(rng.integers(2, 12)) if ROBUST else int(rng.integers(2, 5))
            parts.append(transition(parts[-1][-1], c[0], gap))
        parts.append(c)
    return np.concatenate(parts)[:max_frames].astype(np.float32)


class StitchedSentences:
    """Endless supply of (features, english) pairs for one split."""

    def __init__(self, bank: WordBank, split: str, seed: int = 0):
        self.bank, self.split = bank, split
        self.rng = np.random.default_rng(seed)
        # iSign-only words (mostly verbs and question words) have no held-out
        # signers, so test sentences borrow their training clips; every
        # INCLUDE word in a test sentence comes from unseen signers.
        self.borrow = {w for w in bank.words("train") if bank.source.get(w) == "isign"}
        words = bank.words(split) | (self.borrow if split != "train" else set())
        self.gen = TemplateGenerator(words, self.rng)

    def pool(self, word: str):
        got = self.bank.clips[self.split].get(word)
        if got is None and word in self.borrow:
            got = self.bank.clips["train"].get(word)
        return got

    def random_words(self) -> tuple[str, list[str]]:
        """1-4 signable words in random order, target = the words themselves:
        teaches each sign on its own instead of template patterns."""
        if not hasattr(self, "_vocab"):
            self._vocab = sorted(w for w in self.bank.words(self.split) | self.borrow
                                 if re.fullmatch(r"[a-z' ]+", w) and (
                                     self.bank.source.get(w) == "include"
                                     or len(self.bank.clips["train"].get(w, [])) >= 2))
        n = int(self.rng.choice([1, 1, 2, 2, 3, 4]))
        ws = [self._vocab[i] for i in self.rng.choice(len(self._vocab), n, replace=False)]
        return " ".join(ws), ws

    def sample(self, random_share: float = 0.5) -> tuple[np.ndarray, str, list[str]]:
        while True:
            eng, signs = self.random_words() if self.rng.random() < random_share else self.gen.sample()
            pools = [self.pool(s) for s in signs]
            if all(pools):
                clips = [p[self.rng.integers(len(p))] for p in pools]
                return stitch(clips, self.rng), eng, signs
