"""Word-level vocabulary for sentence translation.

Handles encoding text to integer IDs and decoding back, with special
tokens for padding, start-of-sequence, end-of-sequence and unknown words.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


class Vocabulary:
    """Map between words and integer IDs."""

    def __init__(self, word2idx: dict[str, int]):
        self.word2idx = word2idx
        self.idx2word = {i: w for w, i in word2idx.items()}
        self.pad_idx = word2idx[PAD]
        self.bos_idx = word2idx[BOS]
        self.eos_idx = word2idx[EOS]
        self.unk_idx = word2idx[UNK]

    def __len__(self) -> int:
        return len(self.word2idx)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        """Tokenise *text* and convert to integer IDs."""
        ids = [self.word2idx.get(w, self.unk_idx) for w in text.lower().split()]
        if add_bos:
            ids = [self.bos_idx] + ids
        if add_eos:
            ids = ids + [self.eos_idx]
        return ids

    def decode(self, ids, skip_special: bool = True) -> str:
        """Integer IDs back to a space-joined string."""
        words: list[str] = []
        for i in ids:
            i = int(i)
            w = self.idx2word.get(i, UNK)
            if skip_special and w in SPECIALS:
                if w == EOS:
                    break
                continue
            words.append(w)
        return " ".join(words)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.word2idx, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        return cls(json.loads(Path(path).read_text()))

    @classmethod
    def build(cls, sentences: list[str], min_freq: int = 1) -> Vocabulary:
        """Build vocabulary from a list of sentences."""
        counts: Counter[str] = Counter()
        for s in sentences:
            counts.update(s.lower().split())
        word2idx: dict[str, int] = {w: i for i, w in enumerate(SPECIALS)}
        for w, c in counts.most_common():
            if c >= min_freq:
                word2idx[w] = len(word2idx)
        return cls(word2idx)


def normalise_text(text: str) -> str:
    """Lower-case, drop punctuation (keeping in-word apostrophes and
    decimal points), and collapse whitespace."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    text = re.sub(r"[^a-z0-9'. ]+", " ", text)
    text = re.sub(r"(?<![a-z])'|'(?![a-z])", " ", text)
    return " ".join(text.split())


class SubwordVocab:
    """SentencePiece (unigram) subword vocabulary with the same interface
    as :class:`Vocabulary`. IDs 0-3 are pad/bos/eos/unk."""

    def __init__(self, model_path: str | Path):
        import sentencepiece as spm

        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=self.model_path)
        self.pad_idx = self.sp.pad_id()
        self.bos_idx = self.sp.bos_id()
        self.eos_idx = self.sp.eos_id()
        self.unk_idx = self.sp.unk_id()

    def __len__(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        ids = self.sp.encode(normalise_text(text))
        if add_bos:
            ids = [self.bos_idx] + ids
        if add_eos:
            ids = ids + [self.eos_idx]
        return ids

    def decode(self, ids, skip_special: bool = True) -> str:
        out: list[int] = []
        for i in ids:
            i = int(i)
            if i == self.eos_idx:
                break
            if i in (self.pad_idx, self.bos_idx):
                continue
            out.append(i)
        return self.sp.decode(out)

    @classmethod
    def train(cls, sentences: list[str], model_prefix: str | Path,
              vocab_size: int) -> SubwordVocab:
        import io as _io
        import sentencepiece as spm

        model = _io.BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter([normalise_text(s) for s in sentences]),
            model_writer=model,
            vocab_size=vocab_size,
            model_type="unigram",
            character_coverage=1.0,
            pad_id=0, bos_id=1, eos_id=2, unk_id=3,
            hard_vocab_limit=False,
            minloglevel=2,
        )
        path = Path(f"{model_prefix}.model")
        path.write_bytes(model.getvalue())
        return cls(path)


def load_vocab(models_dir: str | Path, tokenizer: str,
               vocab_file: str = "") -> Vocabulary | SubwordVocab:
    """Load whichever vocabulary the config says the model was trained with.
    *vocab_file* (relative to the repo root) overrides the default location."""
    models_dir = Path(models_dir)
    if vocab_file:
        path = Path(vocab_file)
        if not path.is_absolute():
            path = models_dir.parent / path
        return SubwordVocab(path) if tokenizer == "spm" else Vocabulary.load(path)
    if tokenizer == "spm":
        return SubwordVocab(models_dir / "spm_seq2seq.model")
    return Vocabulary.load(models_dir / "vocab_seq2seq.json")
