import { useCallback, useEffect, useRef, useState } from "react";
import { Button, GroupLabel, Inset } from "./Panel";

/** One recorded dataset clip, as returned by /api/reference/<word>. */
type RefFrame = { body: number[][] | null; left: number[][] | null; right: number[][] | null };
type Reference = { word: string; fps: number; frames: RefFrame[]; clip: number; clips: number; source: string };

type PracticeSentence = { text: string; signs: string[] };
type PracticeWord = { word: string; accuracy: number | null; clips: number | null };
type Practice = { sentences: PracticeSentence[]; words: PracticeWord[]; model: string };

/** Frames tagged with the word being signed, so the player can caption them. */
type Timeline = { frames: RefFrame[]; word: string[]; fps: number; source: string };

const BONES: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
];
const FINGERS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
/** Wrist-to-middle-knuckle distance, in shoulder widths (the hand unit). */
const HAND_SCALE = 0.26;

const cache = new Map<string, Promise<Reference | null>>();
function fetchReference(word: string): Promise<Reference | null> {
  if (!cache.has(word)) {
    const p = fetch(`/api/reference/${encodeURIComponent(word)}`)
      .then((r) => (r.ok ? (r.json() as Promise<Reference>) : null))
      .catch(() => null)
      .then((ref) => { if (!ref) cache.delete(word); return ref; }); // retry later, e.g. backend still loading
    cache.set(word, p);
  }
  return cache.get(word)!;
}

async function buildTimeline(signs: string[]): Promise<Timeline | null> {
  const refs = await Promise.all(signs.map(fetchReference));
  const frames: RefFrame[] = [];
  const word: string[] = [];
  let source = "";
  refs.forEach((ref, i) => {
    if (!ref) return;
    source = source || ref.source;
    if (frames.length) {
      // A short hold between words, as a signer pauses before the next sign.
      const last = frames[frames.length - 1];
      for (let k = 0; k < 4; k++) { frames.push(last); word.push(signs[i - 1]); }
    }
    ref.frames.forEach((f) => { frames.push(f); word.push(signs[i]); });
  });
  if (!frames.length) return null;
  const tail = frames[frames.length - 1];
  for (let k = 0; k < 8; k++) { frames.push(tail); word.push(""); }
  return { frames, word, fps: refs.find(Boolean)?.fps ?? 12.5, source };
}

function draw(ctx: CanvasRenderingContext2D, f: RefFrame, w: number, h: number, mirror: boolean) {
  ctx.fillStyle = "#16202B";                  // dark backdrop: grey lines vanished on the beige card
  ctx.fillRect(0, 0, w, h);
  if (!f.body) return;
  const s = h / 3.1;                          // body spans roughly y = -0.7 .. 1.6 shoulder widths
  const sx = mirror ? -s : s;
  const X = (x: number) => w / 2 + x * sx;
  const Y = (y: number) => 0.28 * h + y * s;
  const b = f.body;
  ctx.lineWidth = Math.max(3, h / 70);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#F6F4EE";
  ctx.beginPath();
  for (const [a, c] of BONES) { ctx.moveTo(X(b[a][0]), Y(b[a][1])); ctx.lineTo(X(b[c][0]), Y(b[c][1])); }
  ctx.stroke();
  // neck and head
  const nx = (b[11][0] + b[12][0]) / 2, ny = (b[11][1] + b[12][1]) / 2;
  ctx.beginPath();
  ctx.moveTo(X(nx), Y(ny));
  ctx.lineTo(X(b[0][0]), Y(b[0][1] + 0.27));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(X(b[0][0]), Y(b[0][1] + 0.05), 0.22 * s, 0, Math.PI * 2);
  ctx.stroke();
  // hands at the pose wrists (signer's left = pose 15, right = pose 16)
  for (const [side, wrist, colour] of [["left", 15, "#F28C28"], ["right", 16, "#6FA8FF"]] as const) {
    const hand = f[side];
    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    const wx = X(b[wrist][0]), wy = Y(b[wrist][1]);
    if (!hand) { ctx.beginPath(); ctx.arc(wx, wy, 0.05 * s, 0, Math.PI * 2); ctx.fill(); continue; }
    ctx.lineWidth = Math.max(2, h / 120);
    ctx.beginPath();
    for (const [a, c] of FINGERS) {
      ctx.moveTo(wx + hand[a][0] * HAND_SCALE * sx, wy + hand[a][1] * HAND_SCALE * s);
      ctx.lineTo(wx + hand[c][0] * HAND_SCALE * sx, wy + hand[c][1] * HAND_SCALE * s);
    }
    ctx.stroke();
    for (const tip of [4, 8, 12, 16, 20]) {
      ctx.beginPath();
      ctx.arc(wx + hand[tip][0] * HAND_SCALE * sx, wy + hand[tip][1] * HAND_SCALE * s, 0.025 * s, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.lineWidth = Math.max(2, h / 90);
  }
}

/** Replays recorded dataset landmarks as a stick figure. Nothing here is generated. */
function SkeletonPlayer({ timeline, mirror, speed }: { timeline: Timeline | null; mirror: boolean; speed: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [caption, setCaption] = useState("");
  useEffect(() => {
    const el = canvas.current;
    if (!el || !timeline) return;
    const ctx = el.getContext("2d");
    if (!ctx) return;
    let raf = 0, start = performance.now(), lastWord = "";
    const step = (now: number) => {
      const i = Math.floor(((now - start) / 1000) * timeline.fps * speed) % timeline.frames.length;
      draw(ctx, timeline.frames[i], el.width, el.height, mirror);
      if (timeline.word[i] !== lastWord) { lastWord = timeline.word[i]; setCaption(lastWord); }
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [timeline, mirror, speed]);
  return (
    <div className="relative bg-field border border-line">
      <canvas ref={canvas} width={360} height={300} className="block w-full h-auto" />
      {caption && (
        <span className="absolute left-2 top-2 bg-accent text-ink text-[12px] font-semibold px-1.5 py-0.5">
          {caption}
        </span>
      )}
      {!timeline && (
        <p className="absolute inset-0 flex items-center justify-center text-[13px] text-ink-body px-4 text-center">
          Pick a sentence or a word to see how it was signed in the dataset.
        </p>
      )}
    </div>
  );
}

function pct(a: number | null | undefined) {
  return a == null ? "—" : `${Math.round(a * 100)}%`;
}

/** Practice list for sign -> speech: real recordings to copy, with measured odds. */
export function PracticeCard() {
  const [data, setData] = useState<Practice | null>(null);
  const [timeline, setTimeline] = useState<Timeline | null>(null);
  const [current, setCurrent] = useState<string>("");
  const [mirror, setMirror] = useState(true);
  const [speed, setSpeed] = useState(0.6);
  const [showWords, setShowWords] = useState(false);

  useEffect(() => {
    void fetch("/api/practice").then((r) => r.json()).then(setData).catch(() => setData(null));
  }, []);

  const play = useCallback((label: string, signs: string[]) => {
    setCurrent(label);
    void buildTimeline(signs).then(setTimeline);
  }, []);

  const acc = new Map((data?.words ?? []).map((w) => [w.word, w]));
  const odds = (signs: string[]) => {
    const xs = signs.map((s) => acc.get(s)?.accuracy).filter((x): x is number => x != null);
    return xs.length ? xs.reduce((p, x) => p * x, 1) : null;
  };

  return (
    <Inset>
      <GroupLabel>Practice — copy the dataset signer</GroupLabel>
      <p className="mt-[7px] text-[13px] leading-[1.5] text-ink-body">
        The reader was trained on these recordings. Sign the words in order without
        lowering your hands between them, then rest for a second. Percentages are the
        model's measured accuracy on dataset signers it never saw — your odds will be
        lower until your sign looks like the recording.
      </p>
      <div className="mt-2.5 grid grid-cols-1 gap-3 min-[720px]:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div>
          <SkeletonPlayer timeline={timeline} mirror={mirror} speed={speed} />
          <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[12px] text-ink-body">
            {current && <span className="font-semibold text-ink">{current}</span>}
            {timeline && <span>{timeline.source} — replayed, not generated</span>}
          </div>
          <div className="mt-1.5 flex flex-wrap items-center gap-2">
            <Button onClick={() => setMirror((m) => !m)} title="Show it as you see yourself in the camera">
              {mirror ? "Mirror: on" : "Mirror: off"}
            </Button>
            <Button onClick={() => setSpeed((s) => (s >= 1 ? 0.4 : s + 0.3))}>Speed {speed.toFixed(1)}×</Button>
            <Button onClick={() => setShowWords((v) => !v)}>{showWords ? "Sentences" : "Single words"}</Button>
          </div>
        </div>
        <div className="max-h-[360px] overflow-y-auto pr-1">
          {!data && <p className="text-[13px] text-ink-body">Loading the practice list…</p>}
          {data && !showWords && (
            <ul className="flex flex-col gap-1">
              {data.sentences.map((s) => (
                <li key={s.text}>
                  <button
                    type="button"
                    onClick={() => play(s.text, s.signs)}
                    className={`w-full text-left border px-2.5 py-1.5 text-[13.5px] leading-[1.35] ${
                      current === s.text ? "border-ink bg-surface" : "border-line bg-field hover:border-line-bright"}`}
                  >
                    <span className="font-semibold text-ink">{s.text}</span>
                    <span className="block text-[12px] text-ink-body">
                      sign: {s.signs.join(" → ")} · dataset signers {pct(odds(s.signs))}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
          {data && showWords && (
            <ul className="flex flex-wrap gap-1.5">
              {data.words.map((w) => (
                <li key={w.word}>
                  <button
                    type="button"
                    onClick={() => play(w.word, [w.word])}
                    className={`border px-2 py-1 text-[13px] ${
                      current === w.word ? "border-ink bg-surface" : "border-line bg-field hover:border-line-bright"}`}
                    title={w.clips ? `${w.clips} held-out clips` : undefined}
                  >
                    {w.word} <span className="text-ink-body">{pct(w.accuracy)}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </Inset>
  );
}
