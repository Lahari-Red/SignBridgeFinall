import { useCallback, useEffect, useRef, useState } from "react";
import { Header } from "@/components/Header";
import { ModeBanner } from "@/components/ModeBanner";
import { HearingPanel, type VocabEntry } from "@/components/HearingPanel";
import { AvatarBlock, type SignToken } from "@/components/AvatarBlock";
import { DeafPanel, type SessionRow } from "@/components/DeafPanel";
import { ConversationHistory, type HistoryItem } from "@/components/ConversationHistory";
import { useSignDefinition } from "@/components/avatar/VRMAvatar";
import { useBackendStatus } from "@/hooks/useBackendStatus";
import { useHandTracking, type HandFrame } from "@/hooks/useHandTracking";
import { useSocket, type Prediction, type TeachEvent } from "@/hooks/useSocket";
import { usePermission, useSpeechRecognition, useSpeechSynthesis } from "@/hooks/useSpeech";
import type { SignRegistry } from "@avatar/engine/signTypes";

/** Pause between consecutive signs so they do not run together. */
const INTER_SIGN_GAP_MS = 260;
/** How long an unsignable word is held on screen, so its reason can be read. */
const UNAVAILABLE_HOLD_MS = 1400;

const clock = () =>
  new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

export default function App() {
  const { status, error: backendError } = useBackendStatus();
  const asr = useSpeechRecognition("en-IN");
  const tts = useSpeechSynthesis();
  const cameraPerm = usePermission("camera");

  const [frame, setFrame] = useState<HandFrame | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [recognised, setRecognised] = useState<string[]>([]);
  const [session, setSession] = useState<SessionRow[]>([]);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [autoRead, setAutoRead] = useState(false);
  const nextId = useRef(0);

  const pushHistory = useCallback((h: Omit<HistoryItem, "id" | "at">) => {
    nextId.current += 1;
    setHistory((prev) => [{ ...h, id: nextId.current, at: clock() }, ...prev].slice(0, 12));
  }, []);

  /* ------------------------------------------------------------- ISL → text */

  const autoReadRef = useRef(autoRead);
  autoReadRef.current = autoRead;
  const speakRef = useRef(tts.speak);
  speakRef.current = tts.speak;

  const onPrediction = useCallback(
    (p: Prediction) => {
      setPrediction(p);
      if (!p.emit || !p.text) return;
      const word = p.text;
      setRecognised((prev) => [...prev, word]);
      nextId.current += 1;
      setSession((prev) =>
        [{ id: nextId.current, at: clock(), word, conf: p.confidence.toFixed(2) }, ...prev].slice(0, 12),
      );
      pushHistory({
        direction: "to-text",
        text: word,
        detail: `${p.confidence.toFixed(2)} confidence`,
        ok: true,
      });
      if (autoReadRef.current) speakRef.current(word);
    },
    [pushHistory],
  );

  /* --------------------------------------------------- teaching your own signs */

  const [teach, setTeach] = useState<TeachEvent | null>(null);
  const [taught, setTaught] = useState<Record<string, number>>({});

  const refreshTaught = useCallback(() => {
    void fetch("/api/personal")
      .then((r) => r.json())
      .then((d: { words: Record<string, number> }) => setTaught(d.words ?? {}))
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshTaught();
  }, [refreshTaught]);

  const onTeach = useCallback(
    (t: TeachEvent) => {
      setTeach(t);
      if (t.done) {
        refreshTaught();
        pushHistory({
          direction: "to-text",
          text: `Taught sign: ${t.word}`,
          detail: `${t.needed} takes recorded`,
          ok: true,
        });
      }
    },
    [pushHistory, refreshTaught],
  );

  const onSentence = useCallback(
    (p: Prediction) => {
      if (!p.sentence) return;
      pushHistory({ direction: "to-text", text: p.sentence, detail: "signed sentence", ok: true });
    },
    [pushHistory],
  );

  const socket = useSocket(onPrediction, onTeach, onSentence);

  const handleFrame = useCallback(
    (f: HandFrame) => {
      setFrame(f);
      socket.sendLandmarks(f.world, {
        handsImage: f.image, pose: f.pose, poseImage: f.poseImage,
        width: f.width, height: f.height, t: f.t,
      });
    },
    [socket],
  );
  const tracking = useHandTracking(handleFrame);

  /* ------------------------------------------------------------- text → ISL */

  const [registry, setRegistry] = useState<SignRegistry | null>(null);
  const [queue, setQueue] = useState<SignToken[]>([]);
  const [index, setIndex] = useState(-1);
  const [playToken, setPlayToken] = useState(0);
  const [lastSent, setLastSent] = useState("");
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    void fetch("/api/signs")
      .then((r) => r.json())
      .then(setRegistry)
      .catch(() => setRegistry(null));
  }, []);

  const current = index >= 0 ? queue[index] : undefined;
  const def = useSignDefinition(current?.playable ? current.file : null);

  const submitText = useCallback(
    async (text: string) => {
      try {
        const res = await fetch("/api/text-to-signs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        });
        const data = (await res.json()) as { tokens: SignToken[] };
        setQueue(data.tokens);
        setIndex(data.tokens.length ? 0 : -1);
        setPlayToken((n) => n + 1);
        setLastSent(text);
        const unsupported = data.tokens.filter((t) => !t.playable).map((t) => t.text);
        const generated = data.tokens.some((t) => t.generated);
        pushHistory({
          direction: "to-isl",
          text,
          detail: unsupported.length
            ? `not signed: ${unsupported.join(", ")}`
            : generated
              ? "generated motion, not a recorded sign"
              : `${data.tokens.length} ${data.tokens.length === 1 ? "sign" : "signs"}`,
          ok: unsupported.length === 0 && !generated,
        });
      } catch {
        pushHistory({ direction: "to-isl", text, detail: "the server did not answer", ok: false });
      }
    },
    [pushHistory],
  );

  // Advance the queue. Playable signs run for their real duration; a word that
  // cannot be signed is held long enough for its reason to be read.
  useEffect(() => {
    if (index < 0 || index >= queue.length) return;
    const token = queue[index];
    const hold = token.playable ? token.durationMs + INTER_SIGN_GAP_MS : UNAVAILABLE_HOLD_MS;
    timerRef.current = window.setTimeout(() => {
      setIndex((i) => (i + 1 < queue.length ? i + 1 : -1));
      setPlayToken((n) => n + 1);
    }, hold);
    return () => {
      if (timerRef.current) window.clearTimeout(timerRef.current);
    };
  }, [index, queue]);

  // A finalised transcript is submitted exactly once.
  useEffect(() => {
    if (!asr.finalText) return;
    void submitText(asr.finalText);
    asr.clearFinal();
  }, [asr, submitText]);

  // Captured signs first, then anything still without a reference — so the
  // gap in the vocabulary reads as the tail of the row, not a hole in it.
  const vocab: VocabEntry[] = registry
    ? [...registry.canonical_signs]
        .sort((a, b) => Number(registry.signs[b].verified) - Number(registry.signs[a].verified))
        .map((id) => {
          const entry = registry.signs[id];
          return {
            text: entry.gloss.toLowerCase().replace(/_/g, " "),
            sign: id,
            playable: entry.verified,
            title: entry.verified
              ? entry.source ?? "Captured from an ISLRTC reference video"
              : entry.unavailable_reason ?? "No verified reference — this word stays unsigned",
          };
        })
    : [];

  const offline = backendError !== null;

  return (
    <div className="flex min-h-full flex-col">
      <Header
        status={status}
        backendError={backendError}
        connected={socket.connected}
        cameraPerm={cameraPerm}
        cameraOn={tracking.cameraOn}
        asrSupported={asr.supported}
        listening={asr.listening}
        tracking={tracking.state}
      />

      <ModeBanner status={status} />

      <main className="grid grid-cols-1 items-start gap-[18px] px-6 min-[1100px]:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
        <HearingPanel
          asr={asr}
          vocab={vocab}
          offline={offline}
          lastSent={lastSent}
          onSubmit={submitText}
        >
          <AvatarBlock
            sign={def}
            playToken={playToken}
            queue={queue}
            index={index}
            showGuides
          />
        </HearingPanel>

        <DeafPanel
          status={status}
          tracking={tracking}
          frame={frame}
          cameraDenied={cameraPerm === "denied"}
          prediction={prediction}
          session={session}
          recognised={recognised}
          ttsSupported={tts.supported}
          speaking={tts.speaking}
          autoRead={autoRead}
          volume={tts.volume}
          onSpeak={() => tts.speak(recognised.join(" "))}
          onToggleAuto={() => setAutoRead((v) => !v)}
          onVolume={tts.setVolume}
          teach={teach}
          taught={taught}
          onTeach={socket.teach}
          onCancelTeach={socket.cancelTeach}
        />
      </main>

      <div className="px-6 pt-[18px]">
        <ConversationHistory
          items={history}
          onClear={() => {
            setHistory([]);
            setSession([]);
            setRecognised([]);
            setPrediction(null);
            socket.reset();
          }}
        />
      </div>

      <footer className="flex flex-wrap items-center gap-x-4 gap-y-2.5 px-6 pt-4 pb-5">
        <p className="text-[12px] text-on-bg-dim">
          Sign motion is derived from ISLRTC reference video. No sign is hand-authored, and no
          sign is guessed.
        </p>
      </footer>
    </div>
  );
}
