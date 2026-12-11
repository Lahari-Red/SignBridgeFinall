import { useEffect, useState } from "react";
import { Button, GroupLabel, Inset, Panel } from "./Panel";
import { CameraMirror } from "./CameraMirror";
import { PracticeCard } from "./Practice";
import type { HandFrame, useHandTracking } from "@/hooks/useHandTracking";
import type { Prediction, TeachEvent } from "@/hooks/useSocket";
import type { BackendStatus } from "@/hooks/useBackendStatus";

export type SessionRow = { id: number; at: string; word: string; conf: string };

/** Where a reading came from, stated plainly so a guess never looks like a verified match. */
const MODE_LABEL: Record<string, string> = {
  stream: "Live continuous reader",
  yours: "Your recorded sign",
  free: "ISL dataset model",
  word: "ISL dataset model, single word",
  guess: "Nearest ISL sign by arm path",
  unsure: "Unsure guess — low confidence",
  list: "Sentence list",
};

/** Confidence, printed. Indigo is reserved for measured values; the vermilion
 *  tick is the cut-off. No glow, no pulse, no inflation. */
function PredictionCard({
  trained, prediction,
}: {
  trained: boolean; prediction: Prediction | null;
}) {
  if (!trained) {
    return (
      <Inset>
        <GroupLabel>Reading your signs</GroupLabel>
        <p className="mt-[7px] text-[20px] leading-[1.2] font-bold tracking-[-.01em]">
          Nothing is being read.
        </p>
        <p className="mt-2 text-[13px] leading-[1.5] text-ink-body">
          There is no classifier in this build, so it produces nothing here — not a guess,
          not a placeholder, not a canned example.
        </p>
        <p className="mt-2.5 border-t border-line pt-2.5 text-[12.5px] leading-[1.5] text-ink-body">
          Your hands are tracked and streamed for real. This panel switches on when a
          model is trained.
        </p>
      </Inset>
    );
  }

  const source = prediction?.mode ? MODE_LABEL[prediction.mode] ?? prediction.mode : null;
  return (
    <Inset>
      <GroupLabel>Reading your signs</GroupLabel>
      {prediction ? (
        <>
          <p className="mt-1.5 text-[38px] leading-none font-extrabold tracking-[-.02em]">
            {prediction.label.toLowerCase().replace(/_/g, " ")}
          </p>
          <div className="relative mt-3.5 h-2.5 bg-line">
            <div
              className="absolute inset-y-0 left-0 bg-data"
              style={{ width: `${Math.round(prediction.confidence * 100)}%` }}
            />
            <div
              className="absolute -top-[5px] -bottom-[5px] w-0.5 bg-live"
              style={{ left: `${prediction.threshold * 100}%` }}
            />
          </div>
          <div className="mt-2 flex flex-wrap gap-x-[18px] gap-y-1.5 text-[12.5px] text-ink-body">
            <span>confidence <span className="font-bold text-ink">{prediction.confidence.toFixed(2)}</span></span>
            <span>threshold <span className="font-bold text-ink">{prediction.threshold.toFixed(2)}</span></span>
          </div>
          {source && (
            <div className="mt-[11px] border-t border-line pt-[11px] text-[12.5px] text-ink-body">
              {prediction.stable ? "Read by: " : "Closest was: "}
              <span className="font-semibold text-ink">{source}</span>
            </div>
          )}
        </>
      ) : (
        <p className="mt-[7px] text-[13px] leading-[1.5] text-ink-body">
          Sign once, then rest your hands for a second.
        </p>
      )}
    </Inset>
  );
}

/** Record the user's own sign for a word, in the app, so it can be read back. */
function TeachCard({
  teach, taught, cameraOn, onTeach, onCancel,
}: {
  teach: TeachEvent | null; taught: Record<string, number>; cameraOn: boolean;
  onTeach: (word: string) => void; onCancel: () => void;
}) {
  const [word, setWord] = useState("");
  const active = teach?.active === true && !teach.done;
  const known = Object.entries(taught);

  if (active && teach) {
    return (
      <Inset>
        <GroupLabel>Teaching your sign</GroupLabel>
        <p className="mt-1.5 text-[20px] leading-[1.2] font-bold tracking-[-.01em]">
          Sign “{teach.word}” now
        </p>
        <div className="mt-2.5 flex items-center gap-2 text-[12.5px] text-ink-body">
          <span className="flex gap-[3px]" aria-hidden>
            {Array.from({ length: teach.needed }, (_, i) => (
              <span key={i} className={`size-[11px] ${i < teach.count ? "bg-data" : "bg-line"}`} />
            ))}
          </span>
          <span>{teach.count} of {teach.needed} takes</span>
        </div>
        <p className="mt-2 text-[13px] leading-[1.5] text-ink-body">{teach.message}</p>
        <Button className="mt-2.5" onClick={onCancel}>Cancel</Button>
      </Inset>
    );
  }

  return (
    <Inset>
      <GroupLabel>Teach it your sign</GroupLabel>
      <p className="mt-[7px] text-[13px] leading-[1.5] text-ink-body">
        Type a word, then sign it a few times. From then on that motion is read as
        <span className="font-semibold text-ink"> your recorded sign</span> — labelled that way,
        not presented as the ISL dataset sign.
      </p>
      <form
        className="mt-2.5 flex flex-wrap gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          const w = word.trim();
          if (w) { onTeach(w); setWord(""); }
        }}
      >
        <input
          value={word}
          onChange={(e) => setWord(e.target.value)}
          placeholder="e.g. mother"
          maxLength={40}
          aria-label="Word to teach"
          className="h-11 min-w-0 flex-1 rounded-[2px] border-[1.5px] border-line-bright bg-field px-3 text-[14.5px] text-ink"
        />
        <Button tone="primary" type="submit" disabled={!cameraOn || !word.trim()}
          title={cameraOn ? undefined : "Start the camera first"}>
          Teach
        </Button>
      </form>
      {teach?.done && (
        <p className="mt-2 text-[12.5px] leading-[1.45] text-ink-body">{teach.message}</p>
      )}
      {!cameraOn && (
        <p className="mt-2 text-[12.5px] leading-[1.45] text-ink-body">Start the camera to teach a sign.</p>
      )}
      {known.length > 0 && (
        <p className="mt-2 border-t border-line pt-2 text-[12.5px] leading-[1.5] text-ink-body">
          Your signs: {known.map(([w, n]) => `${w} (${n})`).join(", ")}
        </p>
      )}
      <TrainOnMySigns refreshKey={teach?.done ? teach.word : ""} />
    </Inset>
  );
}

type FinetuneStatus = { state: string; message: string; takes?: Record<string, number> };

/** Fine-tune the live reader on the takes recorded above, then it reloads itself. */
function TrainOnMySigns({ refreshKey }: { refreshKey: string }) {
  const [st, setSt] = useState<FinetuneStatus | null>(null);
  const poll = () =>
    fetch("/api/personal/train").then((r) => r.json()).then(setSt).catch(() => {});
  useEffect(() => { void poll(); }, [refreshKey]);
  useEffect(() => {
    if (st?.state !== "running") return;
    const id = window.setInterval(() => void poll(), 2000);
    return () => window.clearInterval(id);
  }, [st?.state]);
  const takes = Object.entries(st?.takes ?? {});
  const running = st?.state === "running";
  return (
    <div className="mt-2 border-t border-line pt-2">
      <p className="text-[12.5px] leading-[1.5] text-ink-body">
        {takes.length
          ? `Recorded takes: ${takes.map(([w, n]) => `${w} (${n})`).join(", ")}`
          : "Record a few words above, then train the live reader on your signing."}
      </p>
      <Button
        className="mt-2" tone="primary" disabled={running || takes.length === 0}
        onClick={() => {
          void fetch("/api/personal/train", { method: "POST" }).then((r) => r.json()).then(setSt);
        }}
      >
        {running ? "Training… (about 4 min)" : "Train on my signs"}
      </Button>
      {st?.message && st.state !== "idle" && (
        <p className="mt-1.5 text-[12px] leading-[1.45] text-ink-dim">
          {st.state === "done" ? "Done — the live reader now uses your signs. " : ""}
          {st.message}
        </p>
      )}
    </div>
  );
}

export function DeafPanel({
  status, tracking, frame, cameraDenied, prediction, session,
  recognised, ttsSupported, speaking, autoRead, volume,
  onSpeak, onToggleAuto, onVolume,
  teach, taught, onTeach, onCancelTeach,
}: {
  status: BackendStatus | null;
  tracking: ReturnType<typeof useHandTracking>;
  frame: HandFrame | null;
  cameraDenied: boolean;
  prediction: Prediction | null;
  session: SessionRow[];
  recognised: string[];
  ttsSupported: boolean;
  speaking: boolean;
  autoRead: boolean;
  volume: number;
  onSpeak: () => void;
  onToggleAuto: () => void;
  onVolume: (v: number) => void;
  teach: TeachEvent | null;
  taught: Record<string, number>;
  onTeach: (word: string) => void;
  onCancelTeach: () => void;
}) {
  const trained = status?.model.trained ?? false;
  const text = recognised.join(" ");
  const hands = tracking.handsSeen;

  return (
    <Panel title="Deaf person" subtitle="Sign to the camera and it becomes text and speech">
      {/* Camera on the left, what was read and the read-out on the right, so
          the output is visible next to the signer without scrolling. */}
      <div className="grid grid-cols-1 items-start gap-3 min-[1100px]:grid-cols-[minmax(0,1fr)_270px]">
        {/* As wide as the column allows, but never taller than the screen leaves room for. */}
        <div className="flex w-full min-w-0 max-w-[calc((100vh-245px)*4/3)] flex-col gap-2 justify-self-center">
          <CameraMirror tracking={tracking} frame={frame} cameraDenied={cameraDenied} />
          <div className="flex items-baseline gap-2">
            <span className="text-[15px] font-bold">
              {hands === 0 ? "No hands" : hands === 1 ? "1 hand" : `${hands} hands`}
            </span>
            <span className="text-[12.5px] text-ink-dim">
              {tracking.cameraOn ? "tracked right now" : "tracking starts with the camera"}
            </span>
          </div>
        </div>

        <div className="flex min-w-0 flex-col gap-3">
          <PredictionCard trained={trained} prediction={prediction} />
          <ReadOut
            text={text} trained={trained} ttsSupported={ttsSupported} speaking={speaking}
            autoRead={autoRead} volume={volume}
            onSpeak={onSpeak} onToggleAuto={onToggleAuto} onVolume={onVolume}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 items-stretch gap-3 min-[1100px]:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <TeachCard
          teach={teach} taught={taught} cameraOn={tracking.cameraOn}
          onTeach={onTeach} onCancel={onCancelTeach}
        />

        <Inset>
          <GroupLabel>This session</GroupLabel>
          {session.length === 0 ? (
            <p className="mt-[7px] text-[13px] leading-[1.5] text-ink-body">Nothing read yet.</p>
          ) : (
            <ol className="mt-[7px] flex flex-col gap-0.5">
              {session.map((r) => (
                <li key={r.id} className="flex items-baseline gap-2.5 border-b border-line py-[5px]">
                  <span className="text-[11.5px] text-ink-dim">{r.at}</span>
                  <span className="text-[14px] font-semibold">{r.word}</span>
                  <span className="ml-auto text-[12.5px] font-medium text-ink-body">{r.conf}</span>
                </li>
              ))}
            </ol>
          )}
        </Inset>
      </div>

      {trained && <PracticeCard />}
    </Panel>
  );
}

/** The sentence read so far, and the controls that speak it to the hearing person. */
function ReadOut({
  text, trained, ttsSupported, speaking, autoRead, volume, onSpeak, onToggleAuto, onVolume,
}: {
  text: string; trained: boolean; ttsSupported: boolean; speaking: boolean;
  autoRead: boolean; volume: number;
  onSpeak: () => void; onToggleAuto: () => void; onVolume: (v: number) => void;
}) {
  return (
      <Inset>
        <GroupLabel>Read out to the hearing person</GroupLabel>
        <div className="mt-2 min-h-[50px] rounded-[2px] border-[1.5px] border-line-bright bg-field px-[13px] py-[9px]">
          <p className={`text-[17px] leading-[1.4] ${text ? "text-ink" : "text-ink-soft"}`}>
            {text || "Nothing to read out yet."}
          </p>
        </div>

        <div className="mt-2.5 flex flex-wrap items-center gap-2">
          <Button
            tone="primary" onClick={onSpeak}
            disabled={!ttsSupported || !text || speaking}
            title={ttsSupported ? undefined : "This browser has no speech synthesis"}
          >
            {speaking ? "Reading…" : "Read this out"}
          </Button>
          <button
            type="button" onClick={onToggleAuto} aria-pressed={autoRead}
            disabled={!ttsSupported}
            className="flex h-11 items-center gap-2 rounded-[2px] border-[1.5px] border-line-bright px-4 text-[14.5px] font-medium text-ink disabled:cursor-not-allowed disabled:opacity-40"
          >
            <span className={`size-[9px] border-[1.5px] border-ink ${autoRead ? "bg-ink" : "bg-transparent"}`} aria-hidden />
            Read automatically
          </button>
          <div className="flex items-center gap-[9px]">
            <label htmlFor="tts-volume" className="text-[12.5px] text-ink-body">Volume</label>
            <input
              id="tts-volume" type="range" min={0} max={100} value={volume}
              onChange={(e) => onVolume(Number(e.target.value))}
              className="w-[104px]"
            />
            <span className="min-w-[34px] text-[12.5px] font-semibold">{volume}%</span>
          </div>
        </div>

        {!trained && (
          <p className="mt-[9px] text-[12.5px] leading-[1.45] text-ink-body">
            Nothing is read aloud in demo mode, because nothing is recognised.
          </p>
        )}
        {trained && !ttsSupported && (
          <p className="mt-[9px] text-[12.5px] leading-[1.45] text-ink-body">
            This browser has no speech synthesis, so text is shown but not read aloud.
          </p>
        )}
      </Inset>
  );
}
