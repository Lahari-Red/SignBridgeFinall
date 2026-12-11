import { useRef } from "react";
import { Button, GroupLabel, Inset, Panel } from "./Panel";
import { MicButton } from "./MicButton";
import type { useSpeechRecognition } from "@/hooks/useSpeech";

export type VocabEntry = {
  text: string;
  sign: string;
  playable: boolean;
  title: string;
};

export function HearingPanel({
  asr, vocab, offline, lastSent, onSubmit, children,
}: {
  asr: ReturnType<typeof useSpeechRecognition>;
  vocab: VocabEntry[];
  offline: boolean;
  lastSent: string;
  onSubmit: (text: string) => void;
  /** The avatar block, rendered inside this column. */
  children: React.ReactNode;
}) {
  const inputRef = useRef<HTMLInputElement>(null);

  const send = (value: string) => {
    const v = value.trim();
    if (v) onSubmit(v);
  };
  const submit = () => {
    const el = inputRef.current;
    if (!el) return;
    send(el.value);
    el.value = "";
  };

  const micDisabled = !asr.supported || offline;
  const inputNote = offline
    ? "The server is not answering, so nothing can be signed. This picks up again on its own when it returns."
    : !asr.supported
      ? "This browser has no speech recognition — Chrome does. Typing works everywhere."
      : "";

  return (
    <Panel title="Hearing person" subtitle="Speak or type, and the avatar signs it">
      {/* Mic, transcript and typing sit in one compact row so the avatar below
          stays on screen without scrolling. */}
      <div className="grid grid-cols-1 gap-3 min-[720px]:grid-cols-[112px_minmax(0,1fr)]">
        <div className="flex flex-col items-center justify-center gap-2 rounded-[2px] bg-surface-2 px-2 py-2.5">
          <MicButton
            listening={asr.listening}
            disabled={micDisabled}
            onClick={() => (asr.listening ? asr.stop() : asr.start())}
            title={asr.supported ? "Speak instead of typing" : "This browser has no speech recognition"}
          />
          <p className={`text-center text-[12px] leading-tight font-semibold ${asr.listening ? "text-live" : "text-ink-dim"}`}>
            {!asr.supported
              ? "Speech input is unavailable"
              : asr.listening ? "Listening — tap to stop" : "Tap to start listening"}
          </p>
        </div>

        <div className="flex min-w-0 flex-col gap-2">
          <Inset className="py-2">
            <div className="flex items-center gap-2">
              <GroupLabel>Live transcript</GroupLabel>
              <span className={`ml-auto flex items-center gap-1.5 text-[11.5px] font-semibold ${asr.listening ? "text-live" : "text-ink-dim"}`}>
                <span className={`size-[7px] rounded-full ${asr.listening ? "bg-live" : "bg-transparent"}`} aria-hidden />
                {asr.listening ? "live" : "idle"}
              </span>
            </div>
            <p className={`mt-1 min-h-[24px] text-[16px] leading-[1.35] ${asr.interim ? "text-ink" : "text-ink-soft"}`}>
              {asr.interim || "Nothing spoken yet."}
            </p>
            <p className="mt-1 truncate text-[12px] text-ink-dim">
              Sent to the avatar:{" "}
              <span className={`font-semibold ${lastSent ? "text-ink" : "text-ink-soft"}`}>
                {lastSent || "nothing yet"}
              </span>
            </p>
          </Inset>

          <form
            className="flex flex-wrap gap-2"
            onSubmit={(e) => { e.preventDefault(); submit(); }}
          >
          <input
            ref={inputRef}
            disabled={offline}
            placeholder={offline ? "Waiting for the server" : "Type a message"}
            aria-label="Message to translate into Indian Sign Language"
            className="h-11 min-w-0 flex-1 rounded-[2px] border-[1.5px] border-line-bright bg-field px-[13px] text-[16.5px] text-ink outline-none placeholder:text-ink-soft"
          />
          <Button tone="primary" type="submit" disabled={offline}>Sign it</Button>
          <Button onClick={() => { if (inputRef.current) inputRef.current.value = ""; }}>
            Clear
          </Button>
          </form>
        </div>
      </div>

      {(asr.error || inputNote) && (
        <p className="text-[12.5px] leading-[1.45] text-ink-body">{asr.error || inputNote}</p>
      )}

      {children}

      <div>
        <GroupLabel>
          Vocabulary — four signs captured from ISLRTC video, one still without a reference
        </GroupLabel>
        <div className="mt-2 flex flex-wrap gap-2">
          {vocab.map((v) => (
            <button
              key={v.sign} type="button" title={v.title}
              onClick={() => send(v.text)}
              className={`h-11 rounded-[2px] border-[1.5px] border-ink px-[18px] text-[15px] font-medium text-ink transition-colors hover:bg-ink hover:text-surface ${
                v.playable ? "border-solid" : "border-dashed"
              }`}
            >
              {v.text}
            </button>
          ))}
        </div>
      </div>
    </Panel>
  );
}
