import { useCallback, useEffect, useMemo, useRef, useState } from "react";

/* ------------------------------------------------------------------ types */

type SRAlternative = { transcript: string; confidence: number };
type SRResult = ArrayLike<SRAlternative> & { isFinal: boolean };
type SREvent = Event & { resultIndex: number; results: ArrayLike<SRResult> };
type SRErrorEvent = Event & { error: string; message?: string };

type SRInstance = EventTarget & {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  abort: () => void;
  onresult: ((e: SREvent) => void) | null;
  onerror: ((e: SRErrorEvent) => void) | null;
  onend: (() => void) | null;
  onstart: (() => void) | null;
};

type SRCtor = new () => SRInstance;

function recognitionCtor(): SRCtor | null {
  const w = window as unknown as {
    SpeechRecognition?: SRCtor;
    webkitSpeechRecognition?: SRCtor;
  };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

export type AsrLang = "en-IN" | "en-US" | "hi-IN";

/* -------------------------------------------------------------- recognition */

/**
 * Browser speech recognition. When the API is absent this reports
 * `supported: false` and does nothing — it never fakes a transcript.
 */
export function useSpeechRecognition(lang: AsrLang = "en-IN") {
  const supported = useMemo(() => recognitionCtor() !== null, []);
  const [listening, setListening] = useState(false);
  const [interim, setInterim] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [finalText, setFinalText] = useState<string | null>(null);
  const ref = useRef<SRInstance | null>(null);

  const stop = useCallback(() => {
    ref.current?.stop();
    setListening(false);
  }, []);

  const start = useCallback(() => {
    const Ctor = recognitionCtor();
    if (!Ctor) {
      setError("This browser has no Web Speech API. Speech input is unavailable.");
      return;
    }
    setError(null);
    setInterim("");
    const rec = new Ctor();
    ref.current = rec;
    rec.lang = lang;
    rec.continuous = false;
    rec.interimResults = true;
    rec.maxAlternatives = 1;

    rec.onstart = () => setListening(true);
    rec.onend = () => setListening(false);
    rec.onerror = (e) => {
      const map: Record<string, string> = {
        "not-allowed": "Microphone permission denied.",
        "service-not-allowed": "Speech service unavailable (often needs a network connection).",
        "no-speech": "No speech detected.",
        network: "Speech recognition needs a network connection and could not reach the service.",
      };
      setError(map[e.error] ?? `Speech recognition error: ${e.error}`);
      setListening(false);
    };
    rec.onresult = (e) => {
      let live = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        const text = r[0]?.transcript ?? "";
        if (r.isFinal) setFinalText(text.trim());
        else live += text;
      }
      setInterim(live);
    };
    try {
      rec.start();
    } catch {
      setError("Could not start speech recognition.");
    }
  }, [lang]);

  useEffect(() => () => ref.current?.abort(), []);

  return { supported, listening, interim, finalText, error, start, stop,
           clearFinal: () => setFinalText(null) };
}

/* ---------------------------------------------------------------- synthesis */

/** Text-to-speech. Reports real support; never pretends to have spoken. */
export function useSpeechSynthesis() {
  const supported = typeof window !== "undefined" && "speechSynthesis" in window;
  const [speaking, setSpeaking] = useState(false);
  /** 0-100, as the volume control shows it. */
  const [volume, setVolume] = useState(80);

  const speak = useCallback(
    (text: string, lang: string = "en-IN") => {
      if (!supported || !text.trim()) return false;
      const u = new SpeechSynthesisUtterance(text);
      u.lang = lang;
      u.volume = Math.min(1, Math.max(0, volume / 100));
      u.onstart = () => setSpeaking(true);
      u.onend = () => setSpeaking(false);
      u.onerror = () => setSpeaking(false);
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(u);
      return true;
    },
    [supported, volume],
  );

  return { supported, speaking, speak, volume, setVolume,
           cancel: () => supported && window.speechSynthesis.cancel() };
}

/* -------------------------------------------------------------- permissions */

export type PermState = "granted" | "denied" | "prompt" | "unknown";

/** Reads the real permission state so the header lights cannot lie. */
export function usePermission(name: "camera" | "microphone"): PermState {
  const [state, setState] = useState<PermState>("unknown");
  useEffect(() => {
    let cancelled = false;
    if (!navigator.permissions?.query) return;
    void navigator.permissions
      .query({ name: name as PermissionName })
      .then((status) => {
        if (cancelled) return;
        setState(status.state as PermState);
        status.onchange = () => setState(status.state as PermState);
      })
      .catch(() => setState("unknown"));
    return () => {
      cancelled = true;
    };
  }, [name]);
  return state;
}
