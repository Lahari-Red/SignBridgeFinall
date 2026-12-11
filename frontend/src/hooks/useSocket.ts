import { useEffect, useRef, useState } from "react";
import { io, type Socket } from "socket.io-client";

export type Prediction = {
  label: string;
  /** Which path produced this: "yours" | "free" | "word" | "unsure" | "guess" | "list". */
  mode?: string;
  confidence: number;
  stable: boolean;
  threshold: number;
  probabilities: Record<string, number>;
  emit: boolean;
  sign?: string | null;
  text?: string | null;
  /** Live stream: the sentence so far (word events) or the finished sentence. */
  sentence?: string;
  type?: string;
};

/** Progress while the app records the user's own sign for a word. */
export type TeachEvent = {
  word: string;
  count: number;
  needed: number;
  active: boolean;
  done: boolean;
  message: string;
};

/** Socket link to the inference backend. Connection state is reported as it is. */
export function useSocket(
  onPrediction: (p: Prediction) => void,
  onTeach?: (t: TeachEvent) => void,
  onSentence?: (p: Prediction) => void,
) {
  const [connected, setConnected] = useState(false);
  const socketRef = useRef<Socket | null>(null);
  const cb = useRef(onPrediction);
  cb.current = onPrediction;
  const teachCb = useRef(onTeach);
  teachCb.current = onTeach;
  const sentenceCb = useRef(onSentence);
  sentenceCb.current = onSentence;

  useEffect(() => {
    const socket = io({ transports: ["websocket", "polling"] });
    socketRef.current = socket;
    socket.on("connect", () => setConnected(true));
    socket.on("disconnect", () => setConnected(false));
    socket.on("connect_error", () => setConnected(false));
    socket.on("prediction", (p: Prediction) => cb.current(p));
    socket.on("teach", (t: TeachEvent) => teachCb.current?.(t));
    socket.on("sentence", (p: Prediction) => sentenceCb.current?.(p));
    return () => {
      socket.close();
      socketRef.current = null;
    };
  }, []);

  return {
    connected,
    sendLandmarks: (hands: Record<string, number[][]>, extra: Record<string, unknown> = {}) =>
      socketRef.current?.emit("landmarks", { hands, ...extra }),
    reset: () => socketRef.current?.emit("reset"),
    teach: (word: string) => socketRef.current?.emit("teach_start", { word }),
    cancelTeach: () => socketRef.current?.emit("teach_cancel"),
  };
}
