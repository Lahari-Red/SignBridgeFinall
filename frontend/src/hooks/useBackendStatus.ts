import { useCallback, useEffect, useState } from "react";

export type ModelStatus = {
  trained: boolean;
  mode: "REAL_ML" | "DEMO";
  reason: string | null;
  weights_path: string | null;
  labels: string[] | null;
  num_classes: number;
  metrics: Record<string, unknown> | null;
};

export type BackendStatus = {
  server: string;
  model: ModelStatus;
  mediapipe_server: { available: boolean; version: string | null; error?: string };
  frontend_built: boolean;
  signs_registry: boolean;
};

/**
 * Polls the backend for real component state. `error` is surfaced rather than
 * swallowed — a header light must never show green because a fetch failed.
 */
export function useBackendStatus(intervalMs = 5000) {
  const [status, setStatus] = useState<BackendStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setStatus((await res.json()) as BackendStatus);
      setError(null);
    } catch (e) {
      setStatus(null);
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void refresh();
    const id = setInterval(() => void refresh(), intervalMs);
    return () => clearInterval(id);
  }, [refresh, intervalMs]);

  return { status, error, refresh };
}
