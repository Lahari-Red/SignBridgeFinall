import { StatusChip, type ChipState } from "./StatusChip";
import type { BackendStatus } from "@/hooks/useBackendStatus";
import type { PermState } from "@/hooks/useSpeech";
import type { TrackingState } from "@/hooks/useHandTracking";

export function Header({
  status, backendError, connected, cameraPerm, cameraOn,
  asrSupported, listening, tracking,
}: {
  status: BackendStatus | null;
  backendError: string | null;
  connected: boolean;
  cameraPerm: PermState;
  cameraOn: boolean;
  asrSupported: boolean;
  listening: boolean;
  tracking: TrackingState;
}) {
  const camera: [ChipState, string, string] =
    cameraOn ? ["live", "recording", "The camera is on and hand tracking is running"]
    : cameraPerm === "denied" ? ["blocked", "blocked", "Camera permission was denied in this browser"]
    : cameraPerm === "granted" ? ["idle", "off", "Permission granted; the camera is not running"]
    : ["idle", "not asked", "Permission has not been requested yet"];

  const mic: [ChipState, string, string] =
    !asrSupported ? ["blocked", "unsupported", "This browser has no Web Speech API"]
    : listening ? ["live", "listening", "The microphone is open and transcribing"]
    : ["idle", "off", "Bound to a live permission probe"];

  const hands: [ChipState, string, string] =
    tracking === "ready" ? ["ready", "ready", "MediaPipe HandLandmarker 0.10.35 is loaded"]
    : tracking === "loading" ? ["idle", "loading", "Loading the hand tracker"]
    : tracking === "error" ? ["blocked", "failed", "The hand tracker did not start"]
    : ["idle", "not started", "Starts with the camera"];

  const classifier: [ChipState, string, string] = status
    ? status.model.trained
      ? ["ready", `${status.model.num_classes} signs`, "A trained classifier is loaded"]
      : ["idle", "not trained", status.model.reason ?? "No trained model on disk"]
    : ["idle", "unknown", "Waiting for the server"];

  const server: [ChipState, string, string] =
    backendError ? ["blocked", "unreachable", `The server did not answer: ${backendError}`]
    : connected ? ["ready", "connected", "The Socket.IO link is open"]
    : status ? ["idle", "http only", "The server answers, but the live link is not open"]
    : ["idle", "connecting", "Contacting the server"];

  const chips: [string, [ChipState, string, string]][] = [
    ["Camera", camera], ["Microphone", mic], ["Hand tracking", hands],
    ["Classifier", classifier], ["Server", server],
  ];

  return (
    <header className="flex flex-wrap items-start gap-x-8 gap-y-3 px-6 pt-2.5 pb-2">
      <div className="min-w-0">
        <h1 className="text-[27px] leading-none font-extrabold tracking-[-.02em] text-on-bg">
          Signbridge
        </h1>
        <p className="mt-1 text-[13.5px] text-on-bg-dim">
          Indian Sign Language and spoken English, both directions
        </p>
      </div>
      <div className="ml-auto flex flex-wrap gap-2">
        {chips.map(([label, [state, value, detail]]) => (
          <StatusChip key={label} label={label} state={state} value={value} detail={detail} />
        ))}
      </div>
    </header>
  );
}
