import { useCallback, useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";

export type TrackingState = "idle" | "loading" | "ready" | "error";

export type HandFrame = {
  /** Normalised image-space landmarks, for drawing the overlay. */
  screen: Record<string, { x: number; y: number }[]>;
  /** World landmarks, sent to the backend for classification. */
  world: Record<string, number[][]>;
  /** Normalised image-space hand landmarks with depth, as the sentence model was trained on. */
  image: Record<string, number[][]>;
  /** 33 pose world landmarks, or null when no body is detected. */
  pose: number[][] | null;
  /** 33 pose image landmarks [x, y], used to assign hands to the signer's wrists. */
  poseImage: number[][] | null;
  width: number;
  height: number;
  t: number;
};

/**
 * Camera + MediaPipe hand landmarks in the browser.
 *
 * The landmarker runs on the same hand_landmarker.task file the training
 * pipeline uses, served from the backend, so landmarks match what the model
 * was trained on.
 */
export function useHandTracking(onFrame: (f: HandFrame) => void) {
  const [state, setState] = useState<TrackingState>("idle");
  const [error, setError] = useState<string | null>(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [handsSeen, setHandsSeen] = useState(0);
  const [fps, setFps] = useState(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const poseRef = useRef<PoseLandmarker | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastTsRef = useRef(-1);
  const fpsRef = useRef<{ n: number; t: number }>({ n: 0, t: performance.now() });
  const cb = useRef(onFrame);
  cb.current = onFrame;

  const ensureLandmarker = useCallback(async () => {
    if (landmarkerRef.current) return landmarkerRef.current;
    setState("loading");
    const fileset = await FilesetResolver.forVisionTasks("/mediapipe-wasm");
    const [lm, pose] = await Promise.all([
      HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "/mediapipe/hand_landmarker.task", delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: 2,
      }),
      PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "/mediapipe/pose_landmarker_full.task", delegate: "GPU" },
        runningMode: "VIDEO",
        numPoses: 1,
      }),
    ]);
    landmarkerRef.current = lm;
    poseRef.current = pose;
    setState("ready");
    return lm;
  }, []);

  const loop = useCallback(() => {
    const video = videoRef.current;
    const lm = landmarkerRef.current;
    if (!video || !lm || video.readyState < 2) {
      rafRef.current = requestAnimationFrame(loop);
      return;
    }
    const ts = performance.now();
    if (video.currentTime !== lastTsRef.current) {
      lastTsRef.current = video.currentTime;
      const res = lm.detectForVideo(video, ts);

      const pres = poseRef.current?.detectForVideo(video, ts);

      const screen: HandFrame["screen"] = {};
      const world: HandFrame["world"] = {};
      const image: HandFrame["image"] = {};
      const n = res.landmarks?.length ?? 0;
      for (let i = 0; i < n; i++) {
        // The preview is mirrored for the user, so MediaPipe's selfie-view
        // handedness label is already the signer's real hand.
        const side = (res.handedness?.[i]?.[0]?.categoryName ?? "").toLowerCase();
        if (side !== "left" && side !== "right") continue;
        screen[side] = res.landmarks[i].map((p) => ({ x: p.x, y: p.y }));
        world[side] = res.worldLandmarks[i].map((p) => [p.x, p.y, p.z]);
        image[side] = res.landmarks[i].map((p) => [p.x, p.y, p.z]);
      }
      const poseWorld = pres?.worldLandmarks?.[0];
      const poseImg = pres?.landmarks?.[0];
      setHandsSeen(Object.keys(world).length);
      cb.current({
        screen, world, image,
        pose: poseWorld ? poseWorld.map((p) => [p.x, p.y, p.z]) : null,
        poseImage: poseImg ? poseImg.map((p) => [p.x, p.y]) : null,
        width: video.videoWidth, height: video.videoHeight, t: ts,
      });

      const f = fpsRef.current;
      f.n += 1;
      if (ts - f.t > 1000) {
        setFps(Math.round((f.n * 1000) / (ts - f.t)));
        f.n = 0;
        f.t = ts;
      }
    }
    rafRef.current = requestAnimationFrame(loop);
  }, []);

  const start = useCallback(async () => {
    setError(null);
    try {
      await ensureLandmarker();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" },
        audio: false,
      });
      const video = videoRef.current;
      if (!video) return;
      video.srcObject = stream;
      await video.play();
      setCameraOn(true);
      rafRef.current = requestAnimationFrame(loop);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(
        msg.includes("Permission") || msg.includes("denied")
          ? "Camera permission denied."
          : `Camera or MediaPipe failed to start: ${msg}`,
      );
      setState("error");
      setCameraOn(false);
    }
  }, [ensureLandmarker, loop]);

  const stop = useCallback(() => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    const video = videoRef.current;
    const stream = video?.srcObject as MediaStream | null;
    stream?.getTracks().forEach((t) => t.stop());
    if (video) video.srcObject = null;
    setCameraOn(false);
    setHandsSeen(0);
    setFps(0);
  }, []);

  useEffect(() => () => stop(), [stop]);

  return { videoRef, state, error, cameraOn, handsSeen, fps, start, stop };
}
