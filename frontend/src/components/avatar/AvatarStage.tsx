import { Component, Suspense, type ReactNode } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { VRMAvatar, type AvatarTelemetry } from "./VRMAvatar";
import type { SignDefinition } from "@avatar/engine/signTypes";

class SceneErrorBoundary extends Component<{ children: ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null };
  static getDerivedStateFromError(err: Error) { return { err }; }
  componentDidCatch(err: Error) { console.error("Avatar scene failed:", err); }
  render() { return this.state.err ? null : this.props.children; }
}

/** The studio wall. `min-h-[326px]` is load-bearing: React Three Fiber never
 *  measures a collapsing flex child, and the canvas stays dead if it gets one. */
export function AvatarStage({
  sign, playToken, onTelemetry, showGuides = true, sizeClass = "min-h-[326px]",
}: {
  sign: SignDefinition | null;
  playToken: number;
  onTelemetry?: (t: AvatarTelemetry) => void;
  showGuides?: boolean;
  /** Must give the stage a definite height (see above). */
  sizeClass?: string;
}) {
  return (
    <div className={`avatar-motion relative w-full overflow-hidden rounded-[2px] bg-stage ${sizeClass}`}>
      <SceneErrorBoundary>
        <Canvas camera={{ position: [0, 0.24, 2.15], fov: 30 }} gl={{ antialias: true }} dpr={[1, 2]}>
          <color attach="background" args={["#8FA0B2"]} />
          {/* Neutral studio light — the reference videos are lit flat and white.
              No coloured rims: they read as decoration and tint the hands. */}
          <hemisphereLight intensity={0.8} groundColor="#6E8096" />
          <directionalLight position={[2.2, 3, 2.4]} intensity={1.4} />
          <directionalLight position={[-2.2, 1.2, -1.8]} intensity={0.45} />
          <SceneErrorBoundary>
            <Suspense fallback={null}>
              <VRMAvatar sign={sign} playToken={playToken} onTelemetry={onTelemetry} />
            </Suspense>
          </SceneErrorBoundary>
          <OrbitControls
            target={[0, 0.16, 0]} enablePan={false}
            minDistance={0.8} maxDistance={3}
            minPolarAngle={Math.PI / 4} maxPolarAngle={Math.PI / 1.8}
          />
        </Canvas>
      </SceneErrorBoundary>

      {showGuides && (
        <div
          className="pointer-events-none absolute top-[34px] right-[18px] left-[18px] border-t border-stage-rule"
          aria-hidden
        >
          <span className="absolute -top-[19px] left-0 text-[12px] font-semibold text-ink">
            Signing space — kept clear
          </span>
        </div>
      )}
    </div>
  );
}
