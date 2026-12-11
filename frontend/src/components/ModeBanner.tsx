import type { BackendStatus } from "@/hooks/useBackendStatus";

/** What this build can and cannot do, stated once, permanently, at the top.
 *  Not a warning: it is the product telling the truth about itself. */
export function ModeBanner({ status }: { status: BackendStatus | null }) {
  const trained = status?.model.trained ?? false;
  return (
    <div className="px-6 pb-3">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 rounded-[2px] border-t-[3px] border-accent bg-surface px-[18px] py-2 shadow-[0_1px_2px_rgba(22,32,43,.06),0_10px_24px_-16px_rgba(22,32,43,.22)]">
        <p className="text-[15px] font-extrabold tracking-[-.01em]">
          {trained ? "Real ML mode" : "Demo mode"}
        </p>
        <p className="text-[13px] leading-[1.4] text-ink-body">
          {trained
            ? "the sign reader is loaded. Each reading says where it came from: your recorded sign, the ISL dataset model, a nearest-sign guess, or an unsure guess."
            : "there is no classifier in this build, so it reads no signs at all. The signing direction is fully working; the camera direction tracks your hands but recognises nothing."}
        </p>
      </div>
    </div>
  );
}
