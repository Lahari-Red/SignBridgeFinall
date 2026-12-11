/** State of one real, probed component.
 *
 *  The mark's SHAPE carries the state as well as its colour — filled square for
 *  ready, round outline for idle, vermilion outlined square for blocked — so
 *  the row is still readable without colour vision. */
export type ChipState = "ready" | "live" | "idle" | "blocked";

const MARK: Record<ChipState, string> = {
  ready: "bg-ink border-ink rounded-[1px]",
  live: "bg-live border-live rounded-full",
  idle: "bg-transparent border-ink-dim rounded-full",
  blocked: "bg-transparent border-live rounded-[1px]",
};

const INK: Record<ChipState, string> = {
  ready: "text-ink",
  live: "text-live",
  idle: "text-ink-dim",
  blocked: "text-live",
};

export function StatusChip({
  label, state, value, detail,
}: {
  label: string; state: ChipState; value: string; detail: string;
}) {
  return (
    <div
      title={detail}
      className="min-w-[104px] rounded-[2px] bg-surface px-3 pt-2 pb-[9px] shadow-[0_1px_2px_rgba(22,32,43,.06),0_10px_24px_-16px_rgba(22,32,43,.22)]"
    >
      <p className="text-[11px] font-medium text-ink-dim">{label}</p>
      <p className={`mt-0.5 flex items-center gap-[7px] text-[13.5px] font-semibold ${INK[state]}`}>
        <span className={`size-2 flex-none border-[1.5px] ${MARK[state]}`} aria-hidden />
        {value}
      </p>
      <span className="sr-only">{detail}</span>
    </div>
  );
}
