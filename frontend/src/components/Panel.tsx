import type { ReactNode } from "react";

const PAPER =
  "rounded-[2px] bg-surface shadow-[0_1px_2px_rgba(22,32,43,.06),0_10px_24px_-16px_rgba(22,32,43,.22)]";

/** A sheet of paper resting on the studio ground. The subtitle is a sentence
 *  beside the title, not a label stacked under it. */
export function Panel({
  title, subtitle, actions, children, className = "",
}: {
  title: string; subtitle?: string; actions?: ReactNode;
  children: ReactNode; className?: string;
}) {
  return (
    <section className={`flex flex-col ${PAPER} ${className}`}>
      <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 border-b border-line px-[18px] pt-[15px] pb-3">
        <h2 className="text-[15.5px] font-bold">{title}</h2>
        {subtitle && <p className="text-[13px] text-ink-dim">{subtitle}</p>}
        {actions && <div className="ml-auto flex items-center gap-2">{actions}</div>}
      </div>
      <div className="flex flex-col gap-4 px-[18px] pt-4 pb-[18px]">{children}</div>
    </section>
  );
}

/** A card sitting inside a panel. */
export function Inset({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <div className={`rounded-[2px] bg-surface-2 px-3.5 py-3 ${className}`}>{children}</div>
  );
}

/** The 11px sentence-case label that introduces a group. No tracking, no caps. */
export function GroupLabel({ children }: { children: ReactNode }) {
  return <p className="text-[11px] font-medium text-ink-dim">{children}</p>;
}

export function Button({
  children, onClick, tone = "secondary", disabled, title, type = "button", className = "",
}: {
  children: ReactNode; onClick?: () => void;
  tone?: "primary" | "secondary" | "live"; disabled?: boolean;
  title?: string; type?: "button" | "submit"; className?: string;
}) {
  const tones = {
    primary: "border-0 bg-accent text-ink font-bold",
    secondary: "border-[1.5px] border-line-bright bg-transparent text-ink font-medium",
    live: "border-0 bg-live text-surface font-bold",
  } as const;
  return (
    <button
      type={type} onClick={onClick} disabled={disabled} title={title}
      className={`h-11 rounded-[2px] px-5 text-[14.5px] transition-opacity disabled:cursor-not-allowed disabled:opacity-40 ${tones[tone]} ${className}`}
    >
      {children}
    </button>
  );
}
