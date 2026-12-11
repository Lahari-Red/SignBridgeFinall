/** A real microphone drawn in CSS — no emoji, no icon font. Vermilion fill
 *  means the microphone is genuinely open. */
export function MicButton({
  listening, disabled, onClick, title,
}: {
  listening: boolean; disabled: boolean; onClick: () => void; title: string;
}) {
  const glyph = listening ? "bg-surface" : "bg-ink";
  const edge = listening ? "border-live" : "border-ink";
  return (
    <button
      type="button" onClick={onClick} disabled={disabled} title={title}
      aria-pressed={listening}
      aria-label={listening ? "Stop listening" : "Start listening"}
      className={`flex size-[76px] items-center justify-center rounded-full border-2 ${edge} ${
        listening ? "bg-live" : "bg-transparent"
      } disabled:cursor-not-allowed disabled:opacity-40`}
    >
      <span className="relative block h-[27px] w-[18px]" aria-hidden>
        <span className={`absolute top-0 left-[3px] h-[17px] w-3 rounded-full ${glyph}`} />
        <span
          className={`absolute top-[11px] left-0 box-border h-[9px] w-[18px] rounded-b-[9px] border-r-2 border-b-2 border-l-2 ${
            listening ? "border-surface" : "border-ink"
          }`}
        />
        <span className={`absolute top-[20px] left-2 h-[5px] w-0.5 ${glyph}`} />
        <span className={`absolute top-[25px] left-[3px] h-0.5 w-3 ${glyph}`} />
      </span>
    </button>
  );
}
