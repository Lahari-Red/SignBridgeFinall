import { Button, Panel } from "./Panel";

export type HistoryItem = {
  id: number;
  at: string;
  direction: "to-isl" | "to-text";
  text: string;
  detail?: string;
  ok: boolean;
};

export function ConversationHistory({
  items, onClear,
}: {
  items: HistoryItem[]; onClear: () => void;
}) {
  return (
    <Panel
      title="This conversation"
      subtitle={
        items.length
          ? `${items.length} ${items.length === 1 ? "exchange" : "exchanges"}`
          : "no exchanges yet"
      }
      actions={<Button onClick={onClear} className="h-9 px-[15px] text-[13.5px]">Clear</Button>}
    >
      {items.length === 0 ? (
        <p className="text-[14px] text-ink-dim">
          Nothing yet. Everything either side says will be listed here in order.
        </p>
      ) : (
        <div className="flex flex-wrap gap-2.5">
          {items.map((h) => (
            <div key={h.id} className="min-w-[210px] max-w-[280px] rounded-[2px] bg-surface-2 px-[13px] py-[11px]">
              <div className="flex items-baseline gap-2">
                <span className="text-[11px] font-bold text-ink">
                  {h.direction === "to-isl" ? "spoken → signed" : "signed → spoken"}
                </span>
                <span className="ml-auto text-[11.5px] text-ink-dim">{h.at}</span>
              </div>
              <p className="mt-[5px] text-[16px] leading-[1.3] font-semibold">{h.text}</p>
              {h.detail && (
                <p className="mt-[3px] text-[11.5px] leading-[1.4] text-ink-body">{h.detail}</p>
              )}
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}
