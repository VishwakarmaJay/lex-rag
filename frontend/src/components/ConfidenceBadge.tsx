import type { Confidence } from "../types";

const STYLES: Record<Confidence, { icon: string; label: string; cls: string }> = {
  high: { icon: "✓", label: "High confidence", cls: "bg-green-50 text-green-800 border-green-200" },
  medium: { icon: "▲", label: "Medium confidence", cls: "bg-amber-50 text-amber-800 border-amber-200" },
  low: { icon: "!", label: "Low confidence", cls: "bg-red-50 text-red-800 border-red-200" },
};

export function ConfidenceBadge({
  level,
  reason,
}: {
  level: Confidence;
  reason?: string;
}) {
  const s = STYLES[level] ?? STYLES.low;
  return (
    <div className="mt-3">
      <span
        className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-semibold ${s.cls}`}
      >
        <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-white/70 text-xs">
          {s.icon}
        </span>
        {s.label}
      </span>
      {reason && <p className="mt-1.5 text-sm text-muted">{reason}</p>}
    </div>
  );
}
