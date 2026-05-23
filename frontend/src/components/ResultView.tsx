import type { QueryResponse } from "../types";
import { ConfidenceBadge } from "./ConfidenceBadge";
import { CitationItem } from "./CitationItem";

const IRAC_CARDS: { field: keyof QueryResponse["irac"]; label: string; sub: string }[] = [
  { field: "issue", label: "Issue", sub: "The question" },
  { field: "rule", label: "Rule", sub: "The law" },
  { field: "application", label: "Application", sub: "How it applies to you" },
  { field: "conclusion", label: "Conclusion", sub: "Likely outcome" },
];

export function ResultView({
  data,
  actYearByShort,
}: {
  data: QueryResponse;
  actYearByShort: Record<string, string>;
}) {
  const irac = data.irac;
  const primaryHits = data.hits.filter((h) => !h.is_cross_reference);

  return (
    <section className="mt-8 space-y-5">
      {/* Plain-language answer first */}
      <div className="rounded-2xl border border-line border-l-4 border-l-primary bg-surface p-6 shadow-sm">
        <span className="text-xs font-bold uppercase tracking-wider text-primary">In short</span>
        <p className="mt-2 text-lg">{irac.conclusion || irac.issue || "—"}</p>
        <ConfidenceBadge level={irac.confidence} reason={irac.confidence_reason} />
      </div>

      {irac.confidence === "low" && irac.warning && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-amber-900">
          {irac.warning}
        </div>
      )}

      {/* Formal IRAC — all sections shown expanded */}
      <div>
        <h2 className="mb-3 text-xl">The full analysis</h2>
        <div className="space-y-3">
          {IRAC_CARDS.map(({ field, label, sub }) => {
            const body = (irac[field] as string)?.trim();
            if (!body) return null;
            return (
              <div
                key={field}
                className="rounded-xl border border-line bg-surface p-4 shadow-sm"
              >
                <h3 className="text-base font-semibold">
                  {label} <span className="font-normal text-muted">— {sub}</span>
                </h3>
                <p className="mt-2 whitespace-pre-wrap text-[15px]">{body}</p>
              </div>
            );
          })}
        </div>
      </div>

      {/* Sources */}
      {primaryHits.length > 0 && (
        <div>
          <h2 className="mb-3 text-xl">Sources</h2>
          <div className="space-y-2">
            {primaryHits.map((h) => (
              <CitationItem
                key={`${h.act_short}-${h.section_num}`}
                hit={h}
                actYear={actYearByShort[h.act_short] ?? null}
              />
            ))}
          </div>
        </div>
      )}

      <p className="text-sm text-muted">
        Searched: {data.acts_searched.join(", ") || "—"} · {data.elapsed_seconds}s
      </p>

      <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
        {irac.disclaimer}
      </div>
    </section>
  );
}
