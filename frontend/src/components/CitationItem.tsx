import { useState } from "react";
import { getSection } from "../api";
import type { RetrievalHit, SectionResponse } from "../types";

export function CitationItem({
  hit,
  actYear,
}: {
  hit: RetrievalHit;
  actYear: string | null;
}) {
  const [open, setOpen] = useState(false);
  const [section, setSection] = useState<SectionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function toggle() {
    const next = !open;
    setOpen(next);
    if (next && !section && actYear) {
      setLoading(true);
      setError(null);
      try {
        setSection(await getSection(hit.act_short, actYear, hit.section_num));
      } catch (e) {
        setError(e instanceof Error ? e.message : "Could not load section text.");
      } finally {
        setLoading(false);
      }
    }
  }

  return (
    <div className="overflow-hidden rounded-xl border border-line bg-surface">
      <button
        onClick={toggle}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left hover:bg-surface-alt"
      >
        <span className="font-medium">
          <span className="font-mono text-sm text-primary">{hit.act_short} §{hit.section_num}</span>
          {" — "}
          {hit.section_title || "Section"}
        </span>
        <span className="text-muted">{open ? "▴" : "▾"}</span>
      </button>
      {open && (
        <div className="border-t border-line px-4 py-3 text-[15px]">
          {loading && <p className="text-muted">Loading section text…</p>}
          {error && <p className="text-alert">{error}</p>}
          {section && (
            <>
              <p className="whitespace-pre-wrap">{section.document}</p>
              <p className="mt-2 text-xs text-muted">{section.citation}</p>
            </>
          )}
          {!loading && !error && !section && !actYear && (
            <p className="text-muted">Source: {hit.act_short} §{hit.section_num}</p>
          )}
        </div>
      )}
    </div>
  );
}
