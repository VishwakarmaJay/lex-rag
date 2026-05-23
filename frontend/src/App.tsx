import { useCallback, useEffect, useMemo, useState } from "react";
import { getActs, getHealth, postQuery } from "./api";
import type { ActOption, HealthResponse, QueryResponse } from "./types";
import { ResultView } from "./components/ResultView";
import { AddLaw } from "./components/AddLaw";

const EXAMPLES = [
  "Someone beat me up with an iron rod",
  "I was cheated in an online transaction",
  "My phone was snatched on the street",
  "Someone made a fake account using my photos",
  "What is the punishment for criminal breach of trust?",
];

export default function App() {
  const [acts, setActs] = useState<ActOption[]>([]);
  const [selected, setSelected] = useState<string>("all"); // collectionName | "all"
  const [query, setQuery] = useState("");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Load (and refresh) the list of indexed acts.
  const refreshActs = useCallback(() => {
    getActs().then(setActs).catch(() => setActs([]));
  }, []);
  useEffect(refreshActs, [refreshActs]);

  // Poll health until the engine is ready (then stop).
  useEffect(() => {
    let timer: number | undefined;
    let cancelled = false;
    const tick = async () => {
      try {
        const h = await getHealth();
        if (cancelled) return;
        setHealth(h);
        if (!h.models_loaded) timer = window.setTimeout(tick, 2000);
      } catch {
        if (!cancelled) timer = window.setTimeout(tick, 2000);
      }
    };
    tick();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, []);

  const ready = health?.models_loaded ?? false;

  const actYearByShort = useMemo(() => {
    const m: Record<string, string> = {};
    for (const a of acts) m[a.actShort] = a.actYear;
    return m;
  }, [acts]);

  async function runQuery() {
    const q = query.trim();
    if (!q) {
      setError("Please describe your situation first.");
      return;
    }
    if (!ready) {
      setError("The legal engine is still loading — please wait a few seconds and try again.");
      return;
    }
    const act = acts.find((a) => a.collectionName === selected);
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await postQuery({
        query: q,
        act_short: act ? act.actShort : null,
        act_year: act ? act.actYear : null,
        top_k: 8,
        llm_prefer: "groq",
      });
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl px-4 py-10">
      {/* Hero */}
      <header className="rounded-2xl border border-line bg-linear-to-br from-surface to-surface-alt p-7 shadow-sm">
        <span className="text-xs font-bold uppercase tracking-widest text-primary">
          ⚖️ Nyaya · Indian law in plain words
        </span>
        <h1 className="mt-2 text-3xl font-bold">Describe what happened — get the gist of the law</h1>
        <p className="mt-2 text-muted">
          Tell us your situation in your own words. LexRAG finds the relevant sections and
          explains them, with verified citations.
        </p>
      </header>

      {/* Engine status */}
      {!ready && (
        <div className="mt-4 flex items-center gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-amber-900">
          <span className="h-3 w-3 animate-pulse rounded-full bg-amber-500" />
          <span>Loading the legal engine… (~20s). You can type your question now.</span>
        </div>
      )}

      {/* Act selector */}
      <div className="mt-6">
        <label className="mb-1 block text-sm font-medium">Which law should we search?</label>
        <select
          value={selected}
          onChange={(e) => setSelected(e.target.value)}
          className="w-full rounded-lg border border-line bg-surface px-3 py-2"
        >
          <option value="all">All indexed acts</option>
          {acts.map((a) => (
            <option key={a.collectionName} value={a.collectionName}>
              {a.label}
            </option>
          ))}
        </select>
      </div>

      {/* Add a new law */}
      <AddLaw onAdded={refreshActs} />

      {/* Example chips */}
      <p className="mt-5 text-sm text-muted">Not sure how to ask? Try one of these:</p>
      <div className="mt-2 flex flex-wrap gap-2">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            onClick={() => setQuery(ex)}
            className="rounded-full border border-line bg-surface px-3 py-1.5 text-sm transition hover:-translate-y-0.5 hover:border-primary hover:text-primary"
          >
            {ex}
          </button>
        ))}
      </div>

      {/* Query box */}
      <textarea
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        rows={4}
        placeholder="e.g. Someone took money from me by pretending to be a bank official online…"
        className="mt-4 w-full resize-y rounded-xl border border-line bg-surface p-4"
      />

      <button
        onClick={runQuery}
        disabled={loading}
        className="mt-3 rounded-lg bg-primary px-6 py-3 font-bold text-white transition hover:bg-primary-dark disabled:opacity-60"
      >
        {loading ? "Reading the law…" : "Get the gist →"}
      </button>

      {error && (
        <div className="mt-4 rounded-xl border border-red-200 bg-red-50 p-4 text-alert">{error}</div>
      )}

      {result && <ResultView data={result} actYearByShort={actYearByShort} />}

      {!result && (
        <div className="mt-10 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          ⚖️ LexRAG provides AI-assisted legal information, not legal advice. Always consult a
          qualified advocate before taking any legal action.
        </div>
      )}
    </div>
  );
}
