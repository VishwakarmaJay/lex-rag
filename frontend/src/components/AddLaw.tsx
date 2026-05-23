import { useState } from "react";
import { uploadAct } from "../api";

export function AddLaw({ onAdded }: { onAdded: () => void }) {
  const [open, setOpen] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [short, setShort] = useState("");
  const [year, setYear] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function submit() {
    setError(null);
    setMsg(null);
    if (!file) return setError("Choose a PDF file first.");
    if (!name.trim() || !short.trim() || !year.trim())
      return setError("Fill in the act name, short code, and year.");
    setBusy(true);
    try {
      const r = await uploadAct(file, name.trim(), short.trim(), year.trim());
      setMsg(`Indexed ${r.act_name}: ${r.total_sections} sections.`);
      setFile(null);
      setName("");
      setShort("");
      setYear("");
      onAdded(); // refresh the act list in the parent
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mt-6 rounded-xl border border-line bg-surface">
      <button
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center justify-between px-4 py-3 text-left font-medium"
      >
        <span>➕ Add a new law (PDF)</span>
        <span className="text-muted">{open ? "▴" : "▾"}</span>
      </button>

      {open && (
        <div className="space-y-3 border-t border-line p-4">
          <p className="text-sm text-muted">
            Upload a digitally-born Indian law-book PDF. It will be parsed and indexed
            (~30s), then available in the search selector above.
          </p>

          <input
            type="file"
            accept="application/pdf,.pdf"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="block w-full text-sm file:mr-3 file:rounded-lg file:border-0 file:bg-primary file:px-4 file:py-2 file:font-semibold file:text-white hover:file:bg-primary-dark"
          />

          <div className="grid grid-cols-2 gap-3">
            <input
              value={short}
              onChange={(e) => setShort(e.target.value)}
              placeholder="Short code (e.g. CRPC)"
              className="rounded-lg border border-line bg-surface px-3 py-2"
            />
            <input
              value={year}
              onChange={(e) => setYear(e.target.value)}
              placeholder="Year (e.g. 1973)"
              className="rounded-lg border border-line bg-surface px-3 py-2"
            />
          </div>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Full name (e.g. Code of Criminal Procedure 1973)"
            className="w-full rounded-lg border border-line bg-surface px-3 py-2"
          />

          <button
            onClick={submit}
            disabled={busy}
            className="rounded-lg bg-primary px-5 py-2.5 font-bold text-white transition hover:bg-primary-dark disabled:opacity-60"
          >
            {busy ? "Indexing… (~30s)" : "Ingest & index"}
          </button>

          {msg && (
            <div className="rounded-lg border border-green-200 bg-green-50 p-3 text-sm text-green-800">
              {msg}
            </div>
          )}
          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-alert">
              {error}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
