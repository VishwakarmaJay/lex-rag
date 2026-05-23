import type {
  ActOption,
  ActOut,
  HealthResponse,
  QueryRequest,
  QueryResponse,
  SectionResponse,
  UploadResponse,
} from "./types";

// In dev, Vite proxies /api -> http://localhost:8000 (see vite.config.ts).
// Override with VITE_API_BASE for other deployments.
const BASE = import.meta.env.VITE_API_BASE ?? "/api";

const ACT_NAMES: Record<string, string> = {
  IPC: "Indian Penal Code",
  ITA: "Information Technology Act",
  BNS: "Bharatiya Nyaya Sanhita",
  CRPC: "Code of Criminal Procedure",
  BNSS: "Bharatiya Nagarik Suraksha Sanhita",
};

async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthResponse> {
  return getJSON<HealthResponse>("/health");
}

export async function getActs(): Promise<ActOption[]> {
  const acts = await getJSON<ActOut[]>("/acts");
  return acts
    .map((a) => {
      const idx = a.collection_name.lastIndexOf("_");
      const short = a.collection_name.slice(0, idx).toUpperCase();
      const year = a.collection_name.slice(idx + 1);
      const name = ACT_NAMES[short] ?? short;
      return {
        label: `${name} ${year}`.trim(),
        actShort: short,
        actYear: year,
        collectionName: a.collection_name,
      };
    })
    .sort((a, b) => a.label.localeCompare(b.label));
}

export async function postQuery(req: QueryRequest): Promise<QueryResponse> {
  const res = await fetch(`${BASE}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<QueryResponse>;
}

export async function uploadAct(
  file: File,
  actName: string,
  actShort: string,
  actYear: string,
): Promise<UploadResponse> {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("act_name", actName);
  fd.append("act_short", actShort);
  fd.append("act_year", actYear);
  const res = await fetch(`${BASE}/acts/upload`, { method: "POST", body: fd });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<UploadResponse>;
}

export async function getSection(
  actShort: string,
  actYear: string,
  num: string,
): Promise<SectionResponse> {
  return getJSON<SectionResponse>(
    `/acts/${encodeURIComponent(actShort)}_${encodeURIComponent(actYear)}/sections/${encodeURIComponent(num)}`,
  );
}
