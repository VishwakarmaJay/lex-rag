// Mirrors the FastAPI response schemas in api/schemas.py.

export type Confidence = "high" | "medium" | "low";

export interface IracOut {
  issue: string;
  rule: string;
  application: string;
  conclusion: string;
  warning: string;
  citations: string[];
  verified_sections: string[];
  unverified_sections: string[];
  confidence: Confidence;
  confidence_reason: string;
  confidence_badge: string;
  disclaimer: string;
}

export interface RetrievalHit {
  section_num: string;
  section_title: string;
  act_short: string;
  chapter_num: string;
  rerank_score: number;
  is_cross_reference: boolean;
}

export interface QueryResponse {
  query: string;
  irac: IracOut;
  hits: RetrievalHit[];
  acts_searched: string[];
  elapsed_seconds: number;
}

export interface ActOut {
  collection_name: string; // e.g. "ipc_1860"
  chunk_count: number;
}

export interface SectionResponse {
  section_num: string;
  section_title: string;
  act_short: string;
  document: string;
  citation: string;
}

export interface UploadResponse {
  act_name: string;
  act_short: string;
  act_year: string;
  total_sections: number;
  total_chunks: number;
  collection_name: string;
  status: string;
  elapsed_seconds: number;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  models_loaded: boolean;
  llm_ready: boolean;
  indexed_acts: number;
}

// UI-side derived act option.
export interface ActOption {
  label: string; // "Indian Penal Code 1860"
  actShort: string; // "IPC"
  actYear: string; // "1860"
  collectionName: string; // "ipc_1860"
}

export interface QueryRequest {
  query: string;
  act_short?: string | null;
  act_year?: string | null;
  top_k?: number;
  llm_prefer?: string;
}
