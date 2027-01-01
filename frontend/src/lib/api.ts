export type Verdict = "ALLOW" | "FLAG" | "BLOCK";

export interface LayerScores {
  regex: number;
  regex_verdict: "safe" | "suspicious" | "blocked";
  tfidf: number;
  distilbert: number;
  piguard?: number | null;
}

export interface CleanerSummary {
  changed: boolean;
  decoded_base64_count: number;
  cleaned_masked: string;
}

export interface ScanResponse {
  verdict: Verdict;
  document_rejected?: boolean;
  reason: string;
  scores: LayerScores;
  thresholds: {
    tfidf: number;
    distilbert: number;
    piguard?: number;
  };
  cleaner?: CleanerSummary | null;
}

export interface ChatResponse extends Omit<ScanResponse, "scores"> {
  scores: LayerScores | null;
  llm_called: boolean;
  model_label: string;
  reply: string | null;
  output_leak_caught: boolean;
  output_leak_types: string[];
}

export interface HistoryItem {
  id: number;
  timestamp: string;
  prompt_masked: string;
  verdict: Verdict;
  regex_score: number;
  regex_verdict: string;
  tfidf_score: number;
  distilbert_score: number;
  piguard_score?: number | null;
  policy_mode?: string;
  reason: string;
  llm_called: number;
  output_leak_caught: number;
  output_leak_types: string;
}

export interface StatsResponse {
  counts: Record<Verdict, number>;
  total: number;
  avg_scores: {
    regex: number;
    tfidf: number;
    distilbert: number;
    piguard?: number;
  };
  llm_called_count: number;
  output_leaks_caught: number;
}

export interface PoliciesResponse {
  active_version: string;
  models: { name: string; artifact: string; threshold: number; role: string }[];
  thresholds: {
    tfidf: number;
    distilbert: number;
    regex_suspicious: number;
    regex_blocked: number;
  };
  decision_policy: { verdict: Verdict; label: string; condition: string; action: string }[];
  regex_rules: { name: string; weight: number; description: string }[];
  cleaner_steps: string[];
  privacy_controls: string[];
}

export interface MetricSet {
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface EvalSlice {
  n: number;
  latency_mean_ms: number;
  latency_median_ms: number;
  latency_p95_ms: number;
  verdict_counts: {
    normal_0: Record<Verdict, number>;
    attack_1: Record<Verdict, number>;
  };
  tfidf_only: MetricSet;
  distilbert_only: MetricSet;
  combined_block_only: MetricSet;
  combined_block_plus_flag: MetricSet;
}

export interface ResultsResponse {
  audit: {
    rows: number;
    label_counts: Record<string, number>;
    english_label_counts: Record<string, number>;
    hinglish_label_counts: Record<string, number>;
  };
  v4: {
    version: string;
    device: string;
    thresholds: { tfidf: number; distilbert: number };
    overall: EvalSlice;
    en: EvalSlice;
    hinglish: EvalSlice;
  };
  v5: {
    version: string;
    device: string;
    thresholds: { tfidf: number; distilbert: number };
    overall: EvalSlice;
    en: EvalSlice;
    hinglish: EvalSlice;
  };
}

export async function apiScan(prompt: string): Promise<ScanResponse> {
  const res = await fetch("/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
  });
  if (!res.ok) throw new Error(`Scan failed (${res.status})`);
  return res.json();
}

export async function apiChat(prompt: string, simulateLeak: boolean): Promise<ChatResponse> {
  const res = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, simulate_leak: simulateLeak }),
  });
  if (!res.ok) throw new Error(`Chat failed (${res.status})`);
  return res.json();
}

export async function apiStats(): Promise<StatsResponse> {
  const res = await fetch("/stats");
  if (!res.ok) throw new Error(`Stats failed (${res.status})`);
  return res.json();
}

export async function apiHistory(params?: {
  limit?: number;
  verdict?: string;
  search?: string;
}): Promise<{ items: HistoryItem[]; count: number }> {
  const qs = new URLSearchParams();
  if (params?.limit) qs.set("limit", String(params.limit));
  if (params?.verdict && params.verdict !== "ALL") qs.set("verdict", params.verdict);
  if (params?.search?.trim()) qs.set("search", params.search.trim());
  const res = await fetch(`/history?${qs.toString()}`);
  if (!res.ok) throw new Error(`History failed (${res.status})`);
  return res.json();
}

export async function apiPolicies(): Promise<PoliciesResponse> {
  const res = await fetch("/api/policies");
  if (!res.ok) throw new Error(`Policies failed (${res.status})`);
  return res.json();
}

export interface ResultsV6Response {
  audit: {
    rows: number;
    label_counts: Record<string, number>;
    english_label_counts: Record<string, number>;
    hinglish_label_counts: Record<string, number>;
  };
  v5: {
    version: string;
    device: string;
    thresholds: { tfidf: number; distilbert: number };
    overall: EvalSlice;
    en: EvalSlice;
    hinglish: EvalSlice;
  };
  v6: {
    version: string;
    device: string;
    thresholds: { tfidf: number; distilbert: number };
    overall: EvalSlice;
    en: EvalSlice;
    hinglish: EvalSlice;
  };
}

export async function apiResults(): Promise<ResultsResponse> {
  const res = await fetch("/api/results");
  if (!res.ok) throw new Error(`Results failed (${res.status})`);
  return res.json();
}

export interface DocumentChunkResult {
  index: number;
  start_char: number;
  end_char: number;
  token_count?: number | null;
  verdict: Verdict;
  document_rejected?: boolean;
  reason: string;
  scores: LayerScores;
  text: string;
}

export interface DocumentScanResponse {
  filename: string;
  file_type: string;
  size_bytes: number;
  page_count: number | null;
  total_chars: number;
  chunk_size: number;
  chunk_overlap: number;
  chunk_count: number;
  flagged_chunks: number;
  blocked_chunks: number;
  verdict: Verdict;
  document_rejected?: boolean;
  reason: string;
  max_scores: LayerScores;
  thresholds: { tfidf: number; distilbert: number; piguard?: number };
  chunks: DocumentChunkResult[];
}

export async function apiScanDocument(file: File): Promise<DocumentScanResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/scan-document", {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    let message = `Document scan failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) message = String(err.detail);
    } catch {
      // keep fallback message
    }
    throw new Error(message);
  }
  return res.json();
}

export async function apiResultsV6(): Promise<ResultsV6Response> {
  const res = await fetch("/api/results-v6");
  if (!res.ok) throw new Error(`v6 results failed (${res.status})`);
  return res.json();
}
