import { useRef, useState } from "react";
import { motion, AnimatePresence } from "motion/react";
import { AlertCircle, FileText, Loader2, Shield, Upload } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardDescription, CardTitle } from "@/components/ui/card";
import { VerdictBadge } from "@/components/ui/verdict-badge";
import { apiScanDocument, type DocumentScanResponse } from "@/lib/api";

const MAX_BYTES = 5 * 1024 * 1024;
const ALLOWED_EXTS = [".txt", ".pdf", ".docx"];

export function DocumentScanPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DocumentScanResponse | null>(null);
  const [showAllChunks, setShowAllChunks] = useState(false);

  function pickFile(file: File | null) {
    setError(null);
    setResult(null);
    if (!file) {
      setSelectedFile(null);
      return;
    }
    const lower = file.name.toLowerCase();
    if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) {
      setSelectedFile(null);
      setError("Unsupported file type. Please choose a .txt, .pdf, or .docx file.");
      return;
    }
    if (file.size === 0) {
      setSelectedFile(null);
      setError("The selected file is empty.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setSelectedFile(null);
      setError("File exceeds the 5 MB size limit.");
      return;
    }
    setSelectedFile(file);
  }

  async function handleScan() {
    if (!selectedFile) {
      setError("Please select a TXT, PDF, or DOCX file first.");
      return;
    }
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await apiScanDocument(selectedFile);
      setResult(data);
      setShowAllChunks(data.blocked_chunks === 0 && data.flagged_chunks === 0);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not scan document.");
    } finally {
      setLoading(false);
    }
  }

  const visibleChunks = result
    ? showAllChunks
      ? result.chunks
      : result.chunks.filter((c) => c.verdict !== "ALLOW")
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Document Scan</h1>
        <p className="text-sm text-slate-400">
          Safely inspect TXT, PDF, or DOCX files (up to 5 MB) in memory using overlapping chunks
          and the existing v5 pipeline. Files are never saved to disk or executed.
        </p>
      </div>

      <Card className="space-y-5">
        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            pickFile(e.dataTransfer.files?.[0] ?? null);
          }}
          className="flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-cyan-400/35 bg-slate-950/40 px-6 py-10 text-center transition hover:border-cyan-300/60"
        >
          <span className="flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-400/35 bg-cyan-500/10 text-cyan-300">
            <Upload className="h-6 w-6" />
          </span>
          <div className="space-y-1">
            <p className="text-sm font-medium text-slate-100">
              {selectedFile ? selectedFile.name : "Drop a TXT, PDF, or DOCX file here"}
            </p>
            <p className="text-xs text-slate-400">
              {selectedFile
                ? `${(selectedFile.size / 1024).toFixed(1)} KB selected · processed in memory only`
                : "Maximum size: 5 MB · plain text extracted safely, never executed"}
            </p>
          </div>
          <input
            ref={inputRef}
            type="file"
            accept=".txt,.pdf,.docx"
            className="hidden"
            onChange={(e) => pickFile(e.target.files?.[0] ?? null)}
          />
          <div className="flex flex-wrap justify-center gap-3 pt-1">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => inputRef.current?.click()}
            >
              <FileText className="h-4 w-4" />
              Choose file
            </Button>
            <Button
              type="button"
              size="sm"
              onClick={handleScan}
              disabled={!selectedFile || loading}
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Shield className="h-4 w-4" />}
              Scan document
            </Button>
          </div>
        </div>

        {error && (
          <div className="flex items-start gap-2.5 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-200">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
            <span>{error}</span>
          </div>
        )}
      </Card>

      <AnimatePresence mode="wait">
        {result && (
          <motion.div
            key={`${result.filename}-${result.chunk_count}-${result.verdict}`}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.22 }}
            className="space-y-6"
          >
            {/* Overall File Verdict */}
            <Card
              className={`border-2 space-y-4 ${
                result.verdict === "ALLOW"
                  ? "border-emerald-500/50"
                  : result.verdict === "FLAG"
                  ? "border-amber-500/50"
                  : "border-red-500/50"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-1">
                  <CardDescription>
                    Overall file verdict (strictest chunk)
                    {result.document_rejected || result.verdict !== "ALLOW" ? " · Document rejected" : ""}
                  </CardDescription>
                  <CardTitle className="text-lg">{result.filename}</CardTitle>
                </div>
                <VerdictBadge verdict={result.verdict} />
              </div>

              <p className="text-sm text-slate-300">{result.reason}</p>

              <div className="grid gap-3 pt-1 sm:grid-cols-2 lg:grid-cols-5">
                <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                  <p className="text-[11px] font-mono uppercase text-slate-400">Type / Size</p>
                  <p className="mt-1 text-sm font-semibold">
                    {result.file_type.toUpperCase()} · {(result.size_bytes / 1024).toFixed(1)} KB
                    {result.page_count !== null ? ` · ${result.page_count}p` : ""}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                  <p className="text-[11px] font-mono uppercase text-slate-400">Chunks (tokens)</p>
                  <p className="mt-1 text-sm font-semibold tabular-nums">
                    {result.chunk_count} ({result.chunk_size}t / {result.chunk_overlap}t overlap)
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                  <p className="text-[11px] font-mono uppercase text-slate-400">Max Regex</p>
                  <p className="mt-1 text-sm font-semibold tabular-nums">
                    {result.max_scores.regex.toFixed(2)} ({result.max_scores.regex_verdict})
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                  <p className="text-[11px] font-mono uppercase text-slate-400">Max TF-IDF (thr {result.thresholds.tfidf.toFixed(2)})</p>
                  <p className="mt-1 text-sm font-semibold tabular-nums">
                    {result.max_scores.tfidf.toFixed(4)}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                  <p className="text-[11px] font-mono uppercase text-slate-400">Max PIGuard (thr {(result.thresholds.piguard ?? 0.5).toFixed(2)})</p>
                  <p className="mt-1 text-sm font-semibold tabular-nums">
                    {result.max_scores.piguard !== null && result.max_scores.piguard !== undefined
                      ? result.max_scores.piguard.toFixed(4)
                      : "—"}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                  <p className="text-[11px] font-mono uppercase text-slate-400">Max DistilBERT (thr {result.thresholds.distilbert.toFixed(2)})</p>
                  <p className="mt-1 text-sm font-semibold tabular-nums">
                    {result.max_scores.distilbert.toFixed(4)}
                  </p>
                </div>
              </div>
            </Card>

            {/* Chunks section */}
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-lg font-semibold">
                  {showAllChunks
                    ? `All chunks (${result.chunks.length})`
                    : `Suspicious chunks (${visibleChunks.length} of ${result.chunks.length})`}
                </h2>
                <div className="flex items-center gap-2">
                  <Badge variant="block">{result.blocked_chunks} BLOCK</Badge>
                  <Badge variant="flag">{result.flagged_chunks} FLAG</Badge>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => setShowAllChunks((v) => !v)}
                  >
                    {showAllChunks ? "Show suspicious only" : "Show all chunks"}
                  </Button>
                </div>
              </div>

              {visibleChunks.length === 0 ? (
                <Card>
                  <p className="text-sm text-emerald-300">
                    No suspicious or blocked chunks found in this document.
                  </p>
                </Card>
              ) : (
                <div className="space-y-3">
                  {visibleChunks.map((chunk) => (
                    <Card
                      key={chunk.index}
                      className={`space-y-3 ${
                        chunk.verdict === "BLOCK"
                          ? "border-red-500/45 bg-red-500/[0.04]"
                          : chunk.verdict === "FLAG"
                          ? "border-amber-500/45 bg-amber-500/[0.04]"
                          : ""
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono text-xs text-cyan-300">
                            Chunk #{chunk.index}
                          </span>
                          <span className="font-mono text-[11px] text-slate-400">
                            chars {chunk.start_char}–{chunk.end_char}
                            {chunk.token_count ? ` · ${chunk.token_count} tok` : ""}
                          </span>
                          <VerdictBadge verdict={chunk.verdict} compact />
                        </div>
                        <span className="font-mono text-xs text-slate-300 tabular-nums">
                          Regex {chunk.scores.regex.toFixed(2)} · TF-IDF {chunk.scores.tfidf.toFixed(4)} · DistilBERT {chunk.scores.distilbert.toFixed(4)}
                          {chunk.scores.piguard !== null && chunk.scores.piguard !== undefined
                            ? ` · PIGuard ${chunk.scores.piguard.toFixed(4)}`
                            : ""}
                        </span>
                      </div>

                      <p className="text-xs text-slate-400">{chunk.reason}</p>

                      {/* Strictly rendered as plain text (never HTML) */}
                      <pre className="whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-slate-950/70 p-3 font-mono text-xs leading-relaxed text-slate-200">
                        {chunk.text}
                      </pre>
                    </Card>
                  ))}
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
