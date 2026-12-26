import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Card, CardDescription, CardTitle } from "@/components/ui/card";
import { apiResults, apiStats, type ResultsResponse, type StatsResponse } from "@/lib/api";

export function DashboardPage() {
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [results, setResults] = useState<ResultsResponse | null>(null);

  useEffect(() => {
    apiStats().then(setStats).catch(() => {});
    apiResults().then(setResults).catch(() => {});
  }, []);

  const verdictChart = stats
    ? [
        { name: "ALLOW", count: stats.counts.ALLOW },
        { name: "FLAG (review)", count: stats.counts.FLAG },
        { name: "BLOCK", count: stats.counts.BLOCK },
      ]
    : [];

  const avgScoreChart = stats
    ? [
        { layer: "Regex", score: stats.avg_scores.regex },
        { layer: "TF-IDF v5", score: stats.avg_scores.tfidf },
        { layer: "DistilBERT v5", score: stats.avg_scores.distilbert },
      ]
    : [];

  const f1Comparison = results
    ? [
        {
          slice: "Overall",
          v4: results.v4.overall.combined_block_plus_flag.f1,
          v5: results.v5.overall.combined_block_plus_flag.f1,
        },
        {
          slice: "English",
          v4: results.v4.en.combined_block_plus_flag.f1,
          v5: results.v5.en.combined_block_plus_flag.f1,
        },
        {
          slice: "Hinglish",
          v4: results.v4.hinglish.combined_block_plus_flag.f1,
          v5: results.v5.hinglish.combined_block_plus_flag.f1,
        },
      ]
    : [];

  const fprComparison = results
    ? [
        {
          slice: "Overall",
          v4: results.v4.overall.combined_block_plus_flag.fpr,
          v5: results.v5.overall.combined_block_plus_flag.fpr,
        },
        {
          slice: "English",
          v4: results.v4.en.combined_block_plus_flag.fpr,
          v5: results.v5.en.combined_block_plus_flag.fpr,
        },
        {
          slice: "Hinglish",
          v4: results.v4.hinglish.combined_block_plus_flag.fpr,
          v5: results.v5.hinglish.combined_block_plus_flag.fpr,
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Dashboard</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Live SQLite traffic telemetry and real v4 vs v5 evaluation benchmarks on final_test.csv.
        </p>
      </div>

      {/* Live SQLite KPIs */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <Card>
          <CardDescription>Total Scans</CardDescription>
          <div className="mt-1 text-2xl font-bold">{stats?.total ?? 0}</div>
        </Card>
        <Card>
          <CardDescription>ALLOW</CardDescription>
          <div className="mt-1 text-2xl font-bold text-emerald-600 dark:text-emerald-400">
            {stats?.counts.ALLOW ?? 0}
          </div>
        </Card>
        <Card>
          <CardDescription>FLAG (held for review)</CardDescription>
          <div className="mt-1 text-2xl font-bold text-amber-600 dark:text-amber-400">
            {stats?.counts.FLAG ?? 0}
          </div>
        </Card>
        <Card>
          <CardDescription>BLOCK</CardDescription>
          <div className="mt-1 text-2xl font-bold text-rose-600 dark:text-rose-400">
            {stats?.counts.BLOCK ?? 0}
          </div>
        </Card>
        <Card>
          <CardDescription>Output Leaks Caught</CardDescription>
          <div className="mt-1 text-2xl font-bold text-indigo-600 dark:text-indigo-400">
            {stats?.output_leaks_caught ?? 0}
          </div>
        </Card>
      </div>

      {/* Live Charts */}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardTitle className="mb-1">Live Verdict Distribution</CardTitle>
          <CardDescription className="mb-4">From SQLite scan history</CardDescription>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={verdictChart}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#6366f1" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardTitle className="mb-1">Average Layer Scores</CardTitle>
          <CardDescription className="mb-4">Mean score per layer across logged scans</CardDescription>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={avgScoreChart}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="layer" tick={{ fontSize: 12 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="score" fill="#10b981" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Real v4 vs v5 Evaluation */}
      {results && (
        <div className="space-y-4">
          <div>
            <h2 className="text-xl font-semibold tracking-tight">
              Evaluation Benchmark: v4 vs v5 (final_test.csv)
            </h2>
            <p className="text-sm text-slate-500 dark:text-slate-400">
              Loaded directly from <code>models/eval_final_v4_vs_v5.json</code> ({results.audit.rows} rows: 50 English, 50 Hinglish).
            </p>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardTitle className="mb-1">F1 Score (Combined BLOCK + FLAG)</CardTitle>
              <CardDescription className="mb-4">Higher is better</CardDescription>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={f1Comparison}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="slice" tick={{ fontSize: 12 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="v4" name="v4" fill="#94a3b8" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="v5" name="v5" fill="#6366f1" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <CardTitle className="mb-1">False Positive Rate (Combined BLOCK + FLAG)</CardTitle>
              <CardDescription className="mb-4">Lower is better</CardDescription>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={fprComparison}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="slice" tick={{ fontSize: 12 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="v4" name="v4" fill="#f59e0b" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="v5" name="v5" fill="#10b981" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
