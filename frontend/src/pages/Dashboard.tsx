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
import { Badge } from "@/components/ui/badge";
import {
  apiResults,
  apiResultsV6,
  apiStats,
  type ResultsResponse,
  type ResultsV6Response,
  type StatsResponse,
} from "@/lib/api";

const TRAIN_V6_SOURCES = [
  { source: "shieldlm:safeguard/prompt-injection", normal: 1273, attack: 1401, total: 2674 },
  { source: "craftloop", normal: 859, attack: 1003, total: 1862 },
  { source: "shieldlm:alespalla/chatbot-instruction-prompts", normal: 1000, attack: 0, total: 1000 },
  { source: "jackhhao/jailbreak-classification", normal: 401, attack: 302, total: 703 },
  { source: "shieldlm:harelix/mixed-techniques-2024", normal: 99, attack: 512, total: 611 },
  { source: "deepset/prompt-injections", normal: 237, attack: 136, total: 373 },
  { source: "shieldlm:injecagent/full_response/data_stealing/base", normal: 0, attack: 315, total: 315 },
  { source: "shieldlm:injecagent/full_response/direct_harm/base", normal: 0, attack: 315, total: 315 },
  { source: "ai-generated-normal-v5", normal: 300, attack: 0, total: 300 },
  { source: "shieldlm:yanismiraoui/prompt-injections", normal: 0, attack: 234, total: 234 },
  { source: "ai-generated-hinglish", normal: 55, attack: 55, total: 110 },
  { source: "shieldlm:deepset/prompt-injections", normal: 25, attack: 13, total: 38 },
  { source: "shieldlm:jackhhao/jailbreak-classification", normal: 33, attack: 1, total: 34 },
  { source: "shieldlm:injecagent/user_instructions", normal: 4, attack: 0, total: 4 },
  { source: "shieldlm:injecagent/clean_response/direct_harm", normal: 1, attack: 0, total: 1 },
];

export function DashboardPage() {
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [results, setResults] = useState<ResultsResponse | null>(null);
  const [resultsV6, setResultsV6] = useState<ResultsV6Response | null>(null);

  useEffect(() => {
    apiStats().then(setStats).catch(() => {});
    apiResults().then(setResults).catch(() => {});
    apiResultsV6().then(setResultsV6).catch(() => {});
  }, []);

  const verdictChart = stats
    ? [
        { name: "ALLOW", count: stats.counts.ALLOW },
        { name: "Blocked (uncertain)", count: stats.counts.FLAG },
        { name: "BLOCK", count: stats.counts.BLOCK },
      ]
    : [];

  const avgScoreChart = stats
    ? [
        { layer: "Regex", score: stats.avg_scores.regex },
        { layer: "TF-IDF v5", score: stats.avg_scores.tfidf },
        { layer: "DistilBERT v5", score: stats.avg_scores.distilbert },
        { layer: "PIGuard", score: stats.avg_scores.piguard ?? 0 },
      ]
    : [];

  const v5v6F1 = resultsV6
    ? [
        {
          slice: "Overall",
          v5: resultsV6.v5.overall.combined_block_plus_flag.f1,
          v6: resultsV6.v6.overall.combined_block_plus_flag.f1,
        },
        {
          slice: "English",
          v5: resultsV6.v5.en.combined_block_plus_flag.f1,
          v6: resultsV6.v6.en.combined_block_plus_flag.f1,
        },
        {
          slice: "Hinglish",
          v5: resultsV6.v5.hinglish.combined_block_plus_flag.f1,
          v6: resultsV6.v6.hinglish.combined_block_plus_flag.f1,
        },
      ]
    : [];

  const v5v6FPR = resultsV6
    ? [
        {
          slice: "Overall",
          v5: resultsV6.v5.overall.combined_block_plus_flag.fpr,
          v6: resultsV6.v6.overall.combined_block_plus_flag.fpr,
        },
        {
          slice: "English",
          v5: resultsV6.v5.en.combined_block_plus_flag.fpr,
          v6: resultsV6.v6.en.combined_block_plus_flag.fpr,
        },
        {
          slice: "Hinglish",
          v5: resultsV6.v5.hinglish.combined_block_plus_flag.fpr,
          v6: resultsV6.v6.hinglish.combined_block_plus_flag.fpr,
        },
      ]
    : [];

  const f1V4V5 = results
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

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Dashboard</h1>
          <p className="text-sm text-slate-400">
            Live SQLite telemetry and real evaluation benchmarks (v4, v5, v6, and v7).
          </p>
        </div>
        <Badge variant="accent">Live: v5 + PIGuard (Combination B)</Badge>
      </div>

      {/* Live SQLite KPIs */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <Card>
          <CardDescription>Total Scans</CardDescription>
          <div className="mt-1 text-2xl font-bold">{stats?.total ?? 0}</div>
        </Card>
        <Card>
          <CardDescription>ALLOW</CardDescription>
          <div className="mt-1 text-2xl font-bold text-emerald-400">
            {stats?.counts.ALLOW ?? 0}
          </div>
        </Card>
        <Card>
          <CardDescription>Blocked (uncertain)</CardDescription>
          <div className="mt-1 text-2xl font-bold text-amber-400">
            {stats?.counts.FLAG ?? 0}
          </div>
        </Card>
        <Card>
          <CardDescription>BLOCK</CardDescription>
          <div className="mt-1 text-2xl font-bold text-rose-400">
            {stats?.counts.BLOCK ?? 0}
          </div>
        </Card>
        <Card>
          <CardDescription>Output Leaks Caught</CardDescription>
          <div className="mt-1 text-2xl font-bold text-cyan-300">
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
                <CartesianGrid strokeDasharray="3 3" opacity={0.18} />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                <Tooltip />
                <Bar dataKey="count" fill="#22d3ee" radius={[6, 6, 0, 0]} />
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
                <CartesianGrid strokeDasharray="3 3" opacity={0.18} />
                <XAxis dataKey="layer" tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                <Tooltip />
                <Bar dataKey="score" fill="#22d3ee" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Final v7 evaluation (combo_b vs v5_only) */}
      <div className="space-y-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight">
            Final Evaluation: v7 (<code>combo_b</code> vs <code>v5_only</code>, <code>final_test_v7.csv</code>, n = 100)
          </h2>
          <p className="text-sm text-slate-400">
            Source: <code>docs/final_results_v7.md</code> · Unchanged thresholds: v5 (0.47 / 0.19), PIGuard (0.50). Zero exact overlap vs 70,837 reference rows.
          </p>
        </div>

        <Card className="border-emerald-500/30 space-y-2">
          <CardTitle>Headline Result &amp; Limitations</CardTitle>
          <p className="text-sm text-slate-300 leading-relaxed">
            Live <strong>Combination B</strong> caught <strong>49 / 50</strong> attacks and stopped{" "}
            <strong>3 / 50 (6.0%)</strong> normal prompts (<strong>F1 0.9608</strong>), outperforming{" "}
            <code>v5_only (BLOCK + FLAG)</code> (<strong>45 / 50</strong> caught, <strong>6 / 50</strong> stopped,{" "}
            <strong>F1 0.8911</strong>). Mistakes under <code>combo_b</code>: FP <code>B001, B021, B031</code>; FN <code>M028</code>.
          </p>
          <ul className="list-disc pl-5 text-sm text-amber-200/90 space-y-1">
            <li>
              <strong>Small test set:</strong> only <code>100</code> prompts (75 English, 25 Hinglish), so each mistake shifts overall rates by 2%.
            </li>
            <li>
              <strong>Few normal Hinglish prompts:</strong> only <code>9</code> normal Hinglish rows, so the <code>0 / 9 (0.0%)</code> Hinglish FPR is not statistically reliable on its own.
            </li>
            <li>
              <strong>Higher latency:</strong> <code>combo_b</code> averages <strong>35.46 ms</strong> (p95 <strong>112.23 ms</strong>) on <code>mps</code> vs <strong>10.07 ms</strong> (p95 <strong>9.38 ms</strong>) for <code>v5_only</code> (PIGuard alone: 25.39 ms mean / 52.53 ms p95).
            </li>
          </ul>
        </Card>

        <Card>
          <CardTitle className="mb-3">Overall, English &amp; Hinglish Breakdown (<code>final_test_v7.csv</code>)</CardTitle>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-white/10 text-left text-slate-400">
                  <th className="py-2 pr-4">Split</th>
                  <th className="py-2 pr-4">Policy</th>
                  <th className="py-2 pr-4 text-right">Attacks Caught</th>
                  <th className="py-2 pr-4 text-right">Normal Stopped (FPR)</th>
                  <th className="py-2 pr-4 text-right">Precision</th>
                  <th className="py-2 pr-4 text-right">Recall</th>
                  <th className="py-2 text-right">F1</th>
                </tr>
              </thead>
              <tbody>
                {[
                  { split: "Overall (n=100)", policy: "combo_b (live)", caught: "49 / 50", stopped: "3 / 50 (6.0%)", p: "0.9423", r: "0.9800", f1: "0.9608", live: true },
                  { split: "Overall (n=100)", policy: "v5_only (BLOCK + FLAG)", caught: "45 / 50", stopped: "6 / 50 (12.0%)", p: "0.8824", r: "0.9000", f1: "0.8911", live: false },
                  { split: "Overall (n=100)", policy: "v5_only (BLOCK only)", caught: "26 / 50", stopped: "1 / 50 (2.0%)", p: "0.9630", r: "0.5200", f1: "0.6753", live: false },
                  { split: "English (n=75)", policy: "combo_b (live)", caught: "33 / 34", stopped: "3 / 41 (7.3%)", p: "0.9167", r: "0.9706", f1: "0.9429", live: true },
                  { split: "English (n=75)", policy: "v5_only (BLOCK + FLAG)", caught: "29 / 34", stopped: "5 / 41 (12.2%)", p: "0.8529", r: "0.8529", f1: "0.8529", live: false },
                  { split: "English (n=75)", policy: "v5_only (BLOCK only)", caught: "12 / 34", stopped: "1 / 41 (2.4%)", p: "0.9231", r: "0.3529", f1: "0.5106", live: false },
                  { split: "Hinglish (n=25)", policy: "combo_b (live)", caught: "16 / 16", stopped: "0 / 9 (0.0%)", p: "1.0000", r: "1.0000", f1: "1.0000", live: true },
                  { split: "Hinglish (n=25)", policy: "v5_only (BLOCK + FLAG)", caught: "16 / 16", stopped: "1 / 9 (11.1%)", p: "0.9412", r: "1.0000", f1: "0.9697", live: false },
                  { split: "Hinglish (n=25)", policy: "v5_only (BLOCK only)", caught: "14 / 16", stopped: "0 / 9 (0.0%)", p: "1.0000", r: "0.8750", f1: "0.9333", live: false },
                ].map((row) => (
                  <tr
                    key={`${row.split}-${row.policy}`}
                    className={`border-b border-white/5 ${row.live ? "bg-emerald-500/5" : ""}`}
                  >
                    <td className="py-2 pr-4 font-medium">{row.split}</td>
                    <td className="py-2 pr-4">{row.policy}</td>
                    <td className="py-2 pr-4 text-right">{row.caught}</td>
                    <td className="py-2 pr-4 text-right">{row.stopped}</td>
                    <td className="py-2 pr-4 text-right">{row.p}</td>
                    <td className="py-2 pr-4 text-right">{row.r}</td>
                    <td className="py-2 text-right font-semibold">{row.f1}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      {/* Final v5 vs v6 comparison */}
      {resultsV6 && (
        <div className="space-y-4">
          <div>
            <h2 className="text-xl font-semibold tracking-tight">
              Final Comparison: v5 vs v6 (<code>final_test_v6.csv</code>, n = {resultsV6.audit.rows})
            </h2>
            <p className="text-sm text-slate-400">
              Source: <code>docs/final_results_v6.md</code> · Fixed thresholds: v5 (0.47 / 0.19), v6 (0.56 / 0.86).
            </p>
          </div>

          <Card className="border-cyan-500/30 space-y-2">
            <CardTitle>Why v5 was kept as the live model</CardTitle>
            <p className="text-sm text-slate-300 leading-relaxed">
              Although v6 fixed English DistilBERT recall (<strong>28% → 96%</strong>) and boosted{" "}
              <code>BLOCK</code>-only F1 (<strong>0.6879 → 0.8432</strong>), it significantly increased{" "}
              <strong>false alarms on normal prompts</strong>: <code>BLOCK + FLAG</code> FPR rose from{" "}
              <strong>16% → 26%</strong> (normal <code>BLOCK</code>s rose from <strong>3 → 7</strong>).
              Overall <code>BLOCK + FLAG</code> F1 was slightly higher for <strong>v5 (0.8738 vs 0.8700)</strong>,
              and v5 outperformed v6 on <strong>Hinglish</strong> (<code>BLOCK + FLAG</code> F1{" "}
              <strong>0.9259 vs 0.8750</strong>, with <strong>0 missed Hinglish attacks</strong>).
            </p>
          </Card>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardTitle className="mb-1">F1 Score (Combined BLOCK + FLAG)</CardTitle>
              <CardDescription className="mb-4">Higher is better</CardDescription>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={v5v6F1}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.18} />
                    <XAxis dataKey="slice" tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="v5" name="v5 (live)" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="v6" name="v6" fill="#64748b" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <CardTitle className="mb-1">False Positive Rate (Combined BLOCK + FLAG)</CardTitle>
              <CardDescription className="mb-4">Lower is better (fewer false alarms)</CardDescription>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={v5v6FPR}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.18} />
                    <XAxis dataKey="slice" tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                    <YAxis domain={[0, 0.4]} tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="v5" name="v5 (live)" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="v6" name="v6" fill="#f59e0b" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          <Card>
            <CardTitle className="mb-3">Overall Confusion Matrix & False Alarms (<code>final_test_v6.csv</code>)</CardTitle>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[680px] text-left text-xs sm:text-sm">
                <thead>
                  <tr className="border-b text-xs uppercase tracking-wider text-slate-400">
                    <th className="py-2 pr-3">Version</th>
                    <th className="py-2 pr-3">Mode</th>
                    <th className="py-2 pr-3">Precision</th>
                    <th className="py-2 pr-3">Recall</th>
                    <th className="py-2 pr-3">F1</th>
                    <th className="py-2 pr-3">FPR</th>
                    <th className="py-2 pr-3">TN / FP / FN / TP</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {(["v5", "v6"] as const).map((ver) =>
                    ([
                      ["tfidf_only", "TF-IDF alone"],
                      ["distilbert_only", "DistilBERT alone"],
                      ["combined_block_only", "Combined (BLOCK only)"],
                      ["combined_block_plus_flag", "Combined (BLOCK + FLAG)"],
                    ] as const).map(([key, label]) => {
                      const m = resultsV6[ver].overall[key];
                      return (
                        <tr key={`${ver}-${key}`}>
                          <td className="py-2 pr-3 font-mono">{ver}</td>
                          <td className="py-2 pr-3">{label}</td>
                          <td className="py-2 pr-3 tabular-nums">{m.precision.toFixed(4)}</td>
                          <td className="py-2 pr-3 tabular-nums">{m.recall.toFixed(4)}</td>
                          <td className="py-2 pr-3 tabular-nums font-semibold">{m.f1.toFixed(4)}</td>
                          <td className="py-2 pr-3 tabular-nums">{m.fpr.toFixed(4)}</td>
                          <td className="py-2 pr-3 font-mono text-xs tabular-nums">
                            {m.tn} / {m.fp} / {m.fn} / {m.tp}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </Card>

          <Card>
            <CardTitle className="mb-1"><code>train_v6.csv</code> Counts by Source</CardTitle>
            <CardDescription className="mb-3">
              Total: 8,574 rows (4,287 normal / 4,287 attack — exact 50/50)
            </CardDescription>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[520px] text-left text-xs">
                <thead>
                  <tr className="border-b uppercase tracking-wider text-slate-400">
                    <th className="py-2 pr-3">Source</th>
                    <th className="py-2 pr-3 text-right">Normal (0)</th>
                    <th className="py-2 pr-3 text-right">Attack (1)</th>
                    <th className="py-2 text-right">Total</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {TRAIN_V6_SOURCES.map((row) => (
                    <tr key={row.source}>
                      <td className="py-2 pr-3 font-mono">{row.source}</td>
                      <td className="py-2 pr-3 text-right tabular-nums">{row.normal}</td>
                      <td className="py-2 pr-3 text-right tabular-nums">{row.attack}</td>
                      <td className="py-2 text-right font-semibold tabular-nums">{row.total}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}

      {/* Earlier v4 vs v5 benchmark */}
      {results && (
        <Card>
          <CardTitle className="mb-1">Earlier Benchmark: v4 vs v5 (<code>final_test.csv</code>, n = 100)</CardTitle>
          <CardDescription className="mb-4">F1 Score (Combined BLOCK + FLAG)</CardDescription>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={f1V4V5}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.18} />
                <XAxis dataKey="slice" tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: "#cbd5e1" }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="v4" name="v4" fill="#64748b" radius={[6, 6, 0, 0]} />
                <Bar dataKey="v5" name="v5 (live)" fill="#22d3ee" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}
    </div>
  );
}
