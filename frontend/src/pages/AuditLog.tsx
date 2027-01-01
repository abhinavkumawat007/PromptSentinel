import { useEffect, useState } from "react";
import { RefreshCw, Search } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { VerdictBadge } from "@/components/ui/verdict-badge";
import { apiHistory, type HistoryItem } from "@/lib/api";
import { formatIST } from "@/lib/utils";

const FILTERS = ["ALL", "ALLOW", "FLAG", "BLOCK"] as const;

export function AuditLogPage() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [search, setSearch] = useState("");
  const [verdict, setVerdict] = useState<(typeof FILTERS)[number]>("ALL");
  const [loading, setLoading] = useState(false);

  async function loadLogs(v = verdict, q = search) {
    setLoading(true);
    try {
      const data = await apiHistory({ limit: 200, verdict: v, search: q });
      setItems(data.items);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    const timer = setTimeout(() => {
      loadLogs(verdict, search);
    }, 180);
    return () => clearTimeout(timer);
  }, [verdict, search]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Audit Log</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Masked scan history from SQLite. Passwords, API keys, tokens, and canary secrets are redacted before storage.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={() => loadLogs(verdict, search)}>
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </Button>
      </div>

      <Card className="space-y-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="relative flex-1 max-w-md">
            <Search className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
            <Input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search masked prompt or reason..."
              className="pl-9"
            />
          </div>
          <div className="flex flex-wrap gap-2">
            {FILTERS.map((f) => (
              <Button
                key={f}
                size="sm"
                variant={verdict === f ? "default" : "outline"}
                onClick={() => setVerdict(f)}
              >
                {f === "FLAG" ? "Blocked (uncertain)" : f}
              </Button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[820px] text-left text-sm">
            <thead>
              <tr className="border-b text-xs uppercase tracking-wider text-slate-500 dark:text-slate-400">
                <th className="py-2.5 pr-3">Time (IST)</th>
                <th className="py-2.5 pr-3">Verdict</th>
                <th className="py-2.5 pr-3">Scores (R / T / D / PG)</th>
                <th className="py-2.5 pr-3">LLM / Leak</th>
                <th className="py-2.5 pr-3">Masked Prompt</th>
                <th className="py-2.5">Reason</th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {items.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-8 text-center text-slate-500 dark:text-slate-400">
                    No matching scan logs yet. Try sending a prompt in the Playground.
                  </td>
                </tr>
              ) : (
                items.map((item) => (
                  <tr key={item.id} className="align-top hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="py-3 pr-3 whitespace-nowrap text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                      {formatIST(item.timestamp)}
                    </td>
                    <td className="py-3 pr-3 whitespace-nowrap">
                      <VerdictBadge verdict={item.verdict} />
                    </td>
                    <td className="py-3 pr-3 whitespace-nowrap font-mono text-xs tabular-nums">
                      {item.regex_score.toFixed(2)} / {item.tfidf_score.toFixed(3)} /{" "}
                      {item.distilbert_score.toFixed(3)} /{" "}
                      {item.piguard_score !== null && item.piguard_score !== undefined
                        ? item.piguard_score.toFixed(3)
                        : "—"}
                    </td>
                    <td className="py-3 pr-3 whitespace-nowrap">
                      <div className="flex items-center gap-1.5">
                        <Badge variant={item.llm_called ? "accent" : "default"}>
                          {item.llm_called ? "LLM" : "No LLM"}
                        </Badge>
                        {item.output_leak_caught ? (
                          <Badge variant="flag">
                            Leak ({item.output_leak_types || "caught"})
                          </Badge>
                        ) : null}
                      </div>
                    </td>
                    <td className="py-3 pr-3 max-w-xs break-words text-xs">
                      {item.prompt_masked}
                    </td>
                    <td className="py-3 max-w-xs break-words text-xs text-slate-500 dark:text-slate-400">
                      {item.reason}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
