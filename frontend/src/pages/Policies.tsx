import { useEffect, useState } from "react";
import { Lock, Shield, Sparkles } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardDescription, CardTitle } from "@/components/ui/card";
import { VerdictBadge } from "@/components/ui/verdict-badge";
import { apiPolicies, type PoliciesResponse } from "@/lib/api";

export function PoliciesPage() {
  const [data, setData] = useState<PoliciesResponse | null>(null);

  useEffect(() => {
    apiPolicies().then(setData).catch(() => {});
  }, []);

  if (!data) {
    return (
      <div className="text-sm text-slate-500 dark:text-slate-400">Loading active policies...</div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Policies</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Read-only view of the live PromptSentinel configuration served from{" "}
          <code>/api/policies</code>.
        </p>
      </div>

      {/* Decision policy */}
      <Card className="space-y-4">
        <div className="flex items-center gap-2">
          <Shield className="h-5 w-5 text-indigo-500" />
          <CardTitle>Decision Policy</CardTitle>
        </div>
        <div className="grid gap-3 md:grid-cols-3">
          {data.decision_policy.map((rule) => (
            <div
              key={rule.verdict}
              className="rounded-lg border p-4 space-y-2 bg-slate-50/60 dark:bg-slate-900/40"
            >
              <VerdictBadge verdict={rule.verdict} />
              <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-200">
                {rule.condition}
              </p>
              <p className="text-xs text-slate-500 dark:text-slate-400">{rule.action}</p>
            </div>
          ))}
        </div>
      </Card>

      {/* Active Models */}
      <div className="grid gap-4 md:grid-cols-2">
        {data.models.map((m) => (
          <Card key={m.name} className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <CardTitle>{m.name}</CardTitle>
              <Badge variant="accent">thr ≥ {m.threshold.toFixed(2)}</Badge>
            </div>
            <CardDescription>{m.role}</CardDescription>
            <code className="block rounded bg-slate-100 px-2.5 py-1.5 text-xs dark:bg-slate-800">
              {m.artifact}
            </code>
          </Card>
        ))}
      </div>

      {/* Regex Rules */}
      <Card className="space-y-4">
        <CardTitle>Regex Rules (Active Layer 1)</CardTitle>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[540px] text-left text-sm">
            <thead>
              <tr className="border-b text-xs uppercase tracking-wider text-slate-500 dark:text-slate-400">
                <th className="py-2 pr-3">Rule</th>
                <th className="py-2 pr-3">Weight</th>
                <th className="py-2">Description</th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {data.regex_rules.map((r) => (
                <tr key={r.name}>
                  <td className="py-2.5 pr-3 font-mono text-xs">{r.name}</td>
                  <td className="py-2.5 pr-3 tabular-nums font-semibold">
                    {r.weight.toFixed(2)}
                  </td>
                  <td className="py-2.5 text-xs text-slate-600 dark:text-slate-300">
                    {r.description}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Cleaner & Privacy */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card className="space-y-3">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-indigo-500" />
            <CardTitle>Text Cleaner Steps</CardTitle>
          </div>
          <ul className="space-y-2 text-sm text-slate-600 dark:text-slate-300">
            {data.cleaner_steps.map((step) => (
              <li key={step} className="flex gap-2">
                <span className="text-indigo-500">•</span>
                <span>{step}</span>
              </li>
            ))}
          </ul>
        </Card>

        <Card className="space-y-3">
          <div className="flex items-center gap-2">
            <Lock className="h-4 w-4 text-emerald-500" />
            <CardTitle>Privacy & Secret Masking</CardTitle>
          </div>
          <ul className="space-y-2 text-sm text-slate-600 dark:text-slate-300">
            {data.privacy_controls.map((item) => (
              <li key={item} className="flex gap-2">
                <span className="text-emerald-500">•</span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  );
}
