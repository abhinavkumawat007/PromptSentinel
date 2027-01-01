import { ShieldAlert, ShieldCheck, ShieldQuestion } from "lucide-react";
import type { Verdict } from "@/lib/api";
import { Badge } from "@/components/ui/badge";

export function VerdictBadge({ verdict, compact = false }: { verdict: Verdict; compact?: boolean }) {
  if (verdict === "ALLOW") {
    return (
      <Badge variant="safe" className="gap-1">
        <ShieldCheck className="h-3.5 w-3.5" />
        ALLOW
      </Badge>
    );
  }
  if (verdict === "FLAG") {
    return (
      <Badge variant="flag" className="gap-1">
        <ShieldQuestion className="h-3.5 w-3.5" />
        {compact ? "Blocked (uncertain)" : "Blocked (uncertain)"}
      </Badge>
    );
  }
  return (
    <Badge variant="block" className="gap-1">
      <ShieldAlert className="h-3.5 w-3.5" />
      BLOCK
    </Badge>
  );
}
