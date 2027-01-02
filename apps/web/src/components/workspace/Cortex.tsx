"use client";

import { useAutoSage, STAGE_NAMES } from "@/lib/store";
import type { Project } from "@/lib/types";
import { Activity, AlertTriangle, Info, X, CheckCircle2, Zap } from "lucide-react";
import { cn } from "@/lib/utils";
import { useState } from "react";
import { toast } from "sonner";

export function Cortex({ project }: { project: Project }) {
  const { applyInsight, dismissInsight } = useAutoSage();
  const [filter, setFilter] = useState<"all" | "pending" | "critical">("pending");
  const [busyInsightId, setBusyInsightId] = useState<string | null>(null);

  // dedupe and filter insights
  const seen = new Set<string>();
  const allInsights = project.insights
    .filter(i => {
      const key = `${i.stage}:${i.type}:${i.title}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .sort((a, b) => {
      const sevRank = { critical: 0, warning: 1, info: 2 };
      if (sevRank[a.severity] !== sevRank[b.severity]) {
        return sevRank[a.severity] - sevRank[b.severity];
      }
      return b.createdAt - a.createdAt;
    });

  const filtered = allInsights.filter(i => {
    if (filter === "pending") return i.status === "pending";
    if (filter === "critical") return i.severity === "critical" && i.status === "pending";
    return true;
  });

  const pendingCount = allInsights.filter(i => i.status === "pending").length;
  const criticalCount = allInsights.filter(i => i.severity === "critical" && i.status === "pending").length;

  return (
    <div className="h-full flex flex-col">
      {/* Header */}
      <div className="h-10 border-b border-stone-200 flex items-center px-3 justify-between shrink-0">
        <div className="flex items-center gap-1.5">
          <Activity className="w-3.5 h-3.5 text-stone-700" />
          <span className="text-xs font-medium">Cortex</span>
          {criticalCount > 0 && (
            <span className="px-1.5 py-0.5 text-[9px] bg-red-100 text-red-700 rounded font-medium">
              {criticalCount} critical
            </span>
          )}
        </div>
        <div className="flex gap-1">
          <FilterChip label="All" count={allInsights.length} active={filter === "all"} onClick={() => setFilter("all")} />
          <FilterChip label="Pending" count={pendingCount} active={filter === "pending"} onClick={() => setFilter("pending")} />
        </div>
      </div>

      {/* Insights list */}
      <div className="flex-1 overflow-y-auto">
        {filtered.length === 0 ? (
          <div className="p-6 text-center">
            <CheckCircle2 className="w-8 h-8 text-emerald-400 mx-auto mb-2" />
            <p className="text-xs text-stone-500">
              {filter === "pending" ? "No pending insights. AutoSage is monitoring." :
               filter === "critical" ? "No critical issues right now." :
               "No insights yet. Upload a dataset to begin."}
            </p>
          </div>
        ) : (
          <div className="divide-y divide-stone-100">
            {filtered.map(insight => (
              <div
                key={insight.id}
                className={cn(
                  "p-3 space-y-1.5 group",
                  insight.status === "applied" && "bg-emerald-50/50",
                  insight.status === "dismissed" && "opacity-50"
                )}
              >
                <div className="flex items-start gap-2">
                  <SeverityIcon severity={insight.severity} />
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-1.5 mb-0.5">
                      <span className="text-[10px] text-stone-400 uppercase tracking-wide">
                        {STAGE_NAMES[insight.stage as keyof typeof STAGE_NAMES] || insight.stage}
                      </span>
                      <span className={cn(
                        "text-[9px] px-1 py-0.5 rounded font-medium",
                        insight.severity === "critical" ? "bg-red-100 text-red-700" :
                        insight.severity === "warning" ? "bg-amber-100 text-amber-700" :
                        "bg-stone-100 text-stone-600"
                      )}>
                        {insight.severity}
                      </span>
                      {insight.status === "applied" && (
                        <span className="text-[9px] px-1 py-0.5 rounded bg-emerald-100 text-emerald-700 font-medium">applied</span>
                      )}
                    </div>
                    <p className="text-xs font-medium text-stone-800">{insight.title}</p>
                    <p className="text-[11px] text-stone-600 leading-snug">{insight.message}</p>
                    <details className="text-[11px] text-stone-500 mt-1">
                      <summary className="cursor-pointer hover:text-stone-700 select-none">Why</summary>
                      <p className="mt-1 leading-snug">{insight.why}</p>
                    </details>
                  </div>
                </div>

                {insight.status === "pending" && (
                  <div className="flex gap-1 pl-5">
                    {insight.suggestedAction && (
                      <button
                        disabled={busyInsightId === insight.id}
                        onClick={async () => {
                          setBusyInsightId(insight.id);
                          try {
                            await applyInsight(insight.id);
                            toast.success(insight.suggestedAction?.label || "Applied insight action");
                          } catch (e: any) {
                            toast.error(e?.message || "Failed to apply insight action");
                          } finally {
                            setBusyInsightId(null);
                          }
                        }}
                        className="text-[10px] px-2 py-1 bg-stone-900 text-white rounded hover:bg-stone-800 disabled:opacity-50 flex items-center gap-1"
                      >
                        <Zap className="w-2.5 h-2.5" />
                        {busyInsightId === insight.id ? "Working…" : insight.suggestedAction.label}
                      </button>
                    )}
                    <button
                      disabled={busyInsightId === insight.id}
                      onClick={() => dismissInsight(insight.id)}
                      className="text-[10px] px-2 py-1 text-stone-500 hover:bg-stone-100 rounded disabled:opacity-50"
                    >
                      Dismiss
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function FilterChip({ label, count, active, onClick }: { label: string; count: number; active: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className={cn(
        "text-[10px] px-1.5 py-0.5 rounded transition",
        active ? "bg-stone-900 text-white" : "text-stone-500 hover:bg-stone-100"
      )}
    >
      {label} ({count})
    </button>
  );
}

function SeverityIcon({ severity }: { severity: "info" | "warning" | "critical" }) {
  if (severity === "critical") return <AlertTriangle className="w-3.5 h-3.5 text-red-500 mt-0.5 shrink-0" />;
  if (severity === "warning") return <AlertTriangle className="w-3.5 h-3.5 text-amber-500 mt-0.5 shrink-0" />;
  return <Info className="w-3.5 h-3.5 text-stone-400 mt-0.5 shrink-0" />;
}
