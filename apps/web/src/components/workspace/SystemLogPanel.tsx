"use client";

import { useState, useEffect, useRef } from "react";
import { useAutoSage } from "@/lib/store";
import { Terminal, X, Search, Trash2 } from "lucide-react";
import { cn } from "@/lib/utils";

export function SystemLogPanel({ onClose }: { onClose: () => void }) {
  const { currentProjectId, projects, clearLogs } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [filter, setFilter] = useState<string>("");
  const [levelFilter, setLevelFilter] = useState<string>("all");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [project?.logs.length]);

  if (!project) return null;

  const filtered = project.logs.filter(l => {
    if (levelFilter !== "all" && l.level !== levelFilter) return false;
    if (filter && !l.message.toLowerCase().includes(filter.toLowerCase()) && !l.category.toLowerCase().includes(filter.toLowerCase())) return false;
    return true;
  });

  return (
    <div className="fixed bottom-4 left-4 w-[640px] h-[400px] bg-white border border-border rounded-lg shadow-xl flex flex-col z-50">
      {/* Header */}
      <div className="h-10 border-b border-border flex items-center px-3 justify-between shrink-0">
        <div className="flex items-center gap-1.5">
          <Terminal className="w-3.5 h-3.5 text-foreground" />
          <span className="text-xs font-medium">System Logs</span>
          <span className="text-[10px] text-muted-foreground">({project.logs.length} total)</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void clearLogs()}
            disabled={project.logs.length === 0}
            className="text-[11px] px-2 py-1 rounded text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-40 flex items-center gap-1"
            title="Clear system logs"
          >
            <Trash2 className="w-3 h-3" />
            Clear
          </button>
          <button type="button" onClick={onClose} className="text-muted-foreground hover:text-muted-foreground" aria-label="Close system logs">
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="border-b border-border p-2 flex items-center gap-2 shrink-0">
        <div className="relative flex-1">
          <Search className="w-3 h-3 absolute left-2 top-1/2 -translate-y-1/2 text-muted-foreground" />
          <input
            type="text"
            value={filter}
            onChange={e => setFilter(e.target.value)}
            placeholder="Filter logs…"
            className="w-full text-xs pl-7 pr-2 py-1 border border-border rounded"
          />
        </div>
        <select
          value={levelFilter}
          onChange={e => setLevelFilter(e.target.value)}
          className="text-xs px-2 py-1 border border-border rounded"
        >
          <option value="all">All levels</option>
          <option value="info">Info</option>
          <option value="audit">Audit</option>
          <option value="warn">Warn</option>
          <option value="error">Error</option>
          <option value="debug">Debug</option>
        </select>
      </div>

      {/* Logs */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto font-mono text-[11px] divide-y divide-border">
        {filtered.length === 0 ? (
          <div className="p-4 text-center text-muted-foreground">No logs match filters.</div>
        ) : (
          filtered.map(log => (
            <div key={log.id} className="px-3 py-1.5 flex items-start gap-2 hover:bg-muted">
              <span className="text-muted-foreground shrink-0">{new Date(log.timestamp).toLocaleTimeString()}</span>
              <span className={cn(
                "px-1 rounded text-[9px] uppercase font-medium shrink-0",
                log.level === "error" && "bg-red-100 text-red-700",
                log.level === "warn" && "bg-amber-100 text-amber-700",
                log.level === "audit" && "bg-blue-100 text-blue-700",
                log.level === "info" && "bg-muted text-muted-foreground",
                log.level === "debug" && "bg-muted text-muted-foreground",
              )}>{log.level}</span>
              <span className="text-muted-foreground shrink-0">[{log.category}]</span>
              <span className="text-foreground break-all">{log.message}</span>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
