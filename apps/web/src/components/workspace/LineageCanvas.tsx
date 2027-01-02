"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import * as api from "@/lib/api";
import { useAutoSage } from "@/lib/store";
import { generatePipelineSdkCode } from "@/lib/pipelineCodegen";
import type { LineageEdge, LineageNode, PipelineRunRecord, Project, ProjectLineage, StageId } from "@/lib/types";
import {
  Activity,
  Brain,
  Check,
  Code2,
  Copy,
  Database,
  Download,
  ExternalLink,
  GitBranch,
  Layers,
  Loader2,
  Maximize2,
  RefreshCw,
  Rocket,
  ShieldCheck,
  Workflow,
  X,
  Zap,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { cn } from "@/lib/utils";

type CategoryFilter = "all" | "dataset" | "training" | "governance" | "pipeline";
type DagTab = "graph" | "timeline" | "code";

const NODE_W = 228;
const NODE_H = 88;
const COL_GAP = 86;
const ROW_GAP = 22;
const PAD_X = 36;
const PAD_Y = 36;

interface PositionedNode {
  node: LineageNode;
  rank: number;
  x: number;
  y: number;
}

const KIND_TO_STAGE: Record<string, StageId> = {
  dataset: "refine",
  training_run: "train",
  model_artifact: "interpret",
  model_version: "evolve",
  deployment: "deploy",
  drift_report: "monitor",
  pipeline_step: "train",
};

function matchesFilter(node: LineageNode, filter: CategoryFilter): boolean {
  if (filter === "all") return true;
  if (filter === "dataset") return node.kind === "dataset";
  if (filter === "training") return node.kind === "training_run" || node.kind === "model_artifact";
  if (filter === "governance") return node.kind === "model_version" || node.kind === "deployment" || node.kind === "drift_report";
  if (filter === "pipeline") return node.kind === "pipeline_step";
  return true;
}

function getNodeVisualMeta(node: LineageNode) {
  switch (node.kind) {
    case "dataset":
      return {
        border: "border-sky-300",
        headerBg: "bg-sky-50 text-sky-800",
        dot: "bg-sky-500",
        Icon: Database,
        badgeLabel: String((node.metrics?.stage as string) || "dataset"),
      };
    case "training_run":
      return {
        border: "border-primary/40",
        headerBg: "bg-accent text-primary",
        dot: "bg-primary",
        Icon: Brain,
        badgeLabel: node.nodeType === "training_sdk" ? "sdk run" : "automl",
      };
    case "model_artifact":
      return {
        border: node.nodeType === "model_best" ? "border-amber-400" : "border-violet-200",
        headerBg: node.nodeType === "model_best" ? "bg-amber-50 text-amber-800" : "bg-violet-50 text-violet-800",
        dot: node.nodeType === "model_best" ? "bg-amber-500" : "bg-violet-500",
        Icon: Layers,
        badgeLabel: node.nodeType === "model_best" ? "best model" : "candidate",
      };
    case "model_version":
      return {
        border: "border-emerald-300",
        headerBg: "bg-emerald-50 text-emerald-800",
        dot: "bg-emerald-600",
        Icon: ShieldCheck,
        badgeLabel: "registry",
      };
    case "deployment":
      return {
        border: "border-emerald-400",
        headerBg: "bg-emerald-50 text-emerald-900",
        dot: "bg-emerald-600",
        Icon: Rocket,
        badgeLabel: "endpoint",
      };
    case "drift_report":
      return {
        border: "border-rose-300",
        headerBg: "bg-rose-50 text-rose-800",
        dot: "bg-rose-500",
        Icon: Activity,
        badgeLabel: "drift",
      };
    case "pipeline_step":
      return {
        border: "border-teal-300",
        headerBg: "bg-teal-50 text-teal-800",
        dot: "bg-teal-600",
        Icon: Workflow,
        badgeLabel: "@step",
      };
    default:
      return {
        border: "border-border",
        headerBg: "bg-muted text-foreground",
        dot: "bg-muted-foreground",
        Icon: Layers,
        badgeLabel: node.kind,
      };
  }
}

function computeDagLayout(nodes: LineageNode[], edges: LineageEdge[]): {
  positioned: PositionedNode[];
  posById: Record<string, PositionedNode>;
  width: number;
  height: number;
} {
  if (nodes.length === 0) {
    return { positioned: [], posById: {}, width: 720, height: 320 };
  }

  const nodeSet = new Set(nodes.map(n => n.id));
  const rankById: Record<string, number> = {};
  const kindDefaultRank: Record<string, number> = {
    dataset: 0,
    pipeline_step: 1,
    training_run: 2,
    model_artifact: 3,
    model_version: 4,
    deployment: 5,
    drift_report: 6,
  };

  for (const n of nodes) {
    rankById[n.id] = 0;
  }

  // Relax topological longest path ranks safely (bounded iterations to prevent cycles)
  const validEdges = edges.filter(e => nodeSet.has(e.source) && nodeSet.has(e.target) && e.source !== e.target);
  for (let i = 0; i < nodes.length; i++) {
    let changed = false;
    for (const e of validEdges) {
      const nextRank = rankById[e.source] + 1;
      if (nextRank > rankById[e.target]) {
        rankById[e.target] = nextRank;
        changed = true;
      }
    }
    if (!changed) break;
  }

  // Group nodes by topological column rank
  const cols: Record<number, LineageNode[]> = {};
  for (const n of nodes) {
    const r = validEdges.length === 0 ? (kindDefaultRank[n.kind] ?? 0) : rankById[n.id];
    if (!cols[r]) cols[r] = [];
    cols[r].push(n);
  }

  const sortedRanks = Object.keys(cols).map(Number).sort((a, b) => a - b);

  let maxRows = 1;
  const positioned: PositionedNode[] = [];
  const posById: Record<string, PositionedNode> = {};

  sortedRanks.forEach((r, colIdx) => {
    const colNodes = cols[r];
    if (colNodes.length > maxRows) maxRows = colNodes.length;
    colNodes.forEach((node, rowIdx) => {
      const x = PAD_X + colIdx * (NODE_W + COL_GAP);
      const y = PAD_Y + rowIdx * (NODE_H + ROW_GAP);
      const item: PositionedNode = { node, rank: r, x, y };
      positioned.push(item);
      posById[node.id] = item;
    });
  });

  const width = Math.max(760, PAD_X * 2 + sortedRanks.length * NODE_W + Math.max(0, sortedRanks.length - 1) * COL_GAP);
  const height = Math.max(360, PAD_Y * 2 + maxRows * NODE_H + Math.max(0, maxRows - 1) * ROW_GAP);

  return { positioned, posById, width, height };
}

function collectLineageNeighbors(nodeId: string, edges: LineageEdge[]): Set<string> {
  const connected = new Set<string>([nodeId]);
  const forwardQueue = [nodeId];
  while (forwardQueue.length > 0) {
    const cur = forwardQueue.shift()!;
    for (const e of edges) {
      if (e.source === cur && !connected.has(e.target)) {
        connected.add(e.target);
        forwardQueue.push(e.target);
      }
    }
  }
  const backwardQueue = [nodeId];
  while (backwardQueue.length > 0) {
    const cur = backwardQueue.shift()!;
    for (const e of edges) {
      if (e.target === cur && !connected.has(e.source)) {
        connected.add(e.source);
        backwardQueue.push(e.source);
      }
    }
  }
  return connected;
}

export function LineageCanvas({
  project,
  onSwitchToStages,
}: {
  project: Project;
  onSwitchToStages: (stage?: StageId) => void;
}) {
  const { runProfile, runAutoML, exportPythonScript } = useAutoSage();
  const [refreshNonce, setRefreshNonce] = useState(0);
  const fetchKey = `${project.id}:${project.updatedAt}:${refreshNonce}`;

  const [fetched, setFetched] = useState<{
    key: string;
    lineage: ProjectLineage | null;
    pipelines: PipelineRunRecord[];
  }>({ key: "", lineage: null, pipelines: [] });

  const loading = fetched.key !== fetchKey;
  const lineage = fetched.key === fetchKey ? fetched.lineage : null;
  const pipelines = fetched.key === fetchKey ? fetched.pipelines : [];

  const [activeTab, setActiveTab] = useState<DagTab>("graph");
  const [filter, setFilter] = useState<CategoryFilter>("all");
  const [zoom, setZoom] = useState(1);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [replaying, setReplaying] = useState(false);
  const [copiedCode, setCopiedCode] = useState(false);

  useEffect(() => {
    let active = true;
    Promise.all([
      api.fetchProjectLineage(project.id),
      api.fetchProjectPipelines(project.id).catch(() => [] as PipelineRunRecord[]),
    ])
      .then(([lin, pipes]) => {
        if (active) setFetched({ key: fetchKey, lineage: lin, pipelines: pipes });
      })
      .catch(() => {
        if (active) setFetched({ key: fetchKey, lineage: null, pipelines: [] });
      });
    return () => {
      active = false;
    };
  }, [project.id, fetchKey]);

  const filteredNodes = useMemo(
    () => (lineage?.nodes || []).filter(n => matchesFilter(n, filter)),
    [lineage, filter]
  );

  const filteredNodeIds = useMemo(() => new Set(filteredNodes.map(n => n.id)), [filteredNodes]);

  const filteredEdges = useMemo(
    () => (lineage?.edges || []).filter(e => filteredNodeIds.has(e.source) && filteredNodeIds.has(e.target)),
    [lineage, filteredNodeIds]
  );

  const layout = useMemo(
    () => computeDagLayout(filteredNodes, filteredEdges),
    [filteredNodes, filteredEdges]
  );

  const focusNodeId = hoveredNodeId || selectedNodeId;
  const highlightedSet = useMemo(() => {
    if (!focusNodeId || !filteredNodeIds.has(focusNodeId)) return null;
    return collectLineageNeighbors(focusNodeId, filteredEdges);
  }, [focusNodeId, filteredEdges, filteredNodeIds]);

  const selectedNode = useMemo(
    () => (lineage?.nodes || []).find(n => n.id === selectedNodeId) || null,
    [lineage, selectedNodeId]
  );

  const upstreamNeighbors = useMemo(() => {
    if (!selectedNode || !lineage) return [];
    const byId = Object.fromEntries(lineage.nodes.map(n => [n.id, n]));
    return lineage.edges
      .filter(e => e.target === selectedNode.id && byId[e.source])
      .map(e => ({ edge: e.label, node: byId[e.source] }));
  }, [selectedNode, lineage]);

  const downstreamNeighbors = useMemo(() => {
    if (!selectedNode || !lineage) return [];
    const byId = Object.fromEntries(lineage.nodes.map(n => [n.id, n]));
    return lineage.edges
      .filter(e => e.source === selectedNode.id && byId[e.target])
      .map(e => ({ edge: e.label, node: byId[e.target] }));
  }, [selectedNode, lineage]);

  const sdkCode = useMemo(() => generatePipelineSdkCode(project, lineage), [project, lineage]);

  const handleCopyCode = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(sdkCode);
      setCopiedCode(true);
      toast.success("Pipeline SDK script copied to clipboard");
      setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      toast.error("Failed to copy to clipboard");
    }
  }, [sdkCode]);

  const handleDownloadCode = useCallback(() => {
    const slug = project.name.toLowerCase().replace(/[^a-z0-9]+/g, "_") || "pipeline";
    const blob = new Blob([sdkCode], { type: "text/x-python" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${slug}_sdk_pipeline.py`;
    a.click();
    URL.revokeObjectURL(url);
  }, [sdkCode, project.name]);

  const handleReplayNode = async (node: LineageNode) => {
    setReplaying(true);
    try {
      if (node.kind === "dataset") {
        await runProfile({ force: true, stayOnStage: true });
        toast.success("Re-profiled dataset with cache bypass (?force=true)");
      } else if (node.kind === "training_run") {
        const latestRun = project.trainingRuns?.[0] || project.trainingRun;
        if (latestRun) {
          await runAutoML(
            latestRun.targetColumn,
            latestRun.problemType,
            latestRun.testSize,
            latestRun.cvFolds,
            { force: true }
          );
          toast.success("Re-ran AutoML training bypassing SHA-256 cache");
        }
      }
      setRefreshNonce(n => n + 1);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error(`Replay failed: ${msg}`);
    } finally {
      setReplaying(false);
    }
  };

  const maxTimelineMs = useMemo(() => {
    const durations = (lineage?.timeline || []).map(ev => ev.durationMs || 0);
    return Math.max(100, ...durations);
  }, [lineage]);

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="bi-card p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3 flex-wrap">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-accent text-primary flex items-center justify-center">
              <GitBranch className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-foreground">
                Lineage & Pipeline DAG Studio — {project.name}
              </h2>
              <p className="text-[11px] text-muted-foreground">
                {lineage?.summary?.totalNodes ?? 0} artifacts/steps • {lineage?.summary?.totalEdges ?? 0} verified edges •{" "}
                {lineage?.summary?.pipelineRuns ?? 0} SDK pipeline runs
              </p>
            </div>
          </div>

          <div className="inline-flex rounded-md border border-border bg-muted p-0.5 text-[11px]">
            <button
              onClick={() => setActiveTab("graph")}
              className={cn(
                "px-2.5 py-1 rounded font-medium transition",
                activeTab === "graph" ? "bg-white text-foreground shadow-xs" : "text-muted-foreground hover:text-foreground"
              )}
            >
              Interactive DAG
            </button>
            <button
              onClick={() => setActiveTab("timeline")}
              className={cn(
                "px-2.5 py-1 rounded font-medium transition",
                activeTab === "timeline" ? "bg-white text-foreground shadow-xs" : "text-muted-foreground hover:text-foreground"
              )}
            >
              Timeline & SDK Runs ({pipelines.length})
            </button>
            <button
              onClick={() => setActiveTab("code")}
              className={cn(
                "px-2.5 py-1 rounded font-medium transition flex items-center gap-1",
                activeTab === "code" ? "bg-primary text-primary-foreground shadow-xs" : "text-muted-foreground hover:text-foreground"
              )}
            >
              <Code2 className="w-3 h-3" />
              @pipeline SDK Code
            </button>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => setRefreshNonce(n => n + 1)}
            className="text-xs px-2.5 py-1.5 border border-border rounded hover:bg-muted flex items-center gap-1 text-muted-foreground"
            title="Refresh lineage from Core Engine"
          >
            <RefreshCw className={cn("w-3.5 h-3.5", loading && "animate-spin")} />
            Refresh
          </button>
        </div>
      </div>

      {activeTab === "graph" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
          {/* Canvas Card */}
          <div className={cn("bi-card overflow-hidden", selectedNode ? "lg:col-span-8" : "lg:col-span-12")}>
            {/* Canvas Filter & Zoom Header */}
            <div className="border-b border-border px-3.5 py-2 bg-muted flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1 flex-wrap text-[11px]">
                {(
                  [
                    ["all", "All Nodes"],
                    ["dataset", "Datasets"],
                    ["training", "Train & Models"],
                    ["governance", "Registry & Deploy"],
                    ["pipeline", "SDK @steps"],
                  ] as Array<[CategoryFilter, string]>
                ).map(([key, label]) => (
                  <button
                    key={key}
                    onClick={() => setFilter(key)}
                    className={cn(
                      "px-2 py-0.5 rounded font-medium transition",
                      filter === key
                        ? "bg-primary text-primary-foreground"
                        : "text-muted-foreground hover:bg-muted"
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-1 text-[11px]">
                <button
                  onClick={() => setZoom(z => Math.max(0.55, Number((z - 0.15).toFixed(2))))}
                  className="p-1 border border-border rounded bg-white hover:bg-muted"
                  title="Zoom out"
                >
                  <ZoomOut className="w-3.5 h-3.5 text-muted-foreground" />
                </button>
                <span className="font-mono text-[10px] w-10 text-center text-muted-foreground">
                  {Math.round(zoom * 100)}%
                </span>
                <button
                  onClick={() => setZoom(z => Math.min(1.45, Number((z + 0.15).toFixed(2))))}
                  className="p-1 border border-border rounded bg-white hover:bg-muted"
                  title="Zoom in"
                >
                  <ZoomIn className="w-3.5 h-3.5 text-muted-foreground" />
                </button>
                <button
                  onClick={() => setZoom(1)}
                  className="p-1 border border-border rounded bg-white hover:bg-muted"
                  title="Reset zoom"
                >
                  <Maximize2 className="w-3.5 h-3.5 text-muted-foreground" />
                </button>
              </div>
            </div>

            {loading ? (
              <div className="p-12 text-center text-xs text-muted-foreground flex items-center justify-center gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-primary" />
                <span>Building validated artifact DAG…</span>
              </div>
            ) : filteredNodes.length === 0 ? (
              <div className="p-12 text-center space-y-3">
                <GitBranch className="w-8 h-8 text-muted-foreground mx-auto" />
                <p className="text-sm font-medium text-foreground">No lineage nodes match this view yet</p>
                <p className="text-xs text-muted-foreground max-w-md mx-auto">
                  Upload a dataset, clean/engineer features, train AutoML/DL models, or run an `@pipeline` Python script to see every step connected automatically.
                </p>
                <button
                  onClick={() => onSwitchToStages("source")}
                  className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90"
                >
                  Go to Source Stage →
                </button>
              </div>
            ) : (
              <div className="overflow-auto bg-muted relative max-h-[600px]">
                <div
                  style={{
                    width: layout.width * zoom,
                    height: layout.height * zoom,
                  }}
                  className="relative origin-top-left"
                >
                  <div
                    style={{
                      width: layout.width,
                      height: layout.height,
                      transform: `scale(${zoom})`,
                      transformOrigin: "0 0",
                    }}
                    className="relative"
                  >
                    {/* SVG Edge Layer */}
                    <svg
                      width={layout.width}
                      height={layout.height}
                      className="absolute inset-0 pointer-events-none"
                    >
                      <defs>
                        <marker id="dag-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                          <path d="M 0 1 L 8 5 L 0 9 z" fill="#94a3b8" />
                        </marker>
                        <marker id="dag-arrow-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                          <path d="M 0 1 L 8 5 L 0 9 z" fill="#4f46e5" />
                        </marker>
                      </defs>

                      {filteredEdges.map((edge) => {
                        const src = layout.posById[edge.source];
                        const tgt = layout.posById[edge.target];
                        if (!src || !tgt) return null;

                        const x1 = src.x + NODE_W;
                        const y1 = src.y + NODE_H / 2;
                        const x2 = tgt.x;
                        const y2 = tgt.y + NODE_H / 2;
                        const dx = Math.max(40, Math.abs(x2 - x1) * 0.5);
                        const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;

                        const isHighlighted = highlightedSet
                          ? highlightedSet.has(edge.source) && highlightedSet.has(edge.target)
                          : false;
                        const isDimmed = Boolean(highlightedSet) && !isHighlighted;

                        const midX = (x1 + x2) / 2;
                        const midY = (y1 + y2) / 2;

                        return (
                          <g key={edge.id} style={{ opacity: isDimmed ? 0.2 : 1 }}>
                            <path
                              d={d}
                              fill="none"
                              stroke={isHighlighted ? "#4f46e5" : "#cbd5e1"}
                              strokeWidth={isHighlighted ? 2.2 : 1.6}
                              markerEnd={isHighlighted ? "url(#dag-arrow-hi)" : "url(#dag-arrow)"}
                            />
                            <rect
                              x={midX - 30}
                              y={midY - 9}
                              width={60}
                              height={18}
                              rx={4}
                              fill={isHighlighted ? "#eef2ff" : "#ffffff"}
                              stroke={isHighlighted ? "#c7d2fe" : "#e2e8f0"}
                            />
                            <text
                              x={midX}
                              y={midY + 3}
                              textAnchor="middle"
                              fontSize={9}
                              fontFamily="monospace"
                              fill={isHighlighted ? "#3730a3" : "#64748b"}
                            >
                              {edge.label.slice(0, 10)}
                            </text>
                          </g>
                        );
                      })}
                    </svg>

                    {/* Interactive Node Cards */}
                    {layout.positioned.map(({ node, x, y }) => {
                      const meta = getNodeVisualMeta(node);
                      const Icon = meta.Icon;
                      const isSelected = selectedNodeId === node.id;
                      const isCached = node.status === "cached" || Boolean(node.metrics?.cacheHit);
                      const durMs = typeof node.metrics?.durationMs === "number" ? node.metrics.durationMs : null;
                      const score =
                        typeof node.metrics?.testScore === "number"
                          ? node.metrics.testScore
                          : typeof node.metrics?.score === "number"
                          ? node.metrics.score
                          : null;
                      const rows = typeof node.metrics?.rows === "number" ? node.metrics.rows : null;
                      const isDimmed = Boolean(highlightedSet) && !highlightedSet!.has(node.id);

                      return (
                        <button
                          key={node.id}
                          type="button"
                          onClick={() => setSelectedNodeId(isSelected ? null : node.id)}
                          onMouseEnter={() => setHoveredNodeId(node.id)}
                          onMouseLeave={() => setHoveredNodeId(null)}
                          style={{ left: x, top: y, width: NODE_W, height: NODE_H }}
                          className={cn(
                            "absolute rounded-lg border bg-white text-left shadow-xs transition p-2.5 flex flex-col justify-between",
                            meta.border,
                            isSelected && "ring-2 ring-primary shadow-md",
                            isDimmed ? "opacity-30" : "hover:shadow-md"
                          )}
                        >
                          <div className="flex items-center justify-between gap-1.5">
                            <span className={cn("inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[9px] font-mono uppercase", meta.headerBg)}>
                              <Icon className="w-2.5 h-2.5" />
                              {meta.badgeLabel}
                            </span>

                            <div className="flex items-center gap-1">
                              {isCached && (
                                <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 text-[9px] font-mono">
                                  <Zap className="w-2.5 h-2.5" />
                                  cached
                                </span>
                              )}
                              {durMs !== null && durMs > 0 && !isCached && (
                                <span className="text-[9px] font-mono text-muted-foreground">
                                  {durMs >= 1000 ? `${(durMs / 1000).toFixed(1)}s` : `${Math.round(durMs)}ms`}
                                </span>
                              )}
                            </div>
                          </div>

                          <p className="text-xs font-semibold text-foreground truncate" title={node.label}>
                            {node.label}
                          </p>

                          <div className="flex items-center justify-between text-[10px] font-mono text-muted-foreground">
                            <span className="flex items-center gap-1 truncate">
                              <span className={cn("w-1.5 h-1.5 rounded-full shrink-0", meta.dot)} />
                              {node.status}
                            </span>
                            {rows !== null && <span>{rows.toLocaleString()} rows</span>}
                            {score !== null && <span>score {score.toFixed(3)}</span>}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Slide-Over Node Inspector Drawer */}
          {selectedNode && (
            <aside className="lg:col-span-4 bi-card p-4 space-y-4">
              <div className="flex items-start justify-between gap-2 border-b border-border pb-3">
                <div className="min-w-0">
                  <Badge variant="outline" className="text-[10px] font-mono mb-1">
                    {selectedNode.nodeType}
                  </Badge>
                  <h3 className="text-sm font-semibold text-foreground break-words">
                    {selectedNode.label}
                  </h3>
                  <p className="text-[10px] font-mono text-muted-foreground truncate mt-0.5">
                    ID: {selectedNode.entityId}
                  </p>
                </div>
                <button
                  onClick={() => setSelectedNodeId(null)}
                  className="p-1 text-muted-foreground hover:text-foreground rounded hover:bg-muted"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {/* Action Buttons */}
              <div className="flex flex-wrap gap-2">
                <button
                  onClick={() => onSwitchToStages(KIND_TO_STAGE[selectedNode.kind] || "source")}
                  className="text-xs px-2.5 py-1.5 rounded bg-primary text-primary-foreground hover:bg-primary/90 flex items-center gap-1"
                >
                  <ExternalLink className="w-3 h-3" />
                  Open {KIND_TO_STAGE[selectedNode.kind] || "Stage"}
                </button>

                {(selectedNode.kind === "dataset" || selectedNode.kind === "training_run") && (
                  <button
                    onClick={() => void handleReplayNode(selectedNode)}
                    disabled={replaying}
                    className="text-xs px-2.5 py-1.5 rounded border border-primary/40 bg-accent text-primary hover:bg-accent flex items-center gap-1 disabled:opacity-50"
                  >
                    {replaying ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3" />}
                    Force Re-Run
                  </button>
                )}
              </div>

              {/* Cache Key & Telemetry */}
              {typeof selectedNode.metrics?.cacheKey === "string" && selectedNode.metrics.cacheKey && (
                <div className="bg-muted border border-border rounded p-2.5 space-y-1">
                  <p className="text-[10px] uppercase tracking-wider text-muted-foreground font-semibold">
                    SHA-256 Content Cache Key
                  </p>
                  <p className="text-[10px] font-mono text-foreground break-all">
                    {selectedNode.metrics.cacheKey}
                  </p>
                </div>
              )}

              {/* Metrics Breakdown */}
              <div className="space-y-1.5">
                <p className="text-[10px] uppercase tracking-wider text-muted-foreground font-semibold">
                  Telemetry & Properties
                </p>
                <div className="border border-border rounded divide-y divide-border text-xs">
                  {Object.entries(selectedNode.metrics || {})
                    .filter(([k]) => k !== "cacheKey")
                    .map(([k, v]) => (
                      <div key={k} className="px-2.5 py-1.5 flex items-center justify-between gap-2">
                        <span className="text-muted-foreground font-mono text-[11px]">{k}</span>
                        <span className="font-mono text-foreground text-[11px] truncate max-w-[180px]" title={JSON.stringify(v)}>
                          {typeof v === "object" ? JSON.stringify(v) : String(v)}
                        </span>
                      </div>
                    ))}
                </div>
              </div>

              {/* Upstream / Downstream Links */}
              {(upstreamNeighbors.length > 0 || downstreamNeighbors.length > 0) && (
                <div className="space-y-2 pt-1">
                  {upstreamNeighbors.length > 0 && (
                    <div className="space-y-1">
                      <p className="text-[10px] uppercase tracking-wider text-muted-foreground font-semibold">
                        Upstream Inputs ({upstreamNeighbors.length})
                      </p>
                      <div className="flex flex-wrap gap-1">
                        {upstreamNeighbors.map(({ edge, node }) => (
                          <button
                            key={`up-${node.id}-${edge}`}
                            onClick={() => setSelectedNodeId(node.id)}
                            className="text-[10px] font-mono px-2 py-0.5 rounded bg-muted hover:bg-accent hover:text-primary text-foreground"
                          >
                            {edge} ← {node.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {downstreamNeighbors.length > 0 && (
                    <div className="space-y-1">
                      <p className="text-[10px] uppercase tracking-wider text-muted-foreground font-semibold">
                        Downstream Consumers ({downstreamNeighbors.length})
                      </p>
                      <div className="flex flex-wrap gap-1">
                        {downstreamNeighbors.map(({ edge, node }) => (
                          <button
                            key={`dn-${node.id}-${edge}`}
                            onClick={() => setSelectedNodeId(node.id)}
                            className="text-[10px] font-mono px-2 py-0.5 rounded bg-muted hover:bg-accent hover:text-primary text-foreground"
                          >
                            {edge} → {node.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </aside>
          )}
        </div>
      )}

      {activeTab === "timeline" && (
        <div className="space-y-4">
          <div className="bi-card p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Chronological Execution Waterfall ({lineage?.timeline.length ?? 0} events)
            </h3>
            {!lineage || lineage.timeline.length === 0 ? (
              <p className="text-xs text-muted-foreground">No execution events recorded yet.</p>
            ) : (
              <div className="space-y-2">
                {lineage.timeline.map((ev) => {
                  const pct = Math.max(4, Math.min(100, Math.round(((ev.durationMs || 5) / maxTimelineMs) * 100)));
                  return (
                    <div key={`${ev.kind}-${ev.id}`} className="grid grid-cols-12 items-center gap-2 text-xs py-1 border-b border-border last:border-0">
                      <div className="col-span-4 truncate font-medium text-foreground">{ev.label}</div>
                      <div className="col-span-2 text-[10px] font-mono text-muted-foreground">{ev.kind}</div>
                      <div className="col-span-4">
                        <div className="h-2.5 bg-muted rounded-full overflow-hidden">
                          <div
                            className={cn(
                              "h-full rounded-full",
                              ev.cacheHit ? "bg-amber-400" : "bg-primary"
                            )}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                      <div className="col-span-2 text-right font-mono text-[10px] text-muted-foreground">
                        {ev.cacheHit ? "⚡ cached" : `${Math.round(ev.durationMs)}ms`}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* SDK Pipeline Runs */}
          <div className="bi-card p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Python SDK @pipeline Runs ({pipelines.length})
            </h3>
            {pipelines.length === 0 ? (
              <p className="text-xs text-muted-foreground">
                No `@pipeline` runs recorded yet. Use `@pipeline` / `@step` in `packages/sdk-python` (see code tab) to push code-first DAG telemetry here.
              </p>
            ) : (
              <div className="space-y-2.5">
                {pipelines.map((pr) => (
                  <div key={pr.id} className="border border-border rounded-lg p-3 bg-muted space-y-2">
                    <div className="flex items-center justify-between flex-wrap gap-2">
                      <div className="flex items-center gap-2">
                        <Workflow className="w-4 h-4 text-teal-600" />
                        <span className="text-xs font-semibold text-foreground">{pr.name}</span>
                        <Badge variant="outline" className="text-[10px] font-mono">
                          {pr.status}
                        </Badge>
                      </div>
                      <span className="text-[11px] font-mono text-muted-foreground">
                        {pr.steps.filter(s => s.cache_hit).length}/{pr.steps.length} cached • {Math.round(pr.duration_ms)}ms
                      </span>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
                      {pr.steps.map((s) => (
                        <div key={s.id} className="bg-white border border-border rounded p-2 text-[11px]">
                          <div className="flex items-center justify-between">
                            <span className="font-mono font-medium text-foreground">{s.step_name}</span>
                            <span className={cn(
                              "text-[9px] font-mono px-1.5 py-0.5 rounded",
                              s.cache_hit ? "bg-amber-100 text-amber-800" : "bg-emerald-50 text-emerald-700"
                            )}>
                              {s.cache_hit ? "cached" : `${Math.round(s.duration_ms)}ms`}
                            </span>
                          </div>
                          {s.cache_key && (
                            <p className="text-[9px] font-mono text-muted-foreground truncate mt-1">
                              sha256: {s.cache_key.slice(0, 16)}…
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === "code" && (
        <div className="bi-card overflow-hidden">
          <div className="border-b border-border px-4 py-2.5 bg-muted flex items-center justify-between flex-wrap gap-2">
            <div>
              <h3 className="text-xs font-semibold text-foreground">
                Bidirectional `@pipeline` & `@step` SDK Export
              </h3>
              <p className="text-[11px] text-muted-foreground">
                Reproducible Python script bound to `{project.name}` with SHA-256 caching
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => void exportPythonScript()}
                className="text-xs px-2.5 py-1.5 border border-border bg-white rounded hover:bg-muted flex items-center gap-1"
              >
                <Download className="w-3.5 h-3.5" />
                Download AutoML Script
              </button>
              <button
                onClick={handleDownloadCode}
                className="text-xs px-2.5 py-1.5 border border-border bg-white rounded hover:bg-muted flex items-center gap-1"
              >
                <Download className="w-3.5 h-3.5" />
                Download SDK `.py`
              </button>
              <button
                onClick={() => void handleCopyCode()}
                className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1"
              >
                {copiedCode ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedCode ? "Copied" : "Copy Script"}
              </button>
            </div>
          </div>
          <pre className="p-4 text-[11px] font-mono bg-muted border border-border text-foreground overflow-x-auto leading-relaxed max-h-[540px]">
            <code>{sdkCode}</code>
          </pre>
        </div>
      )}
    </div>
  );
}
