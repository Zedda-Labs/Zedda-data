"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  Handle,
  Position,
  addEdge,
  useNodesState,
  useEdgesState,
  type Connection,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import * as api from "@/lib/api";
import type { DataSource } from "@/lib/types";
import { LowCodeEditor } from "@/components/workspace/LowCodeEditor";
import {
  Database, GitMerge, Play, Sparkles, Loader2, Plus, Trash2, CheckCircle2, Plug,
} from "lucide-react";
import { toast } from "sonner";

interface TableNodeData extends Record<string, unknown> {
  alias: string;
  label: string;
  sourceType: "dataset" | "connection";
  datasetId?: string;
  connectionId?: string;
  connectorType?: string;
  tableName?: string;
  rowCount: number;
  columns: string[];
}

function TableNodeCard({ data }: NodeProps<Node<TableNodeData>>) {
  const isExternal = data.sourceType === "connection";
  return (
    <div className={`bg-white border-2 ${isExternal ? "border-emerald-300" : "border-indigo-200"} rounded-lg shadow-sm min-w-[200px] max-w-[240px] text-xs`}>
      <Handle type="target" position={Position.Left} className={`w-2.5 h-2.5 ${isExternal ? "bg-emerald-600" : "bg-indigo-500"}`} />
      <div className={`${isExternal ? "bg-emerald-50 border-emerald-100" : "bg-indigo-50 border-indigo-100"} px-3 py-1.5 border-b flex items-center justify-between gap-2 rounded-t-md`}>
        <span className={`font-semibold truncate flex items-center gap-1 ${isExternal ? "text-emerald-950" : "text-indigo-950"}`}>
          {isExternal ? <Plug className="w-3 h-3 text-emerald-600 shrink-0" /> : <Database className="w-3 h-3 text-indigo-600 shrink-0" />}
          {data.label}
        </span>
        <span className={`font-mono text-[10px] px-1.5 py-0.5 bg-white border rounded shrink-0 ${isExternal ? "border-emerald-200 text-emerald-700" : "border-indigo-200 text-indigo-700"}`}>
          {data.alias}
        </span>
      </div>
      <div className="p-2.5 space-y-1">
        <div className="text-[10px] text-stone-400 font-mono">
          {isExternal ? `${data.connectorType || "db"} · live ATTACH` : `${data.rowCount} rows`} · {data.columns.length} cols
        </div>
        <div className="flex flex-wrap gap-1 max-h-16 overflow-hidden">
          {data.columns.slice(0, 6).map(col => (
            <span key={col} className="text-[10px] px-1.5 py-0.5 bg-stone-100 text-stone-700 rounded font-mono">
              {col}
            </span>
          ))}
          {data.columns.length > 6 && (
            <span className="text-[10px] text-stone-400">+{data.columns.length - 6}</span>
          )}
        </div>
      </div>
      <Handle type="source" position={Position.Right} className={`w-2.5 h-2.5 ${isExternal ? "bg-emerald-600" : "bg-indigo-500"}`} />
    </div>
  );
}

const NODE_TYPES = { tableNode: TableNodeCard };

interface JoinSpec {
  id: string;
  leftAlias: string;
  rightAlias: string;
  leftKey: string;
  rightKey: string;
  joinType: "inner" | "left" | "right" | "outer";
}

interface ComputedSpec {
  name: string;
  expression: string;
}

interface VisualJoinBuilderProps {
  projectId: string;
  datasets: DataSource[];
  colsMap: Record<string, string[]>;
  onMaterialized: () => Promise<void>;
}

/**
 * Interactive React Flow Visual Multi-Table Join & Computed SQL Expression Builder
 * backed by sqlglot AST validation and DuckDB execution.
 */
export function VisualJoinBuilder({
  projectId,
  datasets,
  colsMap,
  onMaterialized,
}: VisualJoinBuilderProps) {
  const initialNodes: Node<TableNodeData>[] = datasets.slice(0, 4).map((ds, idx) => ({
    id: `t${idx + 1}`,
    type: "tableNode",
    position: { x: 40 + (idx % 2) * 320, y: 30 + Math.floor(idx / 2) * 165 },
    data: {
      alias: `t${idx + 1}`,
      label: ds.name,
      sourceType: "dataset",
      datasetId: ds.id,
      rowCount: ds.rowCount || 0,
      columns: colsMap[ds.id] || [],
    },
  }));

  const defaultJoinSpec = (): JoinSpec[] => {
    if (datasets.length < 2) return [];
    const c1 = colsMap[datasets[0].id] || [];
    const c2 = colsMap[datasets[1].id] || [];
    const shared = c1.find(c => c2.includes(c)) || c1[0] || "";
    return [{
      id: "edge_t1_t2",
      leftAlias: "t1",
      rightAlias: "t2",
      leftKey: shared,
      rightKey: c2.includes(shared) ? shared : (c2[0] || ""),
      joinType: "inner",
    }];
  };

  const initialSpecs = defaultJoinSpec();
  const initialEdges: Edge[] = initialSpecs.map(s => ({
    id: s.id,
    source: s.leftAlias,
    target: s.rightAlias,
    label: `${s.joinType.toUpperCase()}: ${s.leftKey} = ${s.rightKey}`,
    animated: true,
  }));

  const [nodes, setNodes, onNodesChange] = useNodesState<Node<TableNodeData>>(initialNodes);
  const [joinSpecs, setJoinSpecs] = useState<JoinSpec[]>(initialSpecs);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(initialEdges);

  const [computedCols, setComputedCols] = useState<ComputedSpec[]>([]);
  const [newCompName, setNewCompName] = useState("computed_ratio");
  const [newCompExpr, setNewCompExpr] = useState("1.0");
  const [outputName, setOutputName] = useState("");
  const [compiledSql, setCompiledSql] = useState<string>("-- Connect tables and click Preview SQL to validate via sqlglot AST");
  const [previewRows, setPreviewRows] = useState<{ columns: string[]; rows: Record<string, any>[]; rowCount: number } | null>(null);
  const [running, setRunning] = useState(false);

  const [extConnections, setExtConnections] = useState<Array<{ id: string; name: string; connectorType: string }>>([]);
  const [selConnId, setSelConnId] = useState("");
  const [selConnTables, setSelConnTables] = useState<string[]>([]);
  const [selTableName, setSelTableName] = useState("");
  const [addingExt, setAddingExt] = useState(false);
  const [fedMeta, setFedMeta] = useState<{ executionModes?: Record<string, string>; latencyMs?: number } | null>(null);

  useEffect(() => {
    api.getFederationSources(projectId)
      .then(res => {
        const conns = res.connections || [];
        setExtConnections(conns);
        if (conns.length > 0 && !selConnId) setSelConnId(conns[0].id);
      })
      .catch(() => {});
  }, [projectId, selConnId]);

  useEffect(() => {
    let active = true;
    if (!selConnId) {
      Promise.resolve().then(() => {
        if (!active) return;
        setSelConnTables([]);
        setSelTableName("");
      });
      return () => { active = false; };
    }
    api.listConnectorTables(selConnId)
      .then(res => {
        if (!active) return;
        const tbls = res.tables || [];
        setSelConnTables(tbls);
        setSelTableName(tbls[0] || "");
      })
      .catch(() => {
        if (!active) return;
        setSelConnTables([]);
        setSelTableName("");
      });
    return () => { active = false; };
  }, [selConnId]);

  // Always hydrate latest column names from colsMap onto rendered Dataset nodes
  const syncedNodes = useMemo(
    () =>
      nodes.map(n => ({
        ...n,
        data: {
          ...n.data,
          columns:
            n.data.sourceType === "connection"
              ? (n.data.columns || [])
              : ((n.data.datasetId ? colsMap[n.data.datasetId] : undefined) || n.data.columns || []),
        },
      })),
    [nodes, colsMap]
  );

  const handleAttachExternalNode = async () => {
    const conn = extConnections.find(c => c.id === selConnId);
    if (!conn) return;
    const tName = selTableName.trim() || selConnTables[0] || "";
    setAddingExt(true);
    try {
      const prev = await api.previewConnector(conn.id, tName || conn.name, 5);
      const usedAliases = new Set(syncedNodes.map(n => n.id));
      let nextExtNum = 1;
      while (usedAliases.has(`ext${nextExtNum}`)) nextExtNum += 1;
      const alias = `ext${nextExtNum}`;
      const extCount = syncedNodes.filter(n => n.data.sourceType === "connection").length;
      const cols: string[] = prev.columns || [];
      setNodes(prevNodes => [
        ...prevNodes,
        {
          id: alias,
          type: "tableNode",
          position: { x: 40 + ((syncedNodes.length) % 2) * 320, y: 30 + Math.floor((syncedNodes.length) / 2) * 165 },
          data: {
            alias,
            label: `${conn.name}.${tName || conn.connectorType}`,
            sourceType: "connection",
            connectionId: conn.id,
            connectorType: conn.connectorType,
            tableName: tName || `source_${extCount + 1}`,
            rowCount: (prev.rows || []).length,
            columns: cols,
          },
        },
      ]);
      toast.success(`Attached '${tName || conn.name}' (${conn.connectorType}) to federation canvas`);
    } catch (e: any) {
      toast.error(`Failed to inspect external table: ${e?.message || e}`);
    } finally {
      setAddingExt(false);
    }
  };

  const onConnect = useCallback(
    (conn: Connection) => {
      if (!conn.source || !conn.target || conn.source === conn.target) return;
      const srcNode = syncedNodes.find(n => n.id === conn.source);
      const tgtNode = syncedNodes.find(n => n.id === conn.target);
      if (!srcNode || !tgtNode) return;

      const sCols = srcNode.data.columns || [];
      const tCols = tgtNode.data.columns || [];
      const shared = sCols.find(c => tCols.includes(c)) || sCols[0] || "";
      const rightDefault = tCols.includes(shared) ? shared : (tCols[0] || "");
      const eid = `edge_${conn.source}_${conn.target}`;

      setJoinSpecs(prev => {
        const filtered = prev.filter(p => !(p.leftAlias === conn.source && p.rightAlias === conn.target));
        return [
          ...filtered,
          {
            id: eid,
            leftAlias: conn.source!,
            rightAlias: conn.target!,
            leftKey: shared,
            rightKey: rightDefault,
            joinType: "inner",
          },
        ];
      });
      setEdges(eds =>
        addEdge(
          {
            ...conn,
            id: eid,
            label: `INNER: ${shared} = ${rightDefault}`,
            animated: true,
          },
          eds.filter(e => e.id !== eid)
        )
      );
    },
    [syncedNodes, setEdges]
  );

  const updateEdgeSpec = (id: string, patch: Partial<JoinSpec>) => {
    setJoinSpecs(prev =>
      prev.map(spec => {
        if (spec.id !== id) return spec;
        const next = { ...spec, ...patch };
        setEdges(eds =>
          eds.map(e =>
            e.id === id
              ? { ...e, label: `${next.joinType.toUpperCase()}: ${next.leftKey} = ${next.rightKey}` }
              : e
          )
        );
        return next;
      })
    );
  };

  const handleSyncTables = () => {
    const freshDatasets: Node<TableNodeData>[] = datasets.slice(0, 6).map((ds, idx) => ({
      id: `t${idx + 1}`,
      type: "tableNode",
      position: { x: 40 + (idx % 2) * 320, y: 30 + Math.floor(idx / 2) * 165 },
      data: {
        alias: `t${idx + 1}`,
        label: ds.name,
        sourceType: "dataset",
        datasetId: ds.id,
        rowCount: ds.rowCount || 0,
        columns: colsMap[ds.id] || [],
      },
    }));
    const existingExternal = syncedNodes.filter(n => n.data.sourceType === "connection");
    const mergedNodes = [...freshDatasets, ...existingExternal];
    const validIds = new Set(mergedNodes.map(n => n.id));
    setNodes(mergedNodes);
    setJoinSpecs(prev => prev.filter(s => validIds.has(s.leftAlias) && validIds.has(s.rightAlias)));
    setEdges(eds => eds.filter(e => validIds.has(e.source) && validIds.has(e.target)));
  };

  const hasExternalNodes = syncedNodes.some(n => n.data.sourceType === "connection");

  const handleExecute = async (dryRun: boolean) => {
    setRunning(true);
    try {
      const edgesPayload = joinSpecs.map(s => ({
        left_alias: s.leftAlias,
        left_key: s.leftKey,
        right_alias: s.rightAlias,
        right_key: s.rightKey,
        join_type: s.joinType,
      }));
      const res = hasExternalNodes
        ? await api.compileFederatedJoin({
            project_id: projectId,
            nodes: syncedNodes.map(n => ({
              source_type: n.data.sourceType || "dataset",
              dataset_id: n.data.datasetId,
              connection_id: n.data.connectionId,
              table_name: n.data.tableName,
              alias: n.data.alias,
            })),
            edges: edgesPayload,
            computed_columns: computedCols,
            output_name: outputName.trim() || undefined,
            dry_run: dryRun,
            preview_limit: 10,
          })
        : await api.compileVisualJoin({
            project_id: projectId,
            nodes: syncedNodes.map(n => ({ dataset_id: n.data.datasetId!, alias: n.data.alias })),
            edges: edgesPayload,
            computed_columns: computedCols,
            output_name: outputName.trim() || undefined,
            dry_run: dryRun,
            preview_limit: 10,
          });
      if (res.sql) setCompiledSql(res.sql);
      setFedMeta(
        res.execution_modes
          ? { executionModes: res.execution_modes, latencyMs: res.latency_ms }
          : null
      );
      if (dryRun) {
        setPreviewRows({ columns: res.columns || [], rows: res.rows || [], rowCount: res.row_count || 0 });
        toast.success(`SQL compiled safely (${(res.rows || []).length} preview rows)`);
      } else {
        await onMaterialized();
        toast.success(`Materialized joined dataset "${res.dataset?.name || "Visual Join"}"`);
      }
    } catch (e: any) {
      toast.error(`Visual SQL error: ${e?.message || e}`);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <p className="text-[11px] text-slate-500">
          Drag tables and connect handles to define joins. Everything compiles safely via <code className="font-mono">sqlglot</code> AST inspection before DuckDB executes.
        </p>
        <button
          type="button"
          onClick={handleSyncTables}
          className="text-[11px] px-2.5 py-1 border border-slate-300 rounded hover:bg-slate-50 text-slate-700"
        >
          Sync Canvas Tables ({datasets.length})
        </button>
      </div>

      {/* Live Cross-DB External Connection Attachment (Phase C — DuckDB ATTACH) */}
      {extConnections.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 p-2.5 rounded border border-emerald-200 bg-emerald-50/50 text-xs">
          <span className="text-[10px] font-semibold uppercase text-emerald-800 flex items-center gap-1">
            <Plug className="w-3 h-3" /> Attach External DB Table:
          </span>
          <select
            value={selConnId}
            onChange={e => setSelConnId(e.target.value)}
            className="px-2 py-1 border border-emerald-300 rounded bg-white text-xs"
          >
            {extConnections.map(c => (
              <option key={c.id} value={c.id}>{c.name} ({c.connectorType})</option>
            ))}
          </select>
          {selConnTables.length > 0 ? (
            <select
              value={selTableName}
              onChange={e => setSelTableName(e.target.value)}
              className="px-2 py-1 border border-emerald-300 rounded bg-white text-xs font-mono"
            >
              {selConnTables.map(t => <option key={t} value={t}>{t}</option>)}
            </select>
          ) : (
            <input
              value={selTableName}
              onChange={e => setSelTableName(e.target.value)}
              placeholder="table / collection name"
              className="px-2 py-1 border border-emerald-300 rounded bg-white text-xs font-mono"
            />
          )}
          <button
            type="button"
            onClick={handleAttachExternalNode}
            disabled={addingExt || !selConnId}
            className="px-2.5 py-1 bg-emerald-700 text-white rounded hover:bg-emerald-800 disabled:opacity-50 flex items-center gap-1 text-[11px]"
          >
            {addingExt ? <Loader2 className="w-3 h-3 animate-spin" /> : <Plus className="w-3 h-3" />}
            Add to Canvas
          </button>
        </div>
      )}

      {/* React Flow Drag-and-Drop Canvas */}
      <div className="h-[290px] w-full border border-slate-200 rounded-md overflow-hidden bg-slate-50">
        <ReactFlow
          nodes={syncedNodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={onConnect}
          nodeTypes={NODE_TYPES}
          fitView
        >
          <Background />
          <Controls />
        </ReactFlow>
      </div>

      {/* Join Edge Configurator */}
      {joinSpecs.length > 0 && (
        <div className="space-y-2">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Configured Join Edges</p>
          {joinSpecs.map(spec => {
            const leftNode = syncedNodes.find(n => n.id === spec.leftAlias);
            const rightNode = syncedNodes.find(n => n.id === spec.rightAlias);
            const lCols = leftNode?.data.columns || [];
            const rCols = rightNode?.data.columns || [];
            return (
              <div key={spec.id} className="grid grid-cols-1 md:grid-cols-6 gap-2 items-center p-2 border border-slate-200 rounded bg-white text-xs">
                <span className="font-mono font-semibold text-indigo-700">{spec.leftAlias} → {spec.rightAlias}</span>
                <select
                  value={spec.joinType}
                  onChange={e => updateEdgeSpec(spec.id, { joinType: e.target.value as JoinSpec["joinType"] })}
                  className="px-2 py-1 border border-slate-300 rounded uppercase bg-white"
                >
                  <option value="inner">INNER</option>
                  <option value="left">LEFT</option>
                  <option value="right">RIGHT</option>
                  <option value="outer">OUTER</option>
                </select>
                <select
                  value={spec.leftKey}
                  onChange={e => updateEdgeSpec(spec.id, { leftKey: e.target.value })}
                  className="px-2 py-1 border border-slate-300 rounded font-mono bg-white md:col-span-2"
                >
                  {lCols.map(c => <option key={c} value={c}>{spec.leftAlias}.{c}</option>)}
                </select>
                <select
                  value={spec.rightKey}
                  onChange={e => updateEdgeSpec(spec.id, { rightKey: e.target.value })}
                  className="px-2 py-1 border border-slate-300 rounded font-mono bg-white"
                >
                  {rCols.map(c => <option key={c} value={c}>{spec.rightAlias}.{c}</option>)}
                </select>
                <button
                  type="button"
                  onClick={() => {
                    setJoinSpecs(prev => prev.filter(x => x.id !== spec.id));
                    setEdges(eds => eds.filter(e => e.id !== spec.id));
                  }}
                  className="text-slate-400 hover:text-red-600 justify-self-end p-1"
                  aria-label="Remove join edge"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* Low-Code Computed SQL Column */}
      <div className="border border-slate-200 rounded-md p-3 space-y-2 bg-slate-50/70">
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-600 flex items-center gap-1">
            <Sparkles className="w-3 h-3 text-indigo-600" /> Optional Computed SQL Columns (AST Whitelisted)
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
          <input
            type="text"
            value={newCompName}
            onChange={e => setNewCompName(e.target.value)}
            placeholder="column_name"
            className="text-xs px-2 py-1.5 border border-slate-300 rounded bg-white font-mono"
          />
          <input
            type="text"
            value={newCompExpr}
            onChange={e => setNewCompExpr(e.target.value)}
            placeholder="e.g. ROUND(t1.monthly_charges / NULLIF(t1.tenure, 0), 2)"
            className="md:col-span-2 text-xs px-2 py-1.5 border border-slate-300 rounded bg-white font-mono"
          />
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <button
            type="button"
            onClick={() => {
              if (!newCompName.trim() || !newCompExpr.trim()) return;
              setComputedCols(prev => [...prev, { name: newCompName.trim(), expression: newCompExpr.trim() }]);
            }}
            className="text-[11px] px-2.5 py-1 border border-slate-300 bg-white rounded hover:bg-slate-100 flex items-center gap-1"
          >
            <Plus className="w-3 h-3" /> Add Computed Column
          </button>
          {computedCols.map((cc, idx) => (
            <span key={`${cc.name}-${idx}`} className="text-[11px] px-2 py-0.5 rounded bg-indigo-50 border border-indigo-200 text-indigo-800 font-mono flex items-center gap-1.5">
              {cc.name} = {cc.expression}
              <button
                type="button"
                onClick={() => setComputedCols(prev => prev.filter((_, i) => i !== idx))}
                className="text-indigo-500 hover:text-indigo-900"
              >
                ×
              </button>
            </span>
          ))}
        </div>
      </div>

      {/* Live Compiled SQL in Monaco + Action Bar */}
      <div className="space-y-2">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
          Compiled DuckDB SQL (Read-Only Verified Output)
        </span>
        <LowCodeEditor value={compiledSql} language="sql" height={110} readOnly />
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <input
          type="text"
          value={outputName}
          onChange={e => setOutputName(e.target.value)}
          placeholder="Joined dataset name (optional)"
          className="text-xs px-2.5 py-1.5 border border-slate-300 rounded bg-white flex-1 min-w-[200px]"
        />
        <button
          type="button"
          onClick={() => handleExecute(true)}
          disabled={running || syncedNodes.length < 1}
          className="text-xs px-3 py-1.5 border border-indigo-300 bg-indigo-50 text-indigo-800 rounded hover:bg-indigo-100 flex items-center gap-1.5 disabled:opacity-50"
        >
          {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
          Preview SQL (10 Rows)
        </button>
        <button
          type="button"
          onClick={() => handleExecute(false)}
          disabled={running || syncedNodes.length < 1}
          className="text-xs px-3.5 py-1.5 bg-indigo-600 text-white rounded hover:bg-indigo-700 flex items-center gap-1.5 disabled:opacity-50"
        >
          {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <GitMerge className="w-3.5 h-3.5" />}
          Materialize Dataset
        </button>
      </div>

      {fedMeta?.executionModes && (
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span className="text-stone-500 font-medium">DuckDB Federation Modes ({fedMeta.latencyMs ?? 0}ms):</span>
          {Object.entries(fedMeta.executionModes).map(([al, mode]) => (
            <span key={al} className="px-2 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-800 font-mono">
              {al}: {mode}
            </span>
          ))}
        </div>
      )}

      {previewRows && (
        <div className="border border-slate-200 rounded overflow-x-auto">
          <div className="bg-slate-50 px-3 py-1.5 border-b border-slate-200 text-[11px] font-medium flex items-center gap-1.5 text-emerald-700">
            <CheckCircle2 className="w-3.5 h-3.5" />
            Dry-Run Preview ({previewRows.rows.length} rows shown · {previewRows.columns.length} columns)
          </div>
          <table className="w-full text-[11px] font-mono">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                {previewRows.columns.map(c => (
                  <th key={c} className="text-left px-2.5 py-1.5 whitespace-nowrap">{c}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {previewRows.rows.map((r, i) => (
                <tr key={i} className="hover:bg-slate-50">
                  {previewRows.columns.map(c => (
                    <td key={c} className="px-2.5 py-1 whitespace-nowrap text-slate-700">
                      {r[c] === null || r[c] === undefined ? "null" : String(r[c])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
