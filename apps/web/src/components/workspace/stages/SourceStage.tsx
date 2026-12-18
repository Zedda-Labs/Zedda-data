"use client";

import { useState, useRef, useCallback, useEffect } from "react";
import { useAutoSage } from "@/lib/store";
import * as api from "@/lib/api";
import { getSampleCsv } from "@/lib/samples";
import { VisualJoinBuilder } from "@/components/workspace/VisualJoinBuilder";
import {
  Upload as UploadIcon, FileSpreadsheet as FileSpreadsheetIcon, FileJson as FileJsonIcon,
  FileText as FileTextIcon, Database as DatabaseIcon, Loader2 as Loader, GitMerge, Plus, Image as ImageIcon, Sparkles, ArrowRight, Plug,
} from "lucide-react";
import { toast } from "sonner";

const SUPPORTED_FORMATS = [
  { ext: "csv", icon: FileTextIcon, label: "CSV", desc: "Comma-separated values" },
  { ext: "xlsx", icon: FileSpreadsheetIcon, label: "Excel", desc: "XLSX / XLS" },
  { ext: "parquet", icon: DatabaseIcon, label: "Parquet", desc: "Columnar format" },
  { ext: "json", icon: FileJsonIcon, label: "JSON", desc: "Structured records" },
];

export function SourceStage() {
  const {
    uploadDataset, uploadAdditionalDataset, joinProjectDatasets,
    uploadVisionDataset, loadSampleVisionDataset, navigateStage, refreshProjectDetail,
    projects, currentProjectId,
  } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [modalityTab, setModalityTab] = useState<"tabular" | "vision" | "connector">("tabular");
  const [connectors, setConnectors] = useState<any[]>([]);
  const [connName, setConnName] = useState("Production DB");
  const [connType, setConnType] = useState<"postgres" | "mysql" | "sqlite" | "s3_parquet" | "http_csv" | "mongodb">("postgres");
  const [connUri, setConnUri] = useState("");
  const [connQuery, setConnQuery] = useState("SELECT * FROM events LIMIT 100");
  const [selectedConnId, setSelectedConnId] = useState("");
  const [connTables, setConnTables] = useState<string[]>([]);
  const [connPreview, setConnPreview] = useState<{ columns: string[]; rows: any[] } | null>(null);
  const [connBusy, setConnBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const visionInput = useRef<HTMLInputElement>(null);
  const extraInput = useRef<HTMLInputElement>(null);

  const [leftId, setLeftId] = useState("");
  const [rightId, setRightId] = useState("");
  const [leftKey, setLeftKey] = useState("");
  const [rightKey, setRightKey] = useState("");
  const [joinType, setJoinType] = useState<"inner" | "left" | "right" | "outer">("inner");
  const [joinName, setJoinName] = useState("");
  const [joining, setJoining] = useState(false);
  const [joinUiMode, setJoinUiMode] = useState<"classic" | "visual">("visual");
  const [colsMap, setColsMap] = useState<Record<string, string[]>>({});

  const projectDatasets = (project?.datasets || []).filter(d => (d.modality || "tabular") === "tabular");
  const activeLeftId = leftId && projectDatasets.some(d => d.id === leftId) ? leftId : (projectDatasets[0]?.id || "");
  const activeRightId = rightId && projectDatasets.some(d => d.id === rightId)
    ? rightId
    : (projectDatasets[1]?.id || projectDatasets[0]?.id || "");

  useEffect(() => {
    for (const id of [activeLeftId, activeRightId]) {
      if (!id || colsMap[id]) continue;
      api.getDatasetPreview(id, 5)
        .then(res => setColsMap(prev => ({ ...prev, [id]: res.columns || [] })))
        .catch(() => {});
    }
  }, [activeLeftId, activeRightId, colsMap]);

  const leftCols = colsMap[activeLeftId] || [];
  const rightCols = colsMap[activeRightId] || [];
  const activeLeftKey = leftCols.includes(leftKey) ? leftKey : (leftCols[0] || "");
  const activeRightKey = rightCols.includes(rightKey) ? rightKey : (rightCols.includes(activeLeftKey) ? activeLeftKey : (rightCols[0] || ""));

  const handleFile = useCallback(async (file: File) => {
    setUploading(true);
    const result = await uploadDataset(file);
    setUploading(false);
    if (result.success) {
      toast.success(`Loaded ${file.name}`);
    } else {
      toast.error(`Upload failed: ${result.error}`);
    }
  }, [uploadDataset]);

  const handleExtraTable = async (file: File) => {
    setUploading(true);
    const res = await uploadAdditionalDataset(file);
    setUploading(false);
    if (res.success && res.datasetId) {
      setRightId(res.datasetId);
      toast.success(`Added table ${file.name} for joining`);
    } else {
      toast.error(`Upload failed: ${res.error}`);
    }
  };

  const handleJoin = async () => {
    if (!activeLeftId || !activeRightId || !activeLeftKey || !activeRightKey) {
      toast.error("Select both datasets and join key columns");
      return;
    }
    setJoining(true);
    const res = await joinProjectDatasets({
      leftDatasetId: activeLeftId,
      rightDatasetId: activeRightId,
      leftKey: activeLeftKey,
      rightKey: activeRightKey,
      joinType,
      outputName: joinName.trim() || undefined,
    });
    setJoining(false);
    if (res.success) {
      toast.success("Datasets joined and profiled cleanly ✓");
    } else {
      toast.error(`Join failed: ${res.error}`);
    }
  };

  const handleVisionZip = async (file: File) => {
    setUploading(true);
    const res = await uploadVisionDataset(file);
    setUploading(false);
    if (res.success) {
      toast.success(`Loaded Vision dataset (${res.profile?.totalImages || 0} images)`);
    } else {
      toast.error(`Vision upload failed: ${res.error}`);
    }
  };

  useEffect(() => {
    if (!currentProjectId) return;
    let active = true;
    api.listConnectors(currentProjectId)
      .then(list => {
        if (!active) return;
        setConnectors(list);
        setSelectedConnId(prev =>
          prev && list.some(c => c.id === prev) ? prev : (list[0]?.id || "")
        );
      })
      .catch(() => {});
    return () => { active = false; };
  }, [currentProjectId, modalityTab]);

  const handleLoadSampleVision = async (taskType: "classification" | "object_detection" = "classification") => {
    setUploading(true);
    const res = await loadSampleVisionDataset(taskType);
    setUploading(false);
    if (res.success) {
      toast.success(
        taskType === "object_detection"
          ? "Loaded built-in YOLO Object Detection sample dataset"
          : "Loaded built-in 3-class Vision defect inspection dataset"
      );
    } else {
      toast.error(`Vision sample load failed: ${res.error}`);
    }
  };

  const handleCreateConnector = async () => {
    if (!currentProjectId || !connUri.trim()) {
      toast.error("Enter connection URI or URL");
      return;
    }
    setConnBusy(true);
    try {
      const cfg = connType === "http_csv" ? { url: connUri.trim() } : { uri: connUri.trim() };
      const res = await api.createConnector(currentProjectId, {
        name: connName.trim() || connType,
        connector_type: connType,
        config: cfg,
        test_before_save: true,
      });
      toast.success("Connection verified & encrypted");
      setSelectedConnId(res.connection.id);
      const list = await api.listConnectors(currentProjectId);
      setConnectors(list);
      const tbls = await api.listConnectorTables(res.connection.id).catch(() => ({ tables: [] }));
      setConnTables(tbls.tables || []);
    } catch (e: any) {
      toast.error(e?.message || "Connection failed");
    } finally {
      setConnBusy(false);
    }
  };

  const handlePreviewConnector = async () => {
    if (!selectedConnId) return;
    setConnBusy(true);
    try {
      const prev = await api.previewConnector(selectedConnId, connQuery, 25);
      setConnPreview(prev);
    } catch (e: any) {
      toast.error(e?.message || "Preview failed");
    } finally {
      setConnBusy(false);
    }
  };

  const handleImportConnector = async () => {
    if (!selectedConnId) return;
    setConnBusy(true);
    try {
      await api.importConnector(selectedConnId, connQuery, `${connName} Snapshot`);
      await refreshProjectDetail();
      toast.success("Snapshot imported into Project Datasets");
      setModalityTab("tabular");
    } catch (e: any) {
      toast.error(e?.message || "Snapshot import failed");
    } finally {
      setConnBusy(false);
    }
  };

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const visionProfile = project?.source?.modality === "vision" ? project.source.metadata : null;

  return (
    <div className="max-w-4xl mx-auto py-6 space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Connect your data source</h2>
          <p className="text-sm text-slate-500 mt-1">
            Ingest Tabular data (CSV, Excel, Parquet, JSON + Relational Joins) or Computer Vision labeled image archives.
          </p>
        </div>
        <div className="flex rounded-md border border-slate-200 bg-white p-0.5 text-xs">
          <button
            onClick={() => setModalityTab("tabular")}
            className={`px-3 py-1 rounded flex items-center gap-1.5 transition ${
              modalityTab === "tabular" ? "bg-slate-900 text-white font-medium" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <DatabaseIcon className="w-3.5 h-3.5" /> Tabular Data
          </button>
          <button
            onClick={() => setModalityTab("vision")}
            className={`px-3 py-1 rounded flex items-center gap-1.5 transition ${
              modalityTab === "vision" ? "bg-indigo-600 text-white font-medium" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <ImageIcon className="w-3.5 h-3.5" /> Computer Vision (CNN / YOLO)
          </button>
          <button
            onClick={() => setModalityTab("connector")}
            className={`px-3 py-1 rounded flex items-center gap-1.5 transition ${
              modalityTab === "connector" ? "bg-emerald-700 text-white font-medium" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Plug className="w-3.5 h-3.5" /> Database / Cloud Source
          </button>
        </div>
      </div>

      {modalityTab === "connector" ? (
        <div className="space-y-4">
          <div className="bi-card p-5 space-y-3">
            <h3 className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
              <Plug className="w-4 h-4 text-emerald-700" /> Live External Database & Cloud Warehouse Connector
            </h3>
            <p className="text-[11px] text-slate-500">
              Credentials are encrypted at rest via Fernet (`SECRET_KEY`). Import snapshots directly into Datasets for Joins, BI Studio & AutoML.
            </p>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
              <input
                value={connName}
                onChange={e => setConnName(e.target.value)}
                placeholder="Connection Name"
                className="text-xs px-2.5 py-1.5 border border-slate-300 rounded"
              />
              <select
                value={connType}
                onChange={e => setConnType(e.target.value as any)}
                className="text-xs px-2.5 py-1.5 border border-slate-300 rounded bg-white"
              >
                <option value="postgres">PostgreSQL URI</option>
                <option value="mysql">MySQL URI</option>
                <option value="sqlite">SQLite URI / Path</option>
                <option value="mongodb">MongoDB URI (mongodb://...)</option>
                <option value="s3_parquet">S3 Parquet URI (s3://...)</option>
                <option value="http_csv">HTTP CSV / Parquet URL</option>
              </select>
              <input
                value={connUri}
                onChange={e => setConnUri(e.target.value)}
                placeholder={
                  connType === "http_csv"
                    ? "https://example.com/data.csv"
                    : connType === "mongodb"
                      ? "mongodb://user:pass@host:27017/mydb"
                      : "postgresql://user:pass@host:5432/db"
                }
                className="text-xs px-2.5 py-1.5 border border-slate-300 rounded font-mono"
              />
            </div>
            <button
              onClick={handleCreateConnector}
              disabled={connBusy}
              className="text-xs px-3 py-1.5 bg-emerald-700 text-white rounded hover:bg-emerald-800 disabled:opacity-50"
            >
              {connBusy ? "Testing…" : "Test & Save Encrypted Connection"}
            </button>
          </div>

          {connectors.length > 0 && (
            <div className="bi-card p-5 space-y-3">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5 items-end">
                <div>
                  <label className="text-[10px] text-slate-500 uppercase">Saved Connection</label>
                  <select
                    value={selectedConnId}
                    onChange={e => setSelectedConnId(e.target.value)}
                    className="w-full text-xs px-2 py-1.5 border border-slate-300 rounded bg-white mt-0.5"
                  >
                    {connectors.map(c => (
                      <option key={c.id} value={c.id}>{c.name} ({c.connectorType})</option>
                    ))}
                  </select>
                </div>
                <div className="md:col-span-2">
                  <label className="text-[10px] text-slate-500 uppercase">Table Name or Read-Only SQL SELECT</label>
                  <input
                    value={connQuery}
                    onChange={e => setConnQuery(e.target.value)}
                    className="w-full text-xs px-2.5 py-1.5 border border-slate-300 rounded font-mono mt-0.5"
                  />
                </div>
              </div>
              {connTables.length > 0 && (
                <div className="flex flex-wrap gap-1.5 text-[11px]">
                  <span className="text-slate-500">Tables:</span>
                  {connTables.map(t => (
                    <button key={t} onClick={() => setConnQuery(t)} className="px-2 py-0.5 rounded bg-slate-100 hover:bg-slate-200 font-mono">
                      {t}
                    </button>
                  ))}
                </div>
              )}
              <div className="flex gap-2">
                <button onClick={handlePreviewConnector} disabled={connBusy} className="text-xs px-3 py-1.5 border border-slate-300 rounded hover:bg-slate-50">
                  Run SQL Preview
                </button>
                <button onClick={handleImportConnector} disabled={connBusy} className="text-xs px-3 py-1.5 bg-slate-900 text-white rounded hover:bg-slate-800">
                  Import Snapshot into Dataset
                </button>
              </div>
              {connPreview && (
                <div className="overflow-x-auto border border-slate-200 rounded max-h-56">
                  <table className="w-full text-[11px] text-left">
                    <thead className="bg-slate-50 border-b border-slate-200">
                      <tr>
                        {connPreview.columns.map(col => <th key={col} className="px-2.5 py-1.5 font-mono">{col}</th>)}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {connPreview.rows.slice(0, 10).map((r, i) => (
                        <tr key={i}>
                          {connPreview.columns.map(col => <td key={col} className="px-2.5 py-1 font-mono truncate max-w-[160px]">{String(r[col] ?? "")}</td>)}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      ) : modalityTab === "vision" ? (
        <div className="space-y-4">
          <div
            onClick={() => !uploading && visionInput.current?.click()}
            className="bi-card border-2 border-dashed border-indigo-200 hover:border-indigo-400 p-10 text-center cursor-pointer transition"
          >
            <input
              ref={visionInput}
              type="file"
              accept=".zip"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleVisionZip(f);
                e.target.value = "";
              }}
            />
            {uploading ? (
              <div className="space-y-2">
                <Loader className="w-8 h-8 mx-auto text-indigo-600 animate-spin" />
                <p className="text-sm text-slate-700">Profiling image classes and thumbnails…</p>
              </div>
            ) : (
              <div className="space-y-2">
                <ImageIcon className="w-8 h-8 mx-auto text-indigo-500" />
                <p className="text-sm text-slate-700">
                  <span className="font-semibold text-indigo-600">Upload labeled image .zip archive</span>
                </p>
                <p className="text-[11px] text-slate-400">
                  Structure folders by class label (e.g. <code>class_a/img1.png</code>, <code>class_b/img2.jpg</code>)
                </p>
              </div>
            )}
          </div>

          <div className="bi-card p-4 flex items-center justify-between flex-wrap gap-3">
            <div>
              <p className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-indigo-600" />
                No image ZIP ready? Load built-in Surface Defect Inspection dataset
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                48 RGB images across 3 visual classes (clean_surface, scratch_defect, spot_defect) generated cleanly for CNN training.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => handleLoadSampleVision("classification")}
                disabled={uploading}
                className="text-xs px-3 py-1.5 bg-indigo-600 text-white rounded hover:bg-indigo-700 disabled:opacity-50"
              >
                Load Vision Sample
              </button>
              <button
                onClick={() => handleLoadSampleVision("object_detection")}
                disabled={uploading}
                className="text-xs px-3 py-1.5 border border-indigo-300 bg-indigo-50 text-indigo-800 rounded hover:bg-indigo-100 disabled:opacity-50"
              >
                Load YOLO Detection Sample
              </button>
            </div>
          </div>

          {visionProfile && (
            <div className="bi-card p-4 space-y-4">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    Image Dataset Loaded ({visionProfile.totalImages} images · {visionProfile.numClasses} classes)
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Avg resolution: {visionProfile.avgWidth}×{visionProfile.avgHeight}px
                  </p>
                </div>
                <button
                  onClick={() => navigateStage("train")}
                  className="text-xs px-3 py-1.5 bg-slate-900 text-white rounded hover:bg-slate-800 flex items-center gap-1.5"
                >
                  Train PyTorch CNN <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="flex flex-wrap gap-2">
                {Object.entries(visionProfile.classCounts || {}).map(([cls, cnt]: any) => (
                  <span key={cls} className="text-[11px] px-2.5 py-1 rounded bg-indigo-50 text-indigo-800 border border-indigo-200 font-mono">
                    {cls}: <strong>{cnt}</strong>
                  </span>
                ))}
              </div>

              {Array.isArray(visionProfile.thumbnails) && visionProfile.thumbnails.length > 0 && (
                <div className="grid grid-cols-3 md:grid-cols-6 gap-2.5">
                  {visionProfile.thumbnails.map((t: any, idx: number) => (
                    <div key={idx} className="border border-slate-200 rounded p-1.5 bg-slate-50 text-center space-y-1">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={t.thumbnailDataUrl} alt={t.className} className="w-full h-16 object-contain rounded bg-white" />
                      <p className="text-[10px] font-mono text-slate-700 truncate">{t.className}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        <>

      {/* Dropzone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        onClick={() => !uploading && fileInput.current?.click()}
        className={`bi-card border-2 border-dashed p-10 text-center cursor-pointer transition ${
          dragOver ? "border-indigo-600 bg-indigo-50/40" : "border-slate-300 hover:border-slate-400"
        }`}
      >
        <input
          ref={fileInput}
          type="file"
          accept=".csv,.xlsx,.xls,.parquet,.json"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) handleFile(file);
            e.target.value = "";
          }}
        />
        {uploading ? (
          <div className="space-y-2">
            <Loader className="w-8 h-8 mx-auto text-indigo-500 animate-spin" />
            <p className="text-sm text-slate-700">Loading into Polars runtime…</p>
          </div>
        ) : (
          <div className="space-y-2">
            <UploadIcon className="w-8 h-8 mx-auto text-slate-400" />
            <p className="text-sm text-slate-700">
              <span className="font-semibold text-indigo-600">Click to upload</span> or drag & drop
            </p>
            <p className="text-[11px] text-slate-400">CSV, Excel, Parquet, or JSON · up to ~50MB recommended</p>
          </div>
        )}
      </div>

      {/* Supported formats */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
        {SUPPORTED_FORMATS.map(f => {
          const Icon = f.icon;
          return (
            <div key={f.ext} className="bi-card p-3 text-center">
              <Icon className="w-4 h-4 mx-auto text-slate-500 mb-1" />
              <p className="text-xs font-medium text-slate-800">{f.label}</p>
              <p className="text-[10px] text-slate-400">{f.desc}</p>
            </div>
          );
        })}
      </div>

      {/* Multi-Table SQL / DuckDB Cross-DB Federation Join Builder */}
      {(projectDatasets.length >= 1 || connectors.length >= 1) && (
        <div className="bi-card p-4 space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-2">
              <GitMerge className="w-4 h-4 text-indigo-600" />
              <div>
                <h3 className="text-xs font-semibold text-slate-900">Relational Multi-Table & Live Cross-DB Join Builder</h3>
                <p className="text-[11px] text-slate-500">Join project datasets with live Postgres, MySQL, SQLite, MongoDB & S3 tables via DuckDB ATTACH.</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {(projectDatasets.length >= 2 || projectDatasets.length + connectors.length >= 2) && (
                <div className="flex rounded border border-slate-200 bg-white p-0.5 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setJoinUiMode("visual")}
                    className={`px-2 py-0.5 rounded ${joinUiMode === "visual" ? "bg-indigo-600 text-white font-medium" : "text-slate-600 hover:text-slate-900"}`}
                  >
                    Visual Flow (@xyflow)
                  </button>
                  {projectDatasets.length >= 2 && (
                    <button
                      type="button"
                      onClick={() => setJoinUiMode("classic")}
                      className={`px-2 py-0.5 rounded ${joinUiMode === "classic" ? "bg-slate-900 text-white font-medium" : "text-slate-600 hover:text-slate-900"}`}
                    >
                      Classic Join
                    </button>
                  )}
                </div>
              )}
              <input
                ref={extraInput}
                type="file"
                accept=".csv,.xlsx,.xls,.parquet,.json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleExtraTable(f);
                  e.target.value = "";
                }}
              />
              <button
                onClick={() => extraInput.current?.click()}
                disabled={uploading}
                className="text-xs px-2.5 py-1.5 border border-slate-300 rounded hover:bg-slate-50 flex items-center gap-1 text-slate-700"
              >
                <Plus className="w-3.5 h-3.5" /> Add Lookup Table
              </button>
            </div>
          </div>

          {(projectDatasets.length >= 2 || (connectors.length >= 1 && projectDatasets.length + connectors.length >= 2)) && joinUiMode === "visual" && currentProjectId && (
            <div className="pt-2 border-t border-slate-100">
              <VisualJoinBuilder
                projectId={currentProjectId}
                datasets={projectDatasets}
                colsMap={colsMap}
                onMaterialized={refreshProjectDetail}
              />
            </div>
          )}

          {projectDatasets.length >= 2 && joinUiMode === "classic" && (
            <div className="grid grid-cols-1 md:grid-cols-6 gap-2.5 items-end pt-2 border-t border-slate-100">
              <div>
                <label className="text-[10px] text-slate-500 uppercase">Left Table</label>
                <select value={activeLeftId} onChange={e => setLeftId(e.target.value)} className="w-full text-xs px-2 py-1.5 border border-slate-300 rounded mt-0.5 bg-white">
                  {projectDatasets.map(d => (
                    <option key={d.id} value={d.id}>{d.name} ({d.rowCount}r)</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-[10px] text-slate-500 uppercase">Left Key</label>
                <select value={activeLeftKey} onChange={e => setLeftKey(e.target.value)} className="w-full text-xs px-2 py-1.5 border border-slate-300 rounded mt-0.5 bg-white font-mono">
                  {leftCols.map(c => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              <div>
                <label className="text-[10px] text-slate-500 uppercase">Join Type</label>
                <select value={joinType} onChange={e => setJoinType(e.target.value as any)} className="w-full text-xs px-2 py-1.5 border border-slate-300 rounded mt-0.5 bg-white uppercase">
                  <option value="inner">INNER</option>
                  <option value="left">LEFT</option>
                  <option value="right">RIGHT</option>
                  <option value="outer">OUTER</option>
                </select>
              </div>
              <div>
                <label className="text-[10px] text-slate-500 uppercase">Right Table</label>
                <select value={activeRightId} onChange={e => setRightId(e.target.value)} className="w-full text-xs px-2 py-1.5 border border-slate-300 rounded mt-0.5 bg-white">
                  {projectDatasets.map(d => (
                    <option key={d.id} value={d.id}>{d.name} ({d.rowCount}r)</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-[10px] text-slate-500 uppercase">Right Key</label>
                <select value={activeRightKey} onChange={e => setRightKey(e.target.value)} className="w-full text-xs px-2 py-1.5 border border-slate-300 rounded mt-0.5 bg-white font-mono">
                  {rightCols.map(c => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              <button
                onClick={handleJoin}
                disabled={joining}
                className="text-xs px-3 py-1.5 bg-indigo-600 text-white rounded hover:bg-indigo-700 disabled:opacity-50 h-8 flex items-center justify-center gap-1"
              >
                {joining ? <Loader className="w-3.5 h-3.5 animate-spin" /> : <GitMerge className="w-3.5 h-3.5" />}
                Join Tables
              </button>
              <div className="md:col-span-6">
                <input
                  type="text"
                  value={joinName}
                  onChange={e => setJoinName(e.target.value)}
                  placeholder="Optional joined table name (default: left ⋈ right)"
                  className="w-full text-xs px-2.5 py-1.5 border border-slate-200 rounded bg-slate-50"
                />
              </div>
            </div>
          )}
        </div>
      )}

      {/* Sample datasets */}
      <div className="bi-card p-4 space-y-2">
        <p className="text-xs font-medium text-slate-700">Don&apos;t have a dataset handy? Try a built-in sample:</p>
        <div className="flex flex-wrap gap-2">
          <SampleButton
            label="Titanic (classification)"
            onClick={() => loadSample("titanic", handleFile)}
          />
          <SampleButton
            label="Housing (regression)"
            onClick={() => loadSample("housing", handleFile)}
          />
          <SampleButton
            label="Customer Churn (classification)"
            onClick={() => loadSample("churn", handleFile)}
          />
        </div>
      </div>
        </>
      )}
    </div>
  );
}

function SampleButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="text-xs px-2.5 py-1.5 border border-slate-300 rounded hover:bg-slate-100 text-slate-700 bg-white"
    >
      {label}
    </button>
  );
}

function loadSample(name: "titanic" | "housing" | "churn", handle: (file: File) => void) {
  const csv = getSampleCsv(name);
  const file = new File([csv], `${name}.csv`, { type: "text/csv" });
  handle(file);
}
