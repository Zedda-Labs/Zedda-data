"use client";

import { Button } from "@/components/ui/button";
import { DataGrid } from "@/components/ui/data-grid";

import { useState, useRef, useCallback, useEffect, useId } from "react";
import { useAutoSage } from "@/lib/store";
import * as api from "@/lib/api";
import { getSampleCsv } from "@/lib/samples";
import { VisualJoinBuilder } from "@/components/workspace/VisualJoinBuilder";
import {
  Upload as UploadIcon, Database as DatabaseIcon, Loader2 as Loader, GitMerge, Plus, Image as ImageIcon, Sparkles, ArrowRight, Plug,
} from "lucide-react";
import { toast } from "sonner";

type SourceMethod = "tabular" | "vision" | "connector";

const sourceMethods = [
  { id: "tabular", label: "Upload file", icon: UploadIcon },
  { id: "connector", label: "Database or cloud", icon: DatabaseIcon },
  { id: "vision", label: "Image archive", icon: ImageIcon },
] as const;

export function SourceStage() {
  const {
    uploadDataset, uploadAdditionalDataset, joinProjectDatasets,
    uploadVisionDataset, loadSampleVisionDataset, navigateStage, refreshProjectDetail,
    projects, currentProjectId,
  } = useAutoSage();
  const fieldId = useId();
  const project = projects.find(p => p.id === currentProjectId);
  const [modalityTab, setModalityTab] = useState<SourceMethod>("tabular");
  const [connectors, setConnectors] = useState<Array<{ id: string; name: string; connectorType: string }>>([]);
  const [connName, setConnName] = useState("");
  const [connType, setConnType] = useState<"postgres" | "mysql" | "sqlite" | "s3_parquet" | "http_csv" | "mongodb">("postgres");
  const [connUri, setConnUri] = useState("");
  const [connQuery, setConnQuery] = useState("SELECT * FROM events LIMIT 100");
  const [selectedConnId, setSelectedConnId] = useState("");
  const [connTables, setConnTables] = useState<string[]>([]);
  const [connPreview, setConnPreview] = useState<{ columns: string[]; rows: any[] } | null>(null);
  const [connectionAction, setConnectionAction] = useState<"save" | "preview" | "import" | null>(null);
  const connBusy = connectionAction !== null;
  const [connectionError, setConnectionError] = useState("");
  const [connectionListStatus, setConnectionListStatus] = useState<"loading" | "ready" | "error">("loading");
  const [connectionListAttempt, setConnectionListAttempt] = useState(0);
  const [reviewSnapshot, setReviewSnapshot] = useState(false);
  const [snapshotResult, setSnapshotResult] = useState<{ name: string; rows?: number; columns?: number; refreshed: boolean } | null>(null);
  const [pendingUpload, setPendingUpload] = useState<File | null>(null);
  const [pendingArchive, setPendingArchive] = useState<File | null>(null);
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
      setPendingUpload(null);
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
      setPendingArchive(null);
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
        setConnectionListStatus("ready");
        setSelectedConnId(prev =>
          prev && list.some(c => c.id === prev) ? prev : (list[0]?.id || "")
        );
      })
      .catch(() => { if (active) setConnectionListStatus("error"); });
    return () => { active = false; };
  }, [currentProjectId, connectionListAttempt]);

  useEffect(() => {
    if (!selectedConnId) return;
    let active = true;
    api.listConnectorTables(selectedConnId)
      .then(result => { if (active) setConnTables(result.tables || []); })
      .catch(() => {});
    return () => { active = false; };
  }, [selectedConnId]);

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
    setConnectionError("");
    setConnectionAction("save");
    try {
      const cfg = connType === "http_csv" ? { url: connUri.trim() } : { uri: connUri.trim() };
      const res = await api.createConnector(currentProjectId, {
        name: connName.trim() || connType,
        connector_type: connType,
        config: cfg,
        test_before_save: true,
      });
      setConnectors(list => [...list, {
        id: res.connection.id, name: connName.trim() || connType, connectorType: connType,
      }]);
      selectConnection(res.connection.id);
      setConnUri("");
      toast.success("Connection verified and saved");
    } catch {
      setConnectionError("Couldn’t verify or save the connection. Check the address and access settings.");
    } finally {
      setConnectionAction(null);
    }
  };

  function resetReview() {
    setConnPreview(null);
    setReviewSnapshot(false);
    setConnectionError("");
    setSnapshotResult(null);
  }

  function selectConnection(id: string) {
    resetReview();
    if (id !== selectedConnId) setConnTables([]);
    setSelectedConnId(id);
  }

  function changeQuery(query: string) {
    resetReview();
    setConnQuery(query);
  }

  const savedConnection = connectors.find(connection => connection.id === selectedConnId);
  const snapshotName = savedConnection ? `${savedConnection.name} Snapshot` : "";

  async function handlePreviewConnector() {
    if (!selectedConnId || connBusy) return;
    resetReview();
    setConnectionAction("preview");
    try {
      setConnPreview(await api.previewConnector(selectedConnId, connQuery, 25));
      setReviewSnapshot(true);
    } catch {
      setConnectionError("Couldn’t load a preview. Check the table or query and confirm the connection has read access.");
    } finally {
      setConnectionAction(null);
    }
  }

  async function handleImportConnector() {
    if (!selectedConnId || !currentProjectId || connBusy || !reviewSnapshot) return;
    setConnectionError("");
    setConnectionAction("import");
    setReviewSnapshot(false);
    try {
      const result = await api.importConnector(selectedConnId, connQuery, snapshotName);
      let refreshed = true;
      try {
        await refreshProjectDetail(currentProjectId);
      } catch {
        refreshed = false;
      }
      setSnapshotResult({
        name: result?.dataset?.name ?? snapshotName,
        rows: result?.dataset?.row_count,
        columns: result?.dataset?.col_count,
        refreshed,
      });
    } catch {
      setConnectionError("Couldn’t confirm the import. Check the project datasets before importing again.");
    } finally {
      setConnectionAction(null);
    }
  }

  function onDrop(event: React.DragEvent) {
    event.preventDefault();
    setDragOver(false);
    if (!uploading) setPendingUpload(event.dataTransfer.files?.[0] ?? null);
  }

  const visionProfile = project?.source?.modality === "vision" ? project.source.metadata : null;

  return (
    <div className="source-workspace mx-auto w-full max-w-[1440px] space-y-6 px-0.5 py-2 sm:py-3">
      <header>
        <h1 className="workspace-title">Data sources</h1>
        <p className="mt-1 break-words text-sm text-muted-foreground">
          Import data into <span className="font-medium text-foreground">{project?.name}</span>.
        </p>
      </header>

      <nav aria-label="Source method" className="flex flex-wrap gap-x-4 border-b border-border sm:gap-x-6">
        {sourceMethods.map(({ id, label, icon: Icon }) => (
          <button key={id} type="button" aria-pressed={modalityTab === id}
            disabled={connBusy || uploading}
            onClick={() => setModalityTab(id)}
            className={`flex min-h-10 items-center gap-2 border-b-2 px-1 text-sm font-medium disabled:opacity-60 ${
              modalityTab === id ? "border-primary text-primary" : "border-transparent text-muted-foreground hover:text-foreground"
            }`}>
            <Icon aria-hidden="true" className="size-4" />{label}
          </button>
        ))}
      </nav>

      {modalityTab === "connector" ? (
        <div className="space-y-4" aria-busy={connBusy}>
          {connectionListStatus === "loading" && <p role="status" className="text-sm text-muted-foreground">Loading saved connections…</p>}
          {connectionListStatus === "error" && (
            <div role="status" className="flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
              Saved connections couldn’t be loaded.
              <Button variant="outline" onClick={() => {
                setConnectionListStatus("loading");
                setConnectionListAttempt(attempt => attempt + 1);
              }}>Try again</Button>
            </div>
          )}

          {savedConnection && (
            <section className="bi-card space-y-4 p-4 sm:p-5" aria-labelledby="saved-source">
              <h2 id="saved-source" className="workspace-heading">Saved connection</h2>
              <div className="grid items-end gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)_auto]">
                <label className="grid gap-1.5 text-sm font-medium">
                  Connection
                  <select className="source-field" value={selectedConnId} disabled={connBusy}
                    onChange={event => selectConnection(event.target.value)}>
                    {connectors.map(connection => (
                      <option key={connection.id} value={connection.id}>{connection.name} ({connection.connectorType})</option>
                    ))}
                  </select>
                </label>
                <label className="grid gap-1.5 text-sm font-medium">
                  Table name or read-only query
                  <input className="source-field font-mono text-[13px]" value={connQuery} disabled={connBusy}
                    onChange={event => changeQuery(event.target.value)} />
                </label>
                <Button variant={reviewSnapshot ? "outline" : "default"} disabled={connBusy}
                  onClick={handlePreviewConnector}>{connectionAction === "preview" ? "Loading preview…" : "Preview rows"}</Button>
              </div>

              {connTables.length > 0 && (
                <details className="text-sm">
                  <summary className="cursor-pointer text-primary">Browse available tables</summary>
                  <div className="mt-2 flex max-h-48 flex-wrap gap-2 overflow-auto p-1">
                    {connTables.map(table => <Button key={table} size="sm" variant="outline" disabled={connBusy}
                      className="max-w-full font-mono" onClick={() => changeQuery(table)}>
                      <span className="truncate" title={table}>{table}</span>
                    </Button>)}
                  </div>
                </details>
              )}
              {!reviewSnapshot && !snapshotResult && connectionAction !== "import" && (
                <Button variant="link" className="h-auto px-0" disabled={connBusy}
                  onClick={() => { setConnectionError(""); setReviewSnapshot(true); }}>Review import without preview</Button>
              )}
            </section>
          )}
          {connectionError && <p role="alert" className="rounded-md border border-destructive/30 p-3 text-sm text-destructive">{connectionError}</p>}
          {connPreview && <DataGrid title="Sample rows" columns={connPreview.columns} rows={connPreview.rows} initialPageSize={25} />}
          {(reviewSnapshot || connectionAction === "import") && (
            <section aria-label="Review snapshot import" className="bi-card flex flex-wrap items-center justify-between gap-4 bg-muted p-4 sm:p-5">
              <div className="min-w-0">
                <h2 className="workspace-heading">Review snapshot</h2>
                <p className="mt-1 break-words text-sm">Create <strong>{snapshotName}</strong> in <strong>{project?.name}</strong>.</p>
                <p className="mt-1 text-[13px] text-muted-foreground">One-time import.{!connPreview && " No sample rows have been loaded."}</p>
              </div>
              <Button onClick={handleImportConnector} disabled={connBusy}>{connectionAction === "import" ? "Importing snapshot…" : "Import snapshot"}</Button>
            </section>
          )}
          {snapshotResult && (
            <div className="bi-card flex flex-wrap items-center justify-between gap-3 p-4">
              <div role="status" className="min-w-0 break-words text-sm">
                <p className="font-medium text-[#176649]">Imported {snapshotResult.name}</p>
                {typeof snapshotResult.rows === "number" && typeof snapshotResult.columns === "number" && (
                  <p className="mt-1 tabular-nums text-muted-foreground">{snapshotResult.rows.toLocaleString()} rows · {snapshotResult.columns.toLocaleString()} columns</p>
                )}
                {!snapshotResult.refreshed && <p className="text-muted-foreground">Reopen the project to refresh its dataset list.</p>}
              </div>
              <Button variant="outline" onClick={() => setModalityTab("tabular")}>View project datasets</Button>
            </div>
          )}

          <details className="bi-card" open={connectionListStatus === "ready" && !savedConnection ? true : undefined}>
            <summary className="cursor-pointer px-4 py-4 text-sm font-semibold sm:px-5">Add a connection</summary>
            <form className="space-y-4 border-t p-4 sm:p-5" onSubmit={event => { event.preventDefault(); void handleCreateConnector(); }}>
              <fieldset className="grid gap-4 md:grid-cols-3" disabled={connBusy}>
                <label className="grid gap-1.5 text-sm font-medium">Connection name
                  <input className="source-field" value={connName} onChange={event => setConnName(event.target.value)} placeholder="Sales reporting" />
                </label>
                <label className="grid gap-1.5 text-sm font-medium">Source type
                  <select className="source-field" value={connType} onChange={event => setConnType(event.target.value as typeof connType)}>
                    <option value="postgres">PostgreSQL</option>
                    <option value="mysql">MySQL</option>
                    <option value="sqlite">SQLite</option>
                    <option value="mongodb">MongoDB</option>
                    <option value="s3_parquet">Amazon S3 (Parquet)</option>
                    <option value="http_csv">HTTP (CSV or Parquet)</option>
                  </select>
                </label>
                <label className="grid gap-1.5 text-sm font-medium">Connection address
                  <input className="source-field font-mono text-[13px]" type="password" required autoComplete="off"
                    value={connUri} onChange={event => setConnUri(event.target.value)} placeholder="URI, URL or SQLite path" />
                </label>
              </fieldset>
              <Button type="submit" disabled={connBusy || connectionListStatus === "loading"} variant={savedConnection ? "outline" : "default"}>{connectionAction === "save" ? "Testing connection…" : "Test and save connection"}</Button>
            </form>
          </details>
        </div>
      ) : modalityTab === "vision" ? (
        <div className="space-y-4">
          <section className="bi-card p-5 sm:p-6">
            <input ref={visionInput} type="file" accept=".zip" className="hidden"
              onChange={event => {
                setPendingArchive(event.target.files?.[0] ?? null);
                event.target.value = "";
              }} />
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="workspace-heading">Upload an image archive</h2>
                <p className="mt-1 text-sm text-muted-foreground">Choose a ZIP file with images organized by class.</p>
              </div>
              <Button variant={pendingArchive ? "outline" : "default"} disabled={uploading}
                onClick={() => visionInput.current?.click()}><ImageIcon />Choose archive</Button>
            </div>
            {pendingArchive && (
              <UploadReview file={pendingArchive} projectName={project?.name} busy={uploading}
                replacesSource={Boolean(project?.source)}
                onCancel={() => setPendingArchive(null)} onImport={() => handleVisionZip(pendingArchive)} />
            )}
          </section>

          <div className="bi-card p-4 flex items-center justify-between flex-wrap gap-3">
            <div>
              <p className="text-sm font-semibold text-foreground flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-primary" />
                Sample image datasets
              </p>
              <p className="text-[13px] text-muted-foreground mt-0.5">
                48 RGB images across 3 visual classes (clean_surface, scratch_defect, spot_defect) generated cleanly for CNN training.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => handleLoadSampleVision("classification")}
                disabled={uploading}
                className="text-sm px-3 py-1.5 bg-primary text-white rounded hover:bg-primary/90 disabled:opacity-50"
              >
                Load classification sample
              </button>
              <button
                onClick={() => handleLoadSampleVision("object_detection")}
                disabled={uploading}
                className="text-sm px-3 py-1.5 border border-border bg-muted text-primary rounded hover:bg-muted disabled:opacity-50"
              >
                Load detection sample
              </button>
            </div>
          </div>

          {visionProfile && (
            <div className="bi-card p-4 space-y-4">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-foreground">
                    Image Dataset Loaded ({visionProfile.totalImages} images · {visionProfile.numClasses} classes)
                  </h3>
                  <p className="text-[13px] text-muted-foreground">
                    Avg resolution: {visionProfile.avgWidth}×{visionProfile.avgHeight}px
                  </p>
                </div>
                <button
                  onClick={() => navigateStage("train")}
                  className="text-sm px-3 py-1.5 bg-primary text-white rounded hover:bg-primary/90 flex items-center gap-1.5"
                >
                  Train PyTorch CNN <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="flex flex-wrap gap-2">
                {Object.entries(visionProfile.classCounts || {}).map(([cls, cnt]: any) => (
                  <span key={cls} className="text-[13px] px-2.5 py-1 rounded bg-muted text-primary border border-border font-mono">
                    {cls}: <strong>{cnt}</strong>
                  </span>
                ))}
              </div>

              {Array.isArray(visionProfile.thumbnails) && visionProfile.thumbnails.length > 0 && (
                <div className="grid grid-cols-3 md:grid-cols-6 gap-2.5">
                  {visionProfile.thumbnails.map((t: any, idx: number) => (
                    <div key={idx} className="border border-border rounded p-1.5 bg-muted text-center space-y-1">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={t.thumbnailDataUrl} alt={t.className} className="w-full h-16 object-contain rounded bg-white" />
                      <p className="text-[13px] font-mono text-foreground truncate">{t.className}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        <>

      <section className={`bi-card space-y-4 p-5 sm:p-6 ${dragOver ? "border-primary bg-accent" : ""}`}
        onDragOver={event => { event.preventDefault(); if (!uploading) setDragOver(true); }}
        onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragOver(false); }}
        onDrop={onDrop}>
        <input ref={fileInput} type="file" accept=".csv,.xlsx,.xls,.parquet,.json" className="hidden"
          onChange={event => {
            setPendingUpload(event.target.files?.[0] ?? null);
            event.target.value = "";
          }} />
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="workspace-heading">Upload a dataset</h2>
            <p className="mt-1 text-sm text-muted-foreground">Drag a CSV, Excel, Parquet or JSON file here, or choose one to review.</p>
          </div>
          <Button variant={pendingUpload ? "outline" : "default"} disabled={uploading}
            onClick={() => fileInput.current?.click()}><UploadIcon />Choose file</Button>
        </div>
        {pendingUpload && (
          <UploadReview file={pendingUpload} projectName={project?.name} busy={uploading}
            replacesSource={Boolean(project?.source)}
            onCancel={() => setPendingUpload(null)} onImport={() => handleFile(pendingUpload)} />
        )}
      </section>

      {projectDatasets.length > 0 && (
        <section className="bi-card overflow-hidden" aria-labelledby="project-datasets-heading">
          <h2 id="project-datasets-heading" className="workspace-heading border-b bg-muted px-4 py-3">Project datasets</h2>
          <div role="region" aria-label="Project datasets table" tabIndex={0} className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="border-b text-muted-foreground">
                <tr>
                  <th scope="col" className="px-4 py-2 text-left font-medium">Dataset</th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">Rows</th>
                  <th scope="col" className="px-4 py-2 text-right font-medium">Columns</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {projectDatasets.map(dataset => (
                  <tr key={dataset.id} className="h-11">
                    <th scope="row" className="break-all px-4 py-2 text-left font-medium">{dataset.name}</th>
                    <td className="px-4 py-2 text-right tabular-nums">{dataset.rowCount?.toLocaleString() ?? "—"}</td>
                    <td className="px-4 py-2 text-right tabular-nums">{dataset.colCount?.toLocaleString() ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Multi-Table SQL / DuckDB Cross-DB Federation Join Builder */}
      {(projectDatasets.length >= 1 || connectors.length >= 1) && (
        <div className="bi-card p-4 space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-2">
              <GitMerge className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">Join datasets</h3>
                <p className="text-[13px] text-muted-foreground">Join project datasets with live Postgres, MySQL, SQLite, MongoDB & S3 tables via DuckDB ATTACH.</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {(projectDatasets.length >= 2 || projectDatasets.length + connectors.length >= 2) && (
                <div className="flex rounded border border-border bg-white p-0.5 text-[13px]">
                  <button
                    type="button"
                    onClick={() => setJoinUiMode("visual")}
                    className={`px-2 py-0.5 rounded ${joinUiMode === "visual" ? "bg-primary text-white font-medium" : "text-muted-foreground hover:text-foreground"}`}
                  >
                    Visual builder
                  </button>
                  {projectDatasets.length >= 2 && (
                    <button
                      type="button"
                      onClick={() => setJoinUiMode("classic")}
                      className={`px-2 py-0.5 rounded ${joinUiMode === "classic" ? "bg-primary text-white font-medium" : "text-muted-foreground hover:text-foreground"}`}
                    >
                      Join form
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
                className="text-sm px-2.5 py-1.5 border border-border rounded hover:bg-muted flex items-center gap-1 text-foreground"
              >
                <Plus className="w-3.5 h-3.5" /> Add lookup table
              </button>
            </div>
          </div>

          {(projectDatasets.length >= 2 || (connectors.length >= 1 && projectDatasets.length + connectors.length >= 2)) && joinUiMode === "visual" && currentProjectId && (
            <div className="pt-2 border-t border-border">
              <VisualJoinBuilder
                projectId={currentProjectId}
                datasets={projectDatasets}
                colsMap={colsMap}
                onMaterialized={refreshProjectDetail}
              />
            </div>
          )}

          {projectDatasets.length >= 2 && joinUiMode === "classic" && (
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-6 gap-2.5 items-end pt-2 border-t border-border">
              <div>
                <label htmlFor={`${fieldId}-left-table`} className="text-[13px] text-muted-foreground">Left table</label>
                <select id={`${fieldId}-left-table`} value={activeLeftId} onChange={e => setLeftId(e.target.value)} className="source-field mt-1 text-sm">
                  {projectDatasets.map(d => (
                    <option key={d.id} value={d.id}>{d.name} ({d.rowCount}r)</option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor={`${fieldId}-left-key`} className="text-[13px] text-muted-foreground">Left key</label>
                <select id={`${fieldId}-left-key`} value={activeLeftKey} onChange={e => setLeftKey(e.target.value)} className="w-full text-sm px-2 py-1.5 border border-border rounded mt-0.5 bg-white font-mono">
                  {leftCols.map(c => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              <div>
                <label htmlFor={`${fieldId}-join-type`} className="text-[13px] text-muted-foreground">Join type</label>
                <select id={`${fieldId}-join-type`} value={joinType} onChange={e => setJoinType(e.target.value as any)} className="w-full text-sm px-2 py-1.5 border border-border rounded mt-0.5 bg-white">
                  <option value="inner">INNER</option>
                  <option value="left">LEFT</option>
                  <option value="right">RIGHT</option>
                  <option value="outer">OUTER</option>
                </select>
              </div>
              <div>
                <label htmlFor={`${fieldId}-right-table`} className="text-[13px] text-muted-foreground">Right table</label>
                <select id={`${fieldId}-right-table`} value={activeRightId} onChange={e => setRightId(e.target.value)} className="w-full text-sm px-2 py-1.5 border border-border rounded mt-0.5 bg-white">
                  {projectDatasets.map(d => (
                    <option key={d.id} value={d.id}>{d.name} ({d.rowCount}r)</option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor={`${fieldId}-right-key`} className="text-[13px] text-muted-foreground">Right key</label>
                <select id={`${fieldId}-right-key`} value={activeRightKey} onChange={e => setRightKey(e.target.value)} className="w-full text-sm px-2 py-1.5 border border-border rounded mt-0.5 bg-white font-mono">
                  {rightCols.map(c => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              <button
                onClick={handleJoin}
                disabled={joining}
                className="text-sm px-3 py-1.5 bg-primary text-white rounded hover:bg-primary/90 disabled:opacity-50 h-8 flex items-center justify-center gap-1"
              >
                {joining ? <Loader className="w-3.5 h-3.5 animate-spin" /> : <GitMerge className="w-3.5 h-3.5" />}
                Join tables
              </button>
              <div className="sm:col-span-2 xl:col-span-6">
                <input
                  type="text"
                  value={joinName}
                  onChange={e => setJoinName(e.target.value)}
                  aria-label="Joined dataset name"
                  placeholder="Joined dataset name (optional)"
                  className="source-field text-sm"
                />
              </div>
            </div>
          )}
        </div>
      )}

      {/* Sample datasets */}
      <div className="bi-card p-4 space-y-2">
        <p className="text-sm font-medium text-foreground">Sample datasets</p>
        <div className="flex flex-wrap gap-2">
          <SampleButton
            label="Titanic (classification)"
            disabled={uploading}
            onClick={() => loadSample("titanic", handleFile)}
          />
          <SampleButton
            label="Housing (regression)"
            disabled={uploading}
            onClick={() => loadSample("housing", handleFile)}
          />
          <SampleButton
            label="Customer churn (classification)"
            disabled={uploading}
            onClick={() => loadSample("churn", handleFile)}
          />
        </div>
      </div>
        </>
      )}
    </div>
  );
}

function UploadReview({ file, projectName, busy, replacesSource, onCancel, onImport }: {
  file: File;
  projectName?: string;
  busy: boolean;
  replacesSource: boolean;
  onCancel: () => void;
  onImport: () => void;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-4 border-t pt-4">
      <div className="min-w-0 text-sm">
        <p className="break-words font-medium">{file.name}</p>
        <p className="mt-1 break-words text-muted-foreground">
          {file.size.toLocaleString()} bytes · {projectName}
        </p>
        {replacesSource && <p className="mt-1 text-muted-foreground">This file becomes the active source for the project.</p>}
        {busy && <p role="status" className="mt-1 text-muted-foreground">Uploading {file.name}…</p>}
      </div>
      <div className="flex flex-wrap gap-2">
        <Button variant="ghost" disabled={busy} onClick={onCancel}>Cancel</Button>
        <Button disabled={busy} onClick={onImport}>{busy ? "Uploading…" : "Import file"}</Button>
      </div>
    </div>
  );
}

function SampleButton({ label, onClick, disabled }: { label: string; onClick: () => void; disabled: boolean }) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className="text-sm px-2.5 py-1.5 border border-border rounded hover:bg-muted text-foreground bg-white"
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
