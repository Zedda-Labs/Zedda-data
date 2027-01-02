"use client";

import { useCallback, useEffect, useState } from "react";
import * as api from "@/lib/api";
import type { DataSource, Deployment, OnlineFeatureViewRecord } from "@/lib/types";
import { DatabaseZap, Loader2, RefreshCw, Search, Trash2, Link2, CheckCircle2, Cpu } from "lucide-react";
import { toast } from "sonner";

interface FeatureStoreCardProps {
  projectId: string;
  datasets: DataSource[];
  activeDeployment?: Deployment;
  onDeploymentBound: () => Promise<void>;
}

/**
 * Online Feature Store manager (Phase C): syncs entity feature vectors into Redis Hashes
 * (or local TTL fallback) for sub-5ms online inference hydration by `entity_id`.
 */
export function FeatureStoreCard({
  projectId,
  datasets,
  activeDeployment,
  onDeploymentBound,
}: FeatureStoreCardProps) {
  const [views, setViews] = useState<OnlineFeatureViewRecord[]>([]);
  const [health, setHealth] = useState<{ backend: string; connected: boolean; memory_entities: number } | null>(null);
  const [name, setName] = useState("customer_features_v1");
  const [datasetId, setDatasetId] = useState(datasets[0]?.id || "");
  const [cols, setCols] = useState<string[]>([]);
  const [entityKey, setEntityKey] = useState("");
  const [ttlSeconds, setTtlSeconds] = useState(86400);
  const [busySync, setBusySync] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);

  const [lookupViewId, setLookupViewId] = useState("");
  const [lookupEntityId, setLookupEntityId] = useState("");
  const [lookupResult, setLookupResult] = useState<any>(null);
  const [busyLookup, setBusyLookup] = useState(false);

  const activeDsId = datasetId && datasets.some(d => d.id === datasetId) ? datasetId : (datasets[0]?.id || "");

  const loadViews = useCallback(() => {
    api.listFeatureViews(projectId)
      .then(res => {
        setViews(res.featureViews || []);
        setHealth(res.health || null);
        if (res.featureViews?.length) {
          setLookupViewId(prev => prev || res.featureViews[0].id);
        }
      })
      .catch(() => {});
  }, [projectId]);

  useEffect(() => {
    loadViews();
  }, [loadViews]);

  useEffect(() => {
    if (!activeDsId) return;
    let active = true;
    api.getDatasetPreview(activeDsId, 3)
      .then(prev => {
        if (!active) return;
        const c = prev.columns || [];
        setCols(c);
        setEntityKey(prevKey => {
          if (c.length === 0) return "";
          if (prevKey && c.includes(prevKey)) return prevKey;
          return c.find((col: string) => col.toLowerCase().includes("id")) || c[0];
        });
      })
      .catch(() => {});
    return () => { active = false; };
  }, [activeDsId]);

  const handleSyncNew = async () => {
    if (!activeDsId || !entityKey) {
      toast.error("Select a dataset and entity_key column");
      return;
    }
    setBusySync(true);
    try {
      const res = await api.createFeatureView(projectId, {
        name: name.trim() || "feature_view",
        dataset_id: activeDsId,
        entity_key: entityKey,
        ttl_seconds: ttlSeconds,
      });
      toast.success(
        `Synced ${res.sync.synced_rows} entities in ${res.sync.sync_latency_ms}ms (${res.sync.backend})`
      );
      setLookupViewId(res.featureView.id);
      loadViews();
    } catch (e: any) {
      toast.error(e?.message || "Failed to sync feature view");
    } finally {
      setBusySync(false);
    }
  };

  const handleResync = async (viewId: string) => {
    setBusyId(viewId);
    try {
      const res = await api.syncFeatureView(viewId);
      toast.success(`Refreshed ${res.sync.synced_rows} rows in ${res.sync.sync_latency_ms}ms`);
      loadViews();
    } catch (e: any) {
      toast.error(e?.message || "Resync failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleBind = async (fv: OnlineFeatureViewRecord) => {
    if (!activeDeployment) {
      toast.error("Deploy a model first before binding a feature view");
      return;
    }
    setBusyId(fv.id);
    try {
      await api.bindDeploymentFeatureView(activeDeployment.id, {
        feature_view_id: fv.id,
        entity_key_column: fv.entityKey,
      });
      await onDeploymentBound();
      toast.success(`Bound '${fv.name}' to ${activeDeployment.version} (predict with entity_id)`);
    } catch (e: any) {
      toast.error(e?.message || "Bind failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (viewId: string) => {
    setBusyId(viewId);
    try {
      await api.deleteFeatureView(viewId);
      toast.success("Feature view purged");
      loadViews();
    } catch (e: any) {
      toast.error(e?.message || "Delete failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleLookup = async () => {
    const vid = lookupViewId || views[0]?.id;
    if (!vid || !lookupEntityId.trim()) {
      toast.error("Select a Feature View and enter an entity_id");
      return;
    }
    setBusyLookup(true);
    try {
      const res = await api.lookupEntityFeatures(vid, lookupEntityId.trim());
      setLookupResult(res);
    } catch (e: any) {
      toast.error(e?.message || "Lookup failed");
    } finally {
      setBusyLookup(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="bi-card p-4 space-y-3">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-2">
            <DatabaseZap className="w-4 h-4 text-emerald-600" />
            <div>
              <h3 className="text-xs font-semibold text-foreground">Sub-5ms Online Feature Store (Redis Hash Cache)</h3>
              <p className="text-[11px] text-muted-foreground">
                Materialize joined/dataset entity vectors into Redis so `POST /predict` hydrates missing features by `entity_id`.
              </p>
            </div>
          </div>
          {health && (
            <span
              className={`text-[10px] px-2 py-0.5 rounded font-mono flex items-center gap-1 ${
                health.connected
                  ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                  : "bg-amber-50 text-amber-800 border border-amber-200"
              }`}
            >
              <Cpu className="w-3 h-3" />
              {health.connected ? "backend: redis" : "backend: memory_fallback (local dev)"}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-2 items-end">
          <div>
            <label className="text-[10px] text-muted-foreground uppercase">View Name</label>
            <input
              value={name}
              onChange={e => setName(e.target.value)}
              className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white font-mono"
            />
          </div>
          <div>
            <label className="text-[10px] text-muted-foreground uppercase">Source Dataset</label>
            <select
              value={activeDsId}
              onChange={e => setDatasetId(e.target.value)}
              className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white"
            >
              {datasets.map(d => (
                <option key={d.id} value={d.id}>{d.name} ({d.rowCount}r)</option>
              ))}
            </select>
          </div>
          <div>
            <label className="text-[10px] text-muted-foreground uppercase">Entity Key Column</label>
            <select
              value={entityKey}
              onChange={e => setEntityKey(e.target.value)}
              className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white font-mono"
            >
              {cols.map(c => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
          <div>
            <label className="text-[10px] text-muted-foreground uppercase">TTL (seconds)</label>
            <input
              type="number"
              min={60}
              max={2592000}
              value={ttlSeconds}
              onChange={e => setTtlSeconds(parseInt(e.target.value, 10) || 86400)}
              className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white font-mono"
            />
          </div>
          <button
            type="button"
            onClick={handleSyncNew}
            disabled={busySync || !activeDsId || !entityKey}
            className="text-xs px-3 py-1.5 bg-emerald-700 text-white rounded hover:bg-emerald-800 disabled:opacity-50 flex items-center justify-center gap-1.5 h-[32px]"
          >
            {busySync ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <DatabaseZap className="w-3.5 h-3.5" />}
            Sync to Cache
          </button>
        </div>

        {views.length > 0 && (
          <div className="divide-y divide-border border border-border rounded">
            {views.map(fv => {
              const isBound = activeDeployment?.featureViewId === fv.id;
              return (
                <div key={fv.id} className="px-3 py-2 text-xs flex flex-wrap items-center gap-2">
                  <span className="font-mono font-semibold text-foreground">{fv.name}</span>
                  <span className="text-[10px] px-1.5 py-0.5 bg-muted rounded font-mono text-foreground">
                    key: {fv.entityKey}
                  </span>
                  <span className="text-[10px] text-muted-foreground">
                    {fv.rowCount} entities · {fv.featureColumns.length} cols · sync {fv.lastSyncMs}ms ({fv.backendMode})
                  </span>
                  <div className="ml-auto flex items-center gap-1.5">
                    {activeDeployment && (
                      <button
                        type="button"
                        onClick={() => handleBind(fv)}
                        disabled={busyId === fv.id || isBound}
                        className={`text-[11px] px-2 py-0.5 rounded border flex items-center gap-1 ${
                          isBound
                            ? "bg-emerald-50 border-emerald-300 text-emerald-700"
                            : "border-primary/40 text-primary hover:bg-accent"
                        }`}
                      >
                        {isBound ? <CheckCircle2 className="w-3 h-3" /> : <Link2 className="w-3 h-3" />}
                        {isBound ? `Bound to ${activeDeployment.version}` : `Bind to ${activeDeployment.version}`}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => handleResync(fv.id)}
                      disabled={busyId === fv.id}
                      className="text-[11px] px-2 py-0.5 border border-border rounded hover:bg-muted flex items-center gap-1"
                    >
                      <RefreshCw className="w-3 h-3" /> Re-sync
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDelete(fv.id)}
                      disabled={busyId === fv.id}
                      className="text-muted-foreground hover:text-red-600 p-1"
                      aria-label="Delete feature view"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {views.length > 0 && (
        <div className="bi-card p-4 space-y-2">
          <p className="text-[11px] font-semibold text-foreground">Verify Point Lookup Latency</p>
          <div className="flex flex-wrap gap-2">
            <select
              value={lookupViewId || views[0]?.id || ""}
              onChange={e => setLookupViewId(e.target.value)}
              className="text-xs px-2 py-1.5 border border-border rounded bg-white"
            >
              {views.map(v => (
                <option key={v.id} value={v.id}>{v.name} ({v.entityKey})</option>
              ))}
            </select>
            <input
              value={lookupEntityId}
              onChange={e => setLookupEntityId(e.target.value)}
              placeholder="Enter entity_id value (e.g. 1)"
              className="text-xs px-2.5 py-1.5 border border-border rounded font-mono flex-1 min-w-[160px]"
            />
            <button
              type="button"
              onClick={handleLookup}
              disabled={busyLookup}
              className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 disabled:opacity-50 flex items-center gap-1"
            >
              <Search className="w-3.5 h-3.5" /> {busyLookup ? "Looking up…" : "Lookup Entity"}
            </button>
          </div>
          {lookupResult && (
            <pre className="text-[11px] font-mono bg-muted border border-border p-2.5 rounded overflow-x-auto">
              {JSON.stringify(lookupResult, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
