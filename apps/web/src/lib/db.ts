// IndexedDB persistence layer for AutoSage
// Stores: projects, datasets (as Parquet/CSV bytes), trained models (serialized), prediction logs
// Uses a custom wrapper to ensure object stores are created on first open.

import type { Project, SystemLog } from "./types";

// ============================================================
// CUSTOM IDB WRAPPER
// ============================================================

const DB_NAME = "autosage-os";
const DB_VERSION = 1;

const STORE_NAMES = ["projects", "blobs", "models", "logs"] as const;
type StoreName = typeof STORE_NAMES[number];

let cacheNamespace = "anon";

export function normalizeCacheNamespace(userId?: string | null, orgId?: string | null): string {
  const uid = (userId || "").trim();
  if (!uid) return "anon";
  const oid = (orgId || "").trim() || "personal";
  return `user:${uid}:org:${oid}`;
}

export function setCacheNamespace(ns: string): void {
  cacheNamespace = (ns || "").trim() || "anon";
}

export function getCacheNamespace(): string {
  return cacheNamespace;
}

function scopedKey(key: string, ns: string = cacheNamespace): string {
  return `${ns}::${key}`;
}

let dbPromise: Promise<IDBDatabase> | null = null;

function openDB(): Promise<IDBDatabase> {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB not available"));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      for (const name of STORE_NAMES) {
        if (!db.objectStoreNames.contains(name)) {
          db.createObjectStore(name);
        }
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbPromise;
}

async function idbGet<T = any>(store: StoreName, key: string): Promise<T | undefined> {
  try {
    const db = await openDB();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(store, "readonly");
      const req = tx.objectStore(store).get(key);
      req.onsuccess = () => resolve(req.result as T);
      req.onerror = () => reject(req.error);
    });
  } catch (e) {
    console.warn(`idbGet failed (${store}/${key}):`, e);
    return undefined;
  }
}

async function idbSet(store: StoreName, key: string, value: any): Promise<void> {
  try {
    const db = await openDB();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(store, "readwrite");
      tx.objectStore(store).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (e: any) {
    console.error(`idbSet failed (${store}/${key}):`, e?.message || e);
    // Don't swallow — re-throw so callers can handle
    throw e;
  }
}

async function idbDelete(store: StoreName, key: string): Promise<void> {
  try {
    const db = await openDB();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(store, "readwrite");
      tx.objectStore(store).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (e) {
    console.warn(`idbDelete failed (${store}/${key}):`, e);
  }
}

async function idbKeys(store: StoreName): Promise<IDBValidKey[]> {
  try {
    const db = await openDB();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(store, "readonly");
      const req = tx.objectStore(store).getAllKeys();
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  } catch (e) {
    console.warn(`idbKeys failed (${store}):`, e);
    return [];
  }
}

// ============================================================
// PROJECT PERSISTENCE (NAMESPACE-ISOLATED PER USER/ORG)
// ============================================================

export async function saveProject(project: Project, targetNamespace?: string): Promise<void> {
  const ns = targetNamespace || cacheNamespace;
  const key = scopedKey(project.id, ns);
  try {
    await idbSet("projects", key, project);
  } catch (e: any) {
    // IndexedDB might fail if the project is too large (e.g., large training results)
    // Try saving a slimmed-down version without heavy data
    console.warn("saveProject failed, trying slim version:", e?.message || e);
    try {
      const slim = {
        ...project,
        explainability: {},
        trainingRun: project.trainingRun ? {
          ...project.trainingRun,
          models: project.trainingRun.models.map(m => ({
            ...m,
            params: {},
          })),
        } : undefined,
      };
      await idbSet("projects", key, slim);
      console.log("Saved slim project (without explainability/params)");
    } catch (e2: any) {
      console.error("Even slim save failed:", e2?.message || e2);
    }
  }
}

export async function loadProject(id: string, targetNamespace?: string): Promise<Project | undefined> {
  return await idbGet<Project>("projects", scopedKey(id, targetNamespace || cacheNamespace));
}

export async function deleteProject(id: string, targetNamespace?: string): Promise<void> {
  await idbDelete("projects", scopedKey(id, targetNamespace || cacheNamespace));
}

export async function listProjects(targetNamespace?: string): Promise<Project[]> {
  const prefix = `${targetNamespace || cacheNamespace}::`;
  const allKeys = await idbKeys("projects");
  const projects: Project[] = [];
  for (const k of allKeys) {
    const keyStr = k.toString();
    if (!keyStr.startsWith(prefix)) continue;
    const p = await idbGet<Project>("projects", keyStr);
    if (p) projects.push(p);
  }
  return projects.sort((a, b) => b.updatedAt - a.updatedAt);
}

export async function clearNamespaceCache(targetNamespace: string): Promise<void> {
  const prefix = `${targetNamespace}::`;
  for (const store of STORE_NAMES) {
    const keys = await idbKeys(store);
    for (const k of keys) {
      if (k.toString().startsWith(prefix)) {
        await idbDelete(store, k.toString());
      }
    }
  }
}

export async function clearUnscopedLegacyProjects(): Promise<void> {
  for (const store of STORE_NAMES) {
    const keys = await idbKeys(store);
    for (const k of keys) {
      const ks = k.toString();
      if (!ks.includes("::")) {
        await idbDelete(store, ks);
      }
    }
  }
}

// ============================================================
// DATASET BLOB PERSISTENCE
// ============================================================

export async function saveDatasetBlob(key: string, data: Uint8Array | string): Promise<void> {
  await idbSet("blobs", scopedKey(key), data);
}

export async function loadDatasetBlob(key: string): Promise<Uint8Array | string | undefined> {
  return await idbGet<Uint8Array | string>("blobs", scopedKey(key));
}

export async function deleteDatasetBlob(key: string): Promise<void> {
  await idbDelete("blobs", scopedKey(key));
}

// ============================================================
// MODEL ARTIFACT PERSISTENCE
// ============================================================

export async function saveModelArtifact(key: string, artifact: Uint8Array): Promise<void> {
  await idbSet("models", scopedKey(key), artifact);
}

export async function loadModelArtifact(key: string): Promise<Uint8Array | undefined> {
  return await idbGet<Uint8Array>("models", scopedKey(key));
}

export async function deleteModelArtifact(key: string): Promise<void> {
  await idbDelete("models", scopedKey(key));
}

// ============================================================
// SYSTEM LOGS
// ============================================================

let logWriteQueue: Promise<void> = Promise.resolve();

export function appendLog(log: SystemLog): Promise<void> {
  logWriteQueue = logWriteQueue
    .catch(() => {})
    .then(async () => {
      try {
        const key = scopedKey("system_logs");
        const all = (await idbGet<SystemLog[]>("logs", key)) || [];
        all.push(log);
        // cap at last 5000 logs
        const trimmed = all.length > 5000 ? all.slice(all.length - 5000) : all;
        await idbSet("logs", key, trimmed);
      } catch (e) {
        console.warn("Failed to persist log:", e);
      }
    });
  return logWriteQueue;
}

export async function readLogs(): Promise<SystemLog[]> {
  return (await idbGet<SystemLog[]>("logs", scopedKey("system_logs"))) || [];
}

export async function clearLogs(): Promise<void> {
  await idbDelete("logs", scopedKey("system_logs"));
}
