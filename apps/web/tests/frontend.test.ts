import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  getApiBase,
  getAuthToken,
  getPublicApiOrigin,
  listProjects,
  parseApiErrorDetail,
  refreshAccessToken,
  setAuthToken,
} from "../src/lib/api";
import { generatePipelineSdkCode } from "../src/lib/pipelineCodegen";
import { copyToClipboard } from "../src/lib/utils";

function makeStorage() {
  const store = new Map<string, string>();
  return {
    getItem(k: string) {
      return store.has(k) ? store.get(k)! : null;
    },
    setItem(k: string, v: string) {
      store.set(k, String(v));
    },
    removeItem(k: string) {
      store.delete(k);
    },
    clear() {
      store.clear();
    },
  };
}

function setupMockWindow(port = "3000", origin = "http://localhost:3000") {
  const events: Array<{ type: string; detail?: unknown }> = [];
  const localStorage = makeStorage();
  const win: Record<string, any> = {
    location: { port, origin },
    localStorage,
    dispatchEvent(evt: { type: string; detail?: unknown }) {
      events.push({ type: evt.type, detail: evt.detail });
      return true;
    },
  };
  (globalThis as any).window = win;
  (globalThis as any).CustomEvent = class MockCustomEvent {
    type: string;
    detail: unknown;
    constructor(type: string, init?: { detail?: unknown }) {
      this.type = type;
      this.detail = init?.detail;
    }
  };
  (globalThis as any).document = {
    querySelector() {
      return null;
    },
  };
  return { win, events, localStorage };
}

function teardownMockGlobals(prevFetch?: typeof globalThis.fetch) {
  delete (globalThis as any).window;
  delete (globalThis as any).document;
  delete (globalThis as any).CustomEvent;
  if (prevFetch) {
    globalThis.fetch = prevFetch;
  }
}

test("FE-08: runtime API origin resolves window override, meta tag, and origin without localhost leak", () => {
  const { win } = setupMockWindow("8443", "https://studio.example.com");
  try {
    delete process.env.NEXT_PUBLIC_EMBEDDED_UI;
    delete process.env.NEXT_PUBLIC_API_URL;
    assert.equal(getApiBase(), "");
    assert.equal(getPublicApiOrigin(), "https://studio.example.com");

    win.__AUTOSAGE_API_URL__ = "https://api.example.com/";
    assert.equal(getApiBase(), "https://api.example.com");
    assert.equal(getPublicApiOrigin(), "https://api.example.com");

    delete win.__AUTOSAGE_API_URL__;
    (globalThis as any).document = {
      querySelector(sel: string) {
        if (sel === 'meta[name="autosage-api-url"]') {
          return { getAttribute: () => "https://meta-api.example.com/" };
        }
        return null;
      },
    };
    assert.equal(getPublicApiOrigin(), "https://meta-api.example.com");
  } finally {
    teardownMockGlobals();
  }
});

test("FE-04: parseApiErrorDetail handles string, FastAPI validation array, and quota event", () => {
  const { events } = setupMockWindow();
  try {
    assert.equal(parseApiErrorDetail(400, "Bad Request", { detail: "Invalid dataset" }), "Invalid dataset");
    assert.equal(
      parseApiErrorDetail(422, "Unprocessable", {
        detail: [
          { loc: ["body", "target_column"], msg: "Field required" },
          { loc: ["query", "limit"], msg: "Input should be greater than 0" },
        ],
      }),
      "target_column: Field required; limit: Input should be greater than 0"
    );
    const quotaMsg = parseApiErrorDetail(429, "Too Many Requests", {
      detail: { error: "quota_exceeded", message: "Monthly quota exceeded" },
    });
    assert.equal(quotaMsg, "Monthly quota exceeded");
    assert.equal(events.length, 1);
    assert.equal(events[0].type, "autosage:quota-exceeded");
  } finally {
    teardownMockGlobals();
  }
});

test("FE-04: fetchWithAuth sends credentials=include, deduplicates 401 refresh, and emits auth-expired on failure", async () => {
  const { events } = setupMockWindow();
  const prevFetch = globalThis.fetch;
  try {
    setAuthToken("expired-token");
    let refreshCalls = 0;
    let projectCalls = 0;
    const seenCredentials: Array<string | undefined> = [];

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      seenCredentials.push(init?.credentials);
      if (url.endsWith("/api/v1/auth/refresh")) {
        refreshCalls += 1;
        await new Promise(r => setTimeout(r, 15));
        return new Response(JSON.stringify({ access_token: "fresh-token" }), { status: 200 });
      }
      if (url.endsWith("/api/v1/projects")) {
        projectCalls += 1;
        const auth = new Headers(init?.headers).get("Authorization");
        if (auth === "Bearer fresh-token") {
          return new Response(JSON.stringify([{ id: "p1", name: "Alpha" }]), { status: 200 });
        }
        return new Response(JSON.stringify({ detail: "Expired" }), { status: 401 });
      }
      throw new Error(`Unexpected URL ${url}`);
    }) as typeof globalThis.fetch;

    const [p1, p2] = await Promise.all([listProjects(), listProjects()]);
    assert.equal(p1.length, 1);
    assert.equal(p2.length, 1);
    assert.equal(getAuthToken(), "fresh-token");
    assert.equal(refreshCalls, 1);
    assert.equal(projectCalls, 4);
    assert.ok(seenCredentials.every(c => c === "include"));

    // Now simulate failed refresh -> emits autosage:auth-expired and clears token
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/v1/auth/refresh")) {
        return new Response(JSON.stringify({ detail: "Revoked" }), { status: 401 });
      }
      return new Response(JSON.stringify({ detail: "Unauthorized" }), { status: 401 });
    }) as typeof globalThis.fetch;

    await assert.rejects(() => listProjects(), /Unauthorized/);
    assert.equal(getAuthToken(), null);
    assert.ok(events.some(e => e.type === "autosage:auth-expired"));

    // Concurrent direct refreshAccessToken() stays deduplicated
    let directRefreshCount = 0;
    globalThis.fetch = (async () => {
      directRefreshCount += 1;
      await new Promise(r => setTimeout(r, 10));
      return new Response(JSON.stringify({ access_token: "tok-2" }), { status: 200 });
    }) as typeof globalThis.fetch;
    const [r1, r2] = await Promise.all([refreshAccessToken(), refreshAccessToken()]);
    assert.equal(r1, "tok-2");
    assert.equal(r2, "tok-2");
    assert.equal(directRefreshCount, 1);
  } finally {
    teardownMockGlobals(prevFetch);
  }
});

test("FE-08 & FE-06: pipelineCodegen uses dynamic origin and copyToClipboard handles denied clipboard safely", async () => {
  const { win } = setupMockWindow("443", "https://ml.acme.io");
  const prevNav = (globalThis as any).navigator;
  try {
    win.__AUTOSAGE_API_URL__ = "https://engine.acme.io";
    const code = generatePipelineSdkCode({
      id: "proj_1",
      name: "Acme Churn",
      description: "",
      currentStage: "train",
      deployments: [],
      featureSteps: [],
    } as any);
    assert.ok(code.includes("https://engine.acme.io"));
    assert.ok(!code.includes("localhost:8000"));

    // Missing clipboard does not throw unhandled rejection
    Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true });
    const okMissing = await copyToClipboard("abc");
    assert.equal(okMissing, false);
  } finally {
    if (prevNav !== undefined) {
      Object.defineProperty(globalThis, "navigator", { value: prevNav, configurable: true });
    }
    teardownMockGlobals();
  }
});

test("FE-05 & FE-08 static invariants: LowCodeEditor offline fallback and font-free layout", () => {
  const webRoot = fs.existsSync(path.join(process.cwd(), "src", "app", "layout.tsx"))
    ? process.cwd()
    : path.resolve(__dirname, "../..");
  const layoutSrc = fs.readFileSync(path.join(webRoot, "src", "app", "layout.tsx"), "utf8");
  const editorSrc = fs.readFileSync(path.join(webRoot, "src", "components", "workspace", "LowCodeEditor.tsx"), "utf8");
  const profileSrc = fs.readFileSync(path.join(webRoot, "src", "components", "workspace", "stages", "ProfileStage.tsx"), "utf8");

  assert.equal(layoutSrc.includes("next/font/google"), false);
  assert.ok(editorSrc.includes("NEXT_PUBLIC_MONACO_VS_PATH"));
  assert.ok(editorSrc.includes("<textarea"));
  assert.equal(profileSrc.includes("AutoRunProfile"), false);
});
