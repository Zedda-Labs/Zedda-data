"use client";

import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";

const MonacoEditor = dynamic(
  () =>
    import("@monaco-editor/react").then(mod => {
      const customVsPath = (process.env.NEXT_PUBLIC_MONACO_VS_PATH || "").trim();
      if (customVsPath && mod.loader) {
        mod.loader.config({ paths: { vs: customVsPath } });
      }
      return mod.default;
    }),
  {
    ssr: false,
    loading: () => (
      <div className="w-full h-full min-h-[140px] rounded border border-stone-200 bg-stone-900/95 text-stone-400 text-xs font-mono p-3 flex items-center">
        Loading Low-Code Editor…
      </div>
    ),
  }
);

interface LowCodeEditorProps {
  value: string;
  onChange?: (val: string) => void;
  language?: "sql" | "json" | "python";
  height?: number | string;
  readOnly?: boolean;
  theme?: "vs-dark" | "vs";
}

/**
 * Offline-resilient VS Code Monaco Editor wrapper for safe SQL expressions,
 * bounded model hyperparameter configs, and Python SDK @pipeline harnesses.
 * Falls back gracefully to an accessible monospace textarea if CDN/self-hosted Monaco assets cannot load.
 */
export function LowCodeEditor({
  value,
  onChange,
  language = "sql",
  height = 180,
  readOnly = false,
  theme = "vs-dark",
}: LowCodeEditorProps) {
  const isOfflineConfigured =
    process.env.NEXT_PUBLIC_MONACO_OFFLINE === "1" ||
    (typeof navigator !== "undefined" && navigator.onLine === false);
  const [useFallback, setUseFallback] = useState<boolean>(isOfflineConfigured);
  const mountedRef = useRef(false);

  useEffect(() => {
    if (useFallback) return;
    mountedRef.current = false;
    const hasCustomPath = Boolean((process.env.NEXT_PUBLIC_MONACO_VS_PATH || "").trim());
    const timeoutMs = hasCustomPath ? 4000 : 3500;
    const timer = setTimeout(() => {
      if (!mountedRef.current) {
        setUseFallback(true);
      }
    }, timeoutMs);
    return () => clearTimeout(timer);
  }, [useFallback]);

  const heightStyle = typeof height === "number" ? `${height}px` : height;

  if (useFallback) {
    return (
      <div className="border border-stone-300 rounded-md overflow-hidden">
        <textarea
          aria-label={`Low-code ${language} editor`}
          value={value}
          readOnly={readOnly}
          spellCheck={false}
          onChange={e => {
            if (!readOnly && onChange) onChange(e.target.value);
          }}
          style={{ height: heightStyle }}
          className={`w-full font-mono text-xs p-3 resize-y focus:outline-none ${
            theme === "vs-dark"
              ? "bg-stone-900 text-stone-100"
              : "bg-white text-stone-900"
          }`}
        />
      </div>
    );
  }

  return (
    <div className="border border-stone-300 rounded-md overflow-hidden">
      <MonacoEditor
        height={height}
        language={language}
        theme={theme}
        value={value}
        onMount={() => {
          mountedRef.current = true;
        }}
        onChange={v => {
          if (onChange && v !== undefined) onChange(v);
        }}
        options={{
          readOnly,
          minimap: { enabled: false },
          fontSize: 12,
          lineNumbersMinChars: 3,
          scrollBeyondLastLine: false,
          wordWrap: "on",
          tabSize: 2,
          automaticLayout: true,
          padding: { top: 8, bottom: 8 },
        }}
      />
    </div>
  );
}
