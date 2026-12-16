"use client";

import dynamic from "next/dynamic";

const MonacoEditor = dynamic(() => import("@monaco-editor/react"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full min-h-[140px] rounded border border-stone-200 bg-stone-900/95 text-stone-400 text-xs font-mono p-3 flex items-center">
      Loading Low-Code Editor…
    </div>
  ),
});

interface LowCodeEditorProps {
  value: string;
  onChange?: (val: string) => void;
  language?: "sql" | "json" | "python";
  height?: number | string;
  readOnly?: boolean;
  theme?: "vs-dark" | "vs";
}

/**
 * SSR-safe VS Code Monaco Editor wrapper for safe SQL expressions,
 * bounded model hyperparameter configs, and Python SDK @pipeline harnesses.
 */
export function LowCodeEditor({
  value,
  onChange,
  language = "sql",
  height = 180,
  readOnly = false,
  theme = "vs-dark",
}: LowCodeEditorProps) {
  return (
    <div className="border border-stone-300 rounded-md overflow-hidden">
      <MonacoEditor
        height={height}
        language={language}
        theme={theme}
        value={value}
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
