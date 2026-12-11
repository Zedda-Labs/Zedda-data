"use client";

import { useState, useRef, useCallback } from "react";
import { useAutoSage } from "@/lib/store";
import { getSampleCsv } from "@/lib/samples";
import { Upload as UploadIcon, FileSpreadsheet as FileSpreadsheetIcon, FileJson as FileJsonIcon, FileText as FileTextIcon, Database as DatabaseIcon, Loader2 as Loader } from "lucide-react";
import { toast } from "sonner";

const SUPPORTED_FORMATS = [
  { ext: "csv", icon: FileTextIcon, label: "CSV", desc: "Comma-separated values" },
  { ext: "xlsx", icon: FileSpreadsheetIcon, label: "Excel", desc: "XLSX / XLS" },
  { ext: "parquet", icon: DatabaseIcon, label: "Parquet", desc: "Columnar format" },
  { ext: "json", icon: FileJsonIcon, label: "JSON", desc: "Structured records" },
];

export function SourceStage() {
  const { uploadDataset, currentProjectId } = useAutoSage();
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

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

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  return (
    <div className="max-w-3xl mx-auto py-8 space-y-6">
      <div>
        <h2 className="text-lg font-semibold">Connect your data source</h2>
        <p className="text-sm text-stone-500 mt-1">
          Upload a CSV, Excel, Parquet, or JSON dataset to start profiling and AutoML.
        </p>
      </div>

      {/* Dropzone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        onClick={() => !uploading && fileInput.current?.click()}
        className={`border-2 border-dashed rounded-lg p-12 text-center cursor-pointer transition ${
          dragOver ? "border-stone-900 bg-stone-50" : "border-stone-300 hover:border-stone-400"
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
            <Loader className="w-8 h-8 mx-auto text-stone-400 animate-spin" />
            <p className="text-sm text-stone-600">Loading into Python runtime…</p>
            <p className="text-[11px] text-stone-400">Large files may take a moment</p>
          </div>
        ) : (
          <div className="space-y-2">
            <UploadIcon className="w-8 h-8 mx-auto text-stone-400" />
            <p className="text-sm text-stone-700">
              <span className="font-medium">Click to upload</span> or drag & drop
            </p>
            <p className="text-[11px] text-stone-400">CSV, Excel, Parquet, or JSON · up to ~50MB recommended</p>
          </div>
        )}
      </div>

      {/* Supported formats */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
        {SUPPORTED_FORMATS.map(f => {
          const Icon = f.icon;
          return (
            <div key={f.ext} className="border border-stone-200 rounded-md p-3 text-center">
              <Icon className="w-4 h-4 mx-auto text-stone-500 mb-1.5" />
              <p className="text-xs font-medium">{f.label}</p>
              <p className="text-[10px] text-stone-400">{f.desc}</p>
            </div>
          );
        })}
      </div>

      {/* Sample datasets */}
      <div className="border border-stone-200 rounded-md p-4 space-y-2">
        <p className="text-xs font-medium text-stone-700">Don&apos;t have a dataset handy? Try a built-in sample:</p>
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
    </div>
  );
}

function SampleButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="text-xs px-2.5 py-1.5 border border-stone-300 rounded hover:bg-stone-100 text-stone-700"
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
