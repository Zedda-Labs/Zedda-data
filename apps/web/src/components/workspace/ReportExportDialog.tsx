"use client";

import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Download, Eye } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import type { BIQuery } from "@/lib/bi-widget-query";
import {
  collectReport, downloadFile, exportData,
  type ExportReport, type Orientation, type PaperSize, type ReportFormat,
} from "@/lib/report-export";
import { exportPaper, layoutPaper, paintSheet } from "@/lib/report-paper";
import type { BIReportPage, DatasetProfile } from "@/lib/types";

const control = "mt-1 block h-9 w-full rounded-md border border-input bg-card px-2 text-sm";

export function ReportExportDialog({
  name, datasetId, profile, pages, pageId, color, filters,
}: {
  name: string;
  datasetId: string;
  profile?: DatasetProfile;
  pages: BIReportPage[];
  pageId: string;
  color: string;
  filters: BIQuery["filters"];
}) {
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button type="button" size="sm" variant="outline" disabled={!pages.some(page => page.widgets.length)}>
          <Download />Export
        </Button>
      </DialogTrigger>
      {open && <ExportOptions {...{ name, datasetId, profile, pages, pageId, color, filters }} />}
    </Dialog>
  );
}

function ExportOptions({
  name, datasetId, profile, pages, pageId, color, filters,
}: Parameters<typeof ReportExportDialog>[0]) {
  const [format, setFormat] = useState<ReportFormat>("pdf");
  const [scope, setScope] = useState<"current" | "all">("current");
  const [paper, setPaper] = useState<PaperSize>("a4");
  const [orientation, setOrientation] = useState<Orientation>("landscape");
  const [filtered, setFiltered] = useState(true);
  const [excluded, setExcluded] = useState(new Set<string>());
  const [progress, setProgress] = useState<{ message: string; fraction: number }>();
  const [feedback, setFeedback] = useState<{ kind: "ok" | "error"; text: string }>();
  const [previewIndex, setPreviewIndex] = useState(0);
  const [preview, setPreview] = useState<{ key: string; src?: string; count: number; report: ExportReport }>();
  const operation = useRef<AbortController | null>(null);
  const cache = useRef<{ key: string; report: ExportReport } | null>(null);

  useEffect(() => () => operation.current?.abort(), []);

  const raster = format === "pdf" || format === "png";
  const candidates = scope === "all" ? pages : pages.filter(page => page.id === pageId);
  const visualKey = (page: BIReportPage, id: string) => JSON.stringify([page.id, id]);
  const selected = candidates.map(page => ({
    ...page, widgets: page.widgets.filter(widget => !excluded.has(visualKey(page, widget.id))),
  }));
  const count = selected.reduce((sum, page) => sum + page.widgets.length, 0);
  const activeFilters = filtered ? filters : [];
  const dataKey = JSON.stringify([name, color, datasetId, selected, activeFilters]);
  const key = JSON.stringify([dataKey, format, paper, orientation]);
  const visiblePreview = preview?.key === key ? preview : undefined;
  const busy = Boolean(progress);

  function showPreview(report: ExportReport, index: number) {
    if (raster) {
      const layout = layoutPaper(report, paper, orientation);
      const canvas = paintSheet(report, layout, index, 1);
      setPreview({ key, src: canvas.toDataURL("image/png"), count: layout.sheets.length, report });
      canvas.width = 0;
    } else {
      setPreview({ key, count, report });
    }
    setPreviewIndex(index);
  }

  async function run(action: "preview" | "download") {
    if (operation.current || !count) return;
    const controller = new AbortController();
    operation.current = controller;
    const { signal } = controller;
    setFeedback(undefined);
    setProgress({ message: "Preparing export", fraction: 0 });
    try {
      let report = cache.current?.key === dataKey ? cache.current.report : undefined;
      if (!report) {
        report = await collectReport(name, color, datasetId, profile, selected, activeFilters, signal,
          (message, done, total) => setProgress({ message, fraction: done / total * 0.6 }));
        cache.current = { key: dataKey, report };
      }
      signal.throwIfAborted();
      if (action === "preview") {
        showPreview(report, 0);
        return;
      }
      const reportProgress = (message: string, done: number, total: number) =>
        setProgress({ message, fraction: 0.6 + (done / total || 0) * 0.4 });
      const result = raster
        ? await exportPaper(report, layoutPaper(report, paper, orientation), format, paper, orientation, signal, reportProgress)
        : await exportData(report, format, signal, reportProgress);
      signal.throwIfAborted();
      downloadFile(result.blob, result.name);
      setFeedback({ kind: "ok", text: `Download started · ${result.name}` });
    } catch (error) {
      setFeedback(signal.aborted
        ? { kind: "ok", text: "Export canceled." }
        : { kind: "error", text: error instanceof Error ? error.message : "Could not export this report." });
    } finally {
      operation.current = null;
      setProgress(undefined);
    }
  }

  const previewVisual = visiblePreview?.report.pages[0]?.visuals[0];

  return (
    <DialogContent className="flex max-h-[calc(100dvh-1.5rem)] flex-col gap-0 overflow-hidden p-0 sm:max-w-4xl"
      showCloseButton={!busy} onEscapeKeyDown={event => { if (busy) event.preventDefault(); }}
      onPointerDownOutside={event => { if (busy) event.preventDefault(); }}>
      <DialogHeader className="shrink-0 border-b px-4 py-4 pr-12 sm:px-6">
        <DialogTitle>Export report</DialogTitle>
        <DialogDescription className="truncate">{name}</DialogDescription>
      </DialogHeader>
      <div className="min-h-0 overflow-y-auto">
        <div className="grid min-w-0 md:grid-cols-[17rem_minmax(0,1fr)]">
          <fieldset disabled={busy} className="min-w-0 space-y-3 border-b p-4 text-sm md:border-r md:border-b-0">
            <label className="block font-medium">Format
              <select aria-label="Format" className={control} value={format} onChange={event => setFormat(event.target.value as ReportFormat)}>
                <option value="pdf">PDF report</option>
                <option value="xlsx">Excel workbook (.xlsx)</option>
                <option value="csv">CSV data</option>
                <option value="png">High-resolution PNG</option>
              </select>
            </label>
            <label className="block font-medium">Pages
              <select aria-label="Pages" className={control} value={scope} onChange={event => setScope(event.target.value as typeof scope)}>
                <option value="current">Current page</option>
                <option value="all">All pages</option>
              </select>
            </label>
            {raster && (
              <div className="grid grid-cols-2 gap-2">
                <label className="font-medium">Paper size
                  <select aria-label="Paper size" className={control} value={paper} onChange={event => setPaper(event.target.value as PaperSize)}>
                    <option value="a4">A4</option><option value="letter">Letter</option>
                  </select>
                </label>
                <label className="font-medium">Orientation
                  <select aria-label="Orientation" className={control} value={orientation} onChange={event => setOrientation(event.target.value as Orientation)}>
                    <option value="landscape">Landscape</option><option value="portrait">Portrait</option>
                  </select>
                </label>
              </div>
            )}
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={filtered} onChange={event => setFiltered(event.target.checked)} />
              Apply report filters{filters.length > 0 && ` (${filters.length})`}
            </label>
            <details className="rounded-md border bg-card">
              <summary className="cursor-pointer p-2.5 font-medium">Visuals ({count} selected)</summary>
              <div className="max-h-44 space-y-2 overflow-y-auto border-t p-2.5">
                {candidates.filter(page => page.widgets.length).map(page => (
                  <div key={page.id} className="space-y-1">
                    <p className="truncate text-xs font-semibold text-muted-foreground">{page.name}</p>
                    {page.widgets.map(widget => {
                      const id = visualKey(page, widget.id);
                      return (
                        <label key={id} className="flex items-center gap-2">
                          <input type="checkbox" checked={!excluded.has(id)} onChange={event => {
                            const checked = event.target.checked;
                            setExcluded(previous => {
                              const next = new Set(previous);
                              if (checked) next.delete(id); else next.add(id);
                              return next;
                            });
                          }} />
                          <span className="min-w-0 break-words">{widget.title || "Untitled visual"}</span>
                        </label>
                      );
                    })}
                  </div>
                ))}
                {!candidates.some(page => page.widgets.length) && <p className="text-muted-foreground">No visuals on this page.</p>}
              </div>
            </details>
            <p className="text-xs text-muted-foreground">
              {raster ? "Charts fit the selected paper. Long tables continue on the next sheet." :
                format === "xlsx" ? "One worksheet per visual, with data and filters recorded." : "One CSV per visual. Multiple files download together as a ZIP."}
            </p>
          </fieldset>
          <div className="flex min-h-36 min-w-0 flex-col gap-2 bg-muted/40 p-3 sm:p-4">
            {visiblePreview?.src ? (
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-1 text-xs">
                  <Button type="button" size="icon" variant="outline" className="size-8" disabled={busy || previewIndex === 0}
                    aria-label="Previous export sheet" onClick={() => showPreview(visiblePreview.report, previewIndex - 1)}><ChevronLeft /></Button>
                  <span>Sheet {previewIndex + 1} of {visiblePreview.count}</span>
                  <Button type="button" size="icon" variant="outline" className="size-8" disabled={busy || previewIndex + 1 >= visiblePreview.count}
                    aria-label="Next export sheet" onClick={() => showPreview(visiblePreview.report, previewIndex + 1)}><ChevronRight /></Button>
                </div>
                {/* eslint-disable-next-line @next/next/no-img-element -- The preview is an in-memory export. */}
                <img src={visiblePreview.src} alt={`Export sheet ${previewIndex + 1} of ${visiblePreview.count}`} className="mx-auto max-h-[52vh] max-w-full border bg-white object-contain shadow-sm" />
              </div>
            ) : previewVisual ? (
              <div className="min-w-0 space-y-2">
                <h3 className="text-sm font-semibold">{previewVisual.widget.title}</h3>
                <p className="text-xs text-muted-foreground">First {Math.min(8, previewVisual.result.rows.length)} of {previewVisual.result.rows.length} result rows · {visiblePreview?.count} visuals</p>
                <div className="overflow-auto rounded-md border bg-card">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-muted"><tr>{previewVisual.result.columns.map(column => (
                      <th key={column} scope="col" className="px-2 py-2">{column === previewVisual.metric ? previewVisual.measureLabel : column}</th>
                    ))}</tr></thead>
                    <tbody>{previewVisual.result.rows.slice(0, 8).map((row, index) => (
                      <tr className="border-t" key={index}>{previewVisual.result.columns.map(column => (
                        <td key={column} className="px-2 py-2">{String(row[column] ?? "")}</td>
                      ))}</tr>
                    ))}</tbody>
                  </table>
                </div>
              </div>
            ) : (
              <p className="m-auto py-4 text-center text-sm text-muted-foreground">Preview the selected visuals before downloading.</p>
            )}
          </div>
        </div>
      </div>
      <footer className="shrink-0 space-y-2 border-t px-4 py-3 sm:px-6">
        {progress && <div role="status" className="space-y-1 text-xs text-muted-foreground">
          <p>{progress.message}</p>
          <progress max={1} value={progress.fraction} className="block h-2 w-full accent-primary" aria-label="Export progress" />
        </div>}
        {!busy && feedback && <p role={feedback.kind === "error" ? "alert" : "status"} className={`break-words text-xs ${feedback.kind === "error" ? "text-destructive" : "text-muted-foreground"}`}>{feedback.text}</p>}
        <div className="flex flex-wrap justify-end gap-2">
          {busy && <Button type="button" size="sm" variant="ghost" onClick={() => operation.current?.abort()}>Cancel export</Button>}
          <Button type="button" size="sm" variant="outline" disabled={busy || !count} onClick={() => void run("preview")}><Eye />Preview output</Button>
          <Button type="button" size="sm" disabled={busy || !count} onClick={() => void run("download")}><Download />Download</Button>
        </div>
      </footer>
    </DialogContent>
  );
}
