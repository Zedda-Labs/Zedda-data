import { buildWidgetQuery, isDateDimension, type BIQuery, type BIQueryResult } from "./bi-widget-query";
import { runBIQuery } from "./api";
import type { BIReportPage, BIWidgetConfig, DatasetProfile } from "./types";

export type ReportFormat = "pdf" | "png" | "xlsx" | "csv";
export type PaperSize = "a4" | "letter";
export type Orientation = "portrait" | "landscape";

export interface ExportVisual {
  widget: BIWidgetConfig;
  dimension: string;
  metric: string;
  measureLabel: string;
  result: BIQueryResult;
}

export interface ExportReport {
  name: string;
  color: string;
  filterLabels: string[];
  pages: { name: string; visuals: ExportVisual[] }[];
}

export type Progress = (message: string, finished: number, total: number) => void;

export async function collectReport(
  name: string, color: string, datasetId: string, profile: DatasetProfile | undefined,
  pages: BIReportPage[], filters: BIQuery["filters"], signal: AbortSignal, progress: Progress,
): Promise<ExportReport> {
  const total = pages.reduce((sum, page) => sum + page.widgets.length, 0);
  if (!total) throw new Error("Select at least one visual.");
  const report: ExportReport = {
    name,
    color,
    filterLabels: filters.map(({ column, value }) => {
      const label = (item: unknown) => item == null ? "(Blank)" : String(item);
      return `${column}: ${Array.isArray(value) ? value.map(label).join(", ") : label(value)}`;
    }),
    pages: [],
  };
  let finished = 0;
  for (const page of pages) {
    if (!page.widgets.length) continue;
    const visuals: ExportVisual[] = [];
    for (const widget of page.widgets) {
      signal.throwIfAborted();
      progress(`Preparing ${widget.title || "visual"}`, finished, total);
      const { query, ...fields } = buildWidgetQuery(widget, filters, isDateDimension(profile, widget.dimension));
      try {
        const result = await runBIQuery(datasetId, query, signal);
        visuals.push({ widget, ...fields, result });
      } catch (error) {
        signal.throwIfAborted();
        throw new Error(`Could not load “${widget.title}”: ${error instanceof Error ? error.message : String(error)}`);
      }
      finished++;
    }
    report.pages.push({ name: page.name, visuals });
  }
  return report;
}

export function downloadFile(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function fileName(value: string) {
  return value.normalize("NFKC").trim().toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "_").replace(/^_+|_+$/g, "").slice(0, 72) || "report";
}

function header(visual: ExportVisual, key: string) {
  return key === visual.metric ? visual.measureLabel : key;
}

export function csvFile(visual: ExportVisual) {
  const { columns, rows } = visual.result;
  const cell = (value: unknown) => {
    const safe = typeof value === "string" && /^(\s*[=+\-@]|[\t\r\n])/.test(value) ? `'${value}` : value;
    return `"${String(safe ?? "").replaceAll('"', '""')}"`;
  };
  return "\ufeff" + [columns.map(key => cell(header(visual, key))).join(","),
    ...rows.map(row => columns.map(key => cell(row[key])).join(","))].join("\r\n");
}

export async function zipFiles(files: Record<string, Uint8Array>) {
  const { zipSync } = await import("fflate");
  return new Blob([zipSync(files, { level: 0 }).slice().buffer], { type: "application/zip" });
}

export async function exportData(report: ExportReport, format: "csv" | "xlsx", signal: AbortSignal, progress: Progress) {
  const name = fileName(report.name);
  const entries = report.pages.flatMap(page => page.visuals.map(visual => ({ page, visual })));
  progress("Writing file", 0, entries.length);
  if (format === "csv") {
    if (entries.length === 1) {
      return { blob: new Blob([csvFile(entries[0].visual)], { type: "text/csv;charset=utf-8" }), name: name + ".csv" };
    }
    const files: Record<string, Uint8Array> = {};
    entries.forEach(({ page, visual }, index) => {
      signal.throwIfAborted();
      files[`${index + 1}-${fileName(page.name)}-${fileName(visual.widget.title)}.csv`] = new TextEncoder().encode(csvFile(visual));
    });
    return { blob: await zipFiles(files), name: name + "-csv.zip" };
  }

  const ExcelJS = await import("exceljs");
  signal.throwIfAborted();
  const workbook = new ExcelJS.Workbook();
  const details = workbook.addWorksheet("Report");
  details.columns = [{ width: 22 }, { width: 78 }];
  details.addRows([["Report", report.name], ["Filters", report.filterLabels.join(" | ") || "None"], ["Visuals", entries.length]]);
  details.getColumn(1).font = { bold: true };
  details.getColumn(2).alignment = { wrapText: true, vertical: "top" };
  entries.forEach(({ page, visual }, index) => {
    signal.throwIfAborted();
    const sheet = workbook.addWorksheet(`${index + 1} ${fileName(visual.widget.title)}`.slice(0, 31), {
      views: [{ state: "frozen", ySplit: 3 }],
    });
    const { columns, rows } = visual.result;
    sheet.columns = columns.map(key => ({ width: key === visual.metric ? 22 : 36 }));
    sheet.addRow([page.name, visual.widget.title]);
    sheet.addRow(["Filtered dataset rows", visual.result.filteredRows]);
    const heading = sheet.addRow(columns.map(key => header(visual, key)));
    heading.font = { bold: true, color: { argb: "FFFFFFFF" } };
    heading.fill = { type: "pattern", pattern: "solid", fgColor: { argb: "FF243B62" } };
    for (const row of rows) {
      sheet.addRow(columns.map(key => {
        const value: unknown = row[key];
        return typeof value === "string" || typeof value === "number" || typeof value === "boolean" ? value : value == null ? null : String(value);
      }));
    }
    if (columns.length) sheet.autoFilter = { from: { row: 3, column: 1 }, to: { row: 3 + rows.length, column: columns.length } };
    progress("Writing workbook", index + 1, entries.length);
  });
  const buffer = await workbook.xlsx.writeBuffer();
  signal.throwIfAborted();
  return { blob: new Blob([new Uint8Array(buffer).buffer], { type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" }), name: name + ".xlsx" };
}
