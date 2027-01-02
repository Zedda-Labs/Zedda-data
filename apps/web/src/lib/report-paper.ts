import { widgetNumberFormat } from "./bi-widget-query";
import { fileName, zipFiles, type ExportReport, type ExportVisual, type Orientation, type PaperSize, type Progress } from "./report-export";

const MARGIN = 38;
const GAP = 12;
const INK = "#172033";
const MUTED = "#526174";
const BORDER = "#dce4ee";
const COLORS = ["#2454c6", "#0e827b", "#7b51bf", "#bc6823", "#a83d72", "#566780"];

type Box = { x: number; y: number; width: number; height: number };
type TableRow = string[][];
type Panel = Box & { visual: ExportVisual; rows?: TableRow[]; continued?: boolean };
type Sheet = { title: string; panels: Panel[] };
type PaperReport = { width: number; height: number; sheets: Sheet[]; headers: string[] };

function context(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("The browser could not create an export canvas.");
  return ctx;
}

function text(ctx: CanvasRenderingContext2D, value: string, x: number, y: number, size: number, color = INK, bold = false) {
  ctx.font = `${bold ? 600 : 400} ${size}px system-ui, sans-serif`;
  ctx.fillStyle = color;
  ctx.fillText(value, x, y);
}

function fit(ctx: CanvasRenderingContext2D, value: string, width: number, size: number, bold = false) {
  ctx.font = `${bold ? 600 : 400} ${size}px system-ui, sans-serif`;
  if (ctx.measureText(value).width <= width) return value;
  let result = "";
  for (const char of value) {
    if (ctx.measureText(result + char + "…").width > width) break;
    result += char;
  }
  return result + "…";
}

function wrap(ctx: CanvasRenderingContext2D, value: string, width: number) {
  ctx.font = "400 11px system-ui, sans-serif";
  const lines: string[] = [];
  let line = "";
  for (const char of value) {
    if (char === "\r") continue;
    if (char === "\n" || (line && ctx.measureText(line + char).width > width)) {
      lines.push(line);
      line = "";
    }
    if (char !== "\n") line += char;
  }
  return [...lines, line];
}

function fill(ctx: CanvasRenderingContext2D, color: string, x: number, y: number, width: number, height: number) {
  ctx.fillStyle = color;
  ctx.fillRect(x, y, width, height);
}

function line(ctx: CanvasRenderingContext2D, color: string, x: number, y: number, toX: number, toY: number) {
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(toX, toY);
  ctx.stroke();
}

export function layoutPaper(report: ExportReport, paper: PaperSize, orientation: Orientation): PaperReport {
  const [short, long] = paper === "letter" ? [816, 1056] : [794, 1123];
  const [width, height] = orientation === "landscape" ? [long, short] : [short, long];
  const contentWidth = width - 2 * MARGIN;
  const ctx = context(document.createElement("canvas"));
  const filterSummary = report.filterLabels.length ? report.filterLabels.join("   •   ") : "No report filters";
  const fullHeaders = wrap(ctx, filterSummary, contentWidth);
  const headers = fullHeaders.length > 4 ? [...fullHeaders.slice(0, 3), fullHeaders[3] + "…"] : fullHeaders;
  const top = 105 + headers.length * 14;
  const bottom = height - 57;
  const sheets: Sheet[] = [];
  for (const page of report.pages) {
    let sheet: Sheet;
    let y = top;
    let columnsUsed = 0;
    let rowHeight = 0;
    function nextSheet() {
      sheet = { title: page.name, panels: [] };
      sheets.push(sheet);
      y = top;
      columnsUsed = 0;
      rowHeight = 0;
      return sheet;
    }
    function nextRow() {
      if (columnsUsed) y += rowHeight + GAP;
      columnsUsed = 0;
      rowHeight = 0;
    }
    sheet = nextSheet();
    for (const visual of page.visuals) {
      if (visual.widget.type === "table" || (visual.widget.type !== "kpi" && !visual.dimension)) {
        nextRow();
        const columnWidth = contentWidth / Math.max(1, visual.result.columns.length);
        const maxLines = Math.floor((bottom - top - 96) / 15);
        const format = widgetNumberFormat(visual.widget);
        const rows = visual.result.rows.flatMap(row => {
          const cells = visual.result.columns.map(key => {
            const value: unknown = row[key];
            const label = key === visual.metric && typeof value === "number" ? format.format(value) : String(value ?? "—");
            return wrap(ctx, label, columnWidth - 18);
          });
          const max = Math.max(1, ...cells.map(cell => cell.length));
          return Array.from({ length: Math.ceil(max / maxLines) }, (_, index) =>
            cells.map(cell => cell.slice(index * maxLines, (index + 1) * maxLines)));
        });
        let index = 0;
        do {
          if (y + 92 + (rows[index] ? rowHeightOf(rows[index]) : 0) > bottom && sheet.panels.length) nextSheet();
          const chunk: TableRow[] = [];
          let panelHeight = 72;
          while (index < rows.length && y + panelHeight + rowHeightOf(rows[index]) <= bottom) {
            panelHeight += rowHeightOf(rows[index]);
            chunk.push(rows[index++]);
          }
          sheet.panels.push({ x: MARGIN, y, width: contentWidth, height: panelHeight, visual, rows: chunk, continued: index > chunk.length });
          y += panelHeight + GAP;
          if (index < rows.length) nextSheet();
        } while (index < rows.length);
        continue;
      }
      const size = visual.widget.width ?? 6;
      const span = page.visuals.length === 1 && visual.widget.type !== "kpi"
        ? 12
        : Math.max(visual.widget.type === "kpi" ? 3 : 6, Math.min(12, Number.isFinite(size) ? Math.round(size) : 6));
      const panelWidth = ((contentWidth + GAP) * span / 12) - GAP;
      const preferred = visual.widget.height ?? (visual.widget.type === "kpi" ? 106 : 272);
      const panelHeight = Math.min(bottom - top, Math.max(98, Number.isFinite(preferred) ? preferred : 272));
      if (columnsUsed + span > 12) nextRow();
      if (y + panelHeight > bottom) nextSheet();
      sheet.panels.push({ x: MARGIN + (contentWidth + GAP) * columnsUsed / 12, y, width: panelWidth, height: panelHeight, visual });
      columnsUsed += span;
      rowHeight = Math.max(rowHeight, panelHeight);
    }
  }
  return { width, height, sheets, headers };
}

function rowHeightOf(row: TableRow) {
  return Math.max(1, ...row.map(cell => cell.length)) * 15 + 8;
}

function paintTable(ctx: CanvasRenderingContext2D, panel: Panel) {
  const { x, y, width, visual } = panel;
  const columns = visual.result.columns;
  const colWidth = width / Math.max(1, columns.length);
  fill(ctx, "#eef3f8", x + 1, y + 43, width - 2, 25);
  columns.forEach((key, index) => {
    const heading = key === visual.metric ? visual.measureLabel : key;
    text(ctx, fit(ctx, heading, colWidth - 18, 11, true), x + index * colWidth + 9, y + 59, 11, INK, true);
  });
  let rowY = y + 68;
  panel.rows?.forEach((row, index) => {
    const height = rowHeightOf(row);
    if (index % 2 === 1) fill(ctx, "#f6f8fb", x + 1, rowY, width - 2, height);
    row.forEach((cell, columnIndex) => cell.forEach((value, lineIndex) =>
      text(ctx, value, x + colWidth * columnIndex + 9, rowY + 14 + lineIndex * 15, 11)));
    rowY += height;
  });
  if (!panel.rows?.length) text(ctx, "No matching rows", x + 12, y + 39, 11, MUTED);
}

function paintChart(ctx: CanvasRenderingContext2D, panel: Panel, theme: string) {
  const { x, y, width, height, visual } = panel;
  const { widget, dimension, metric, result } = visual;
  const color = /^#[0-9a-f]{6}$/i.test(widget.color ?? "") ? widget.color! : theme;
  const format = widgetNumberFormat(widget);
  const points = result.rows.map(row => ({
    label: String(row[dimension] ?? "(Blank)"),
    x: row[dimension] == null ? NaN : Number(row[dimension]),
    value: typeof row[metric] === "number" && Number.isFinite(row[metric]) ? row[metric] as number : null,
  }));
  if (widget.type === "kpi") {
    const value = points[0]?.value;
    text(ctx, fit(ctx, value == null ? "—" : format.format(value), width - 24, 28, true), x + 12, y + 76, 28, color, true);
    return;
  }
  const plot = widget.type === "scatter" ? points.filter(point => Number.isFinite(point.x) && point.value != null) : points;
  const values = plot.flatMap(point => point.value == null ? [] : [point.value]);
  if (!values.length) {
    text(ctx, "No data to plot", x + 12, y + 64, 11, MUTED);
    return;
  }
  if (widget.type === "donut") {
    const total = values.reduce((sum, value) => sum + value, 0);
    if (total <= 0 || values.some(value => value < 0)) {
      text(ctx, fit(ctx, "A donut needs non-negative values and a positive total.", width - 24, 11), x + 12, y + 64, 11, MUTED);
      return;
    }
    const radius = Math.max(12, Math.min((height - 56) * 0.34, width * 0.19));
    const cx = x + width * 0.28;
    const cy = y + 40 + (height - 44) / 2;
    let angle = -Math.PI / 2;
    plot.forEach((point, index) => {
      const delta = (point.value ?? 0) / total * 2 * Math.PI;
      ctx.strokeStyle = index === 0 ? color : COLORS[index % COLORS.length];
      ctx.lineWidth = radius * 0.48;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, angle, angle + delta);
      ctx.stroke();
      angle += delta;
    });
    ctx.lineWidth = 1;
    const legend = Math.min(plot.length, Math.floor((height - 56) / 15));
    for (let index = 0; index < legend; index++) {
      const point = plot[index];
      const lx = x + width * 0.55;
      const ly = y + 53 + index * 15;
      fill(ctx, index === 0 ? color : COLORS[index % COLORS.length], lx, ly - 7, 7, 7);
      const label = `${point.label} · ${format.format(point.value ?? 0)}`;
      text(ctx, fit(ctx, label, width * 0.45 - 22, 10), lx + 12, ly, 10);
    }
    return;
  }

  const left = x + 59;
  const right = x + width - 16;
  const top = y + 52;
  const bottom = y + height - 25;
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const vertical = (value: number) => bottom - (value - min) / (max - min || 1) * (bottom - top);
  const baseline = vertical(0);
  const step = (right - left) / Math.max(1, plot.length);
  const minX = Math.min(...plot.map(point => point.x));
  const maxX = Math.max(...plot.map(point => point.x));
  const coordinateX = (index: number) => widget.type === "scatter"
    ? left + (maxX === minX ? 0.5 : (plot[index].x - minX) / (maxX - minX)) * (right - left)
    : left + (index + 0.5) * step;
  for (let tick = 0; tick <= 3; tick++) {
    const value = min + tick * (max - min) / 3;
    const position = bottom - tick * (bottom - top) / 3;
    line(ctx, BORDER, left, position, right, position);
    text(ctx, fit(ctx, format.format(value), 43, 10), x + 10, position + 3, 10, MUTED);
  }
  line(ctx, BORDER, left, baseline, right, baseline);
  const tickSpacing = Math.max(1, Math.ceil(plot.length / Math.max(1, Math.floor((right - left) / 80))));
  ctx.textAlign = "center";
  plot.forEach((point, index) => {
    if (index % tickSpacing === 0) {
      const position = Math.max(left + 24, Math.min(right - 24, coordinateX(index)));
      text(ctx, fit(ctx, point.label, 67, 10), position, bottom + 17, 10, MUTED);
    }
  });
  ctx.textAlign = "left";
  if (widget.type === "line" || widget.type === "area") {
    let run: { x: number; y: number }[] = [];
    function paintRun() {
      if (!run.length) return;
      if (widget.type === "area") {
        ctx.fillStyle = color + "30";
        ctx.beginPath();
        ctx.moveTo(run[0].x, baseline);
        run.forEach(point => ctx.lineTo(point.x, point.y));
        ctx.lineTo(run[run.length - 1].x, baseline);
        ctx.fill();
      }
      ctx.beginPath();
      ctx.moveTo(run[0].x, run[0].y);
      run.slice(1).forEach(point => ctx.lineTo(point.x, point.y));
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.lineWidth = 1;
      run = [];
    }
    plot.forEach((point, index) => {
      if (point.value == null) paintRun();
      else run.push({ x: coordinateX(index), y: vertical(point.value) });
    });
    paintRun();
  }
  plot.forEach((point, index) => {
    if (point.value == null) return;
    const px = coordinateX(index);
    const py = vertical(point.value);
    if (widget.type === "bar") {
      const barWidth = Math.min(step * 0.7, 38);
      fill(ctx, color, px - barWidth / 2, Math.min(py, baseline), barWidth, Math.max(1, Math.abs(baseline - py)));
    } else {
      ctx.beginPath();
      ctx.fillStyle = color;
      ctx.arc(px, py, widget.type === "scatter" ? 3.6 : 2.5, 0, 2 * Math.PI);
      ctx.fill();
    }
    if (widget.showLabels && plot.length <= 20) {
      ctx.textAlign = "center";
      text(ctx, fit(ctx, format.format(point.value), 56, 10), px, py - 6, 10, INK, true);
      ctx.textAlign = "left";
    }
  });
}

export function paintSheet(report: ExportReport, layout: PaperReport, index: number, scale: number) {
  const { width, height, sheets, headers } = layout;
  const sheet = sheets[index];
  const canvas = document.createElement("canvas");
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = context(canvas);
  ctx.scale(scale, scale);
  fill(ctx, "#ffffff", 0, 0, width, height);
  fill(ctx, report.color, MARGIN, 30, 30, 3);
  text(ctx, fit(ctx, report.name, width - MARGIN * 2, 24, true), MARGIN, 61, 24, INK, true);
  text(ctx, fit(ctx, sheet.title, width - MARGIN * 2, 15, true), MARGIN, 84, 15, INK, true);
  headers.forEach((header, lineIndex) => text(ctx, fit(ctx, header, width - MARGIN * 2, 11), MARGIN, 103 + lineIndex * 14, 11, MUTED));
  for (const panel of sheet.panels) {
    const { x, y, visual } = panel;
    ctx.strokeStyle = BORDER;
    ctx.strokeRect(x + 0.5, y + 0.5, panel.width - 1, panel.height - 1);
    const title = visual.widget.title || "Untitled visual";
    const label = panel.continued ? title + " (continued)" : title;
    text(ctx, fit(ctx, label, panel.width - 24, 13, true), x + 12, y + 20, 13, INK, true);
    if (panel.rows) paintTable(ctx, panel);
    else {
      text(ctx, fit(ctx, visual.measureLabel + (visual.dimension ? ` by ${visual.dimension}` : ""), panel.width - 24, 11), x + 12, y + 36, 11, MUTED);
      paintChart(ctx, panel, report.color);
    }
  }
  line(ctx, BORDER, MARGIN, height - 43, width - MARGIN, height - 43);
  text(ctx, "AutoSage Data", MARGIN, height - 26, 10, MUTED);
  text(ctx, `Page ${index + 1} / ${sheets.length}`, width - MARGIN - 70, height - 26, 10, MUTED);
  return canvas;
}

function pngBlob(canvas: HTMLCanvasElement) {
  return new Promise<Blob>((resolve, reject) => canvas.toBlob(blob => {
    if (blob) resolve(blob);
    else reject(new Error("Could not encode the report image."));
  }, "image/png"));
}

export async function exportPaper(
  report: ExportReport, layout: PaperReport, format: "pdf" | "png", paper: PaperSize, orientation: Orientation,
  signal: AbortSignal, progress: Progress,
) {
  const total = layout.sheets.length;
  const name = fileName(report.name);
  const { jsPDF } = format === "pdf" ? await import("jspdf") : { jsPDF: undefined };
  const pdf = jsPDF ? new jsPDF({ orientation, format: paper, compress: true }) : null;
  const pngs: Record<string, Uint8Array> = {};
  for (let index = 0; index < total; index++) {
    signal.throwIfAborted();
    progress(`Rendering page ${index + 1} of ${total}`, index, total);
    const canvas = paintSheet(report, layout, index, format === "png" ? 3 : 2);
    const png = await pngBlob(canvas);
    canvas.width = 0;
    signal.throwIfAborted();
    if (pdf) {
      if (index) pdf.addPage(paper, orientation);
      pdf.addImage(new Uint8Array(await png.arrayBuffer()), "PNG", 0, 0, pdf.internal.pageSize.getWidth(), pdf.internal.pageSize.getHeight(), undefined, "FAST");
    } else if (total === 1) {
      return { blob: png, name: name + ".png" };
    } else {
      pngs[`${name}-${String(index + 1).padStart(2, "0")}.png`] = new Uint8Array(await png.arrayBuffer());
    }
  }
  progress("Finishing download", total, total);
  return pdf ? { blob: pdf.output("blob"), name: name + ".pdf" } : { blob: await zipFiles(pngs), name: name + "-png.zip" };
}
