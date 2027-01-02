"use client";

import { useRef, useState, type CSSProperties, type PointerEvent, type ReactNode } from "react";
import { GripVertical, MoveDiagonal2 } from "lucide-react";
import type { BIWidgetConfig } from "@/lib/types";
import { cn } from "@/lib/utils";

const COLUMNS = 12;
const MIN_WIDTH = 3;
const MIN_HEIGHT = 160;
const MAX_HEIGHT = 640;
const STEP = 20;
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

export function visualWidth(widget: BIWidgetConfig) {
  return Number.isFinite(widget.width) ? clamp(Math.round(widget.width!), MIN_WIDTH, COLUMNS) : widget.type === "table" ? 12 : 6;
}

export function visualHeight(widget: BIWidgetConfig) {
  return Number.isFinite(widget.height) ? clamp(widget.height!, MIN_HEIGHT, MAX_HEIGHT) : 260;
}

type Size = { width: number; height: number };
type Gesture = { id: string; pointerId: number; startX: number; startY: number } & (
  { kind: "move"; target?: string } | { kind: "resize"; original: Size; size: Size; columnWidth: number }
);

export function ReportGrid({
  widgets, preview, onMove, onResize, renderVisual,
}: {
  widgets: BIWidgetConfig[];
  preview: boolean;
  onMove: (id: string, target: string) => void;
  onResize: (id: string, size: Size) => void;
  renderVisual: (widget: BIWidgetConfig) => ReactNode;
}) {
  const grid = useRef<HTMLDivElement>(null);
  const gesture = useRef<Gesture | null>(null);
  const [drag, setDrag] = useState<Gesture | null>(null);

  function start(event: PointerEvent<HTMLButtonElement>, widget: BIWidgetConfig, kind: Gesture["kind"]) {
    if (event.button !== 0 || !event.isPrimary || !grid.current) return;
    const base = { id: widget.id, pointerId: event.pointerId, startX: event.clientX, startY: event.clientY };
    if (kind === "resize") {
      const style = getComputedStyle(grid.current);
      const hasColumns = style.gridTemplateColumns.split(" ").length > 1;
      const columnWidth = hasColumns ? (grid.current.clientWidth + (parseFloat(style.columnGap) || 0)) / COLUMNS : 0;
      const original = { width: visualWidth(widget), height: visualHeight(widget) };
      gesture.current = { ...base, kind, original, size: original, columnWidth };
    } else {
      gesture.current = { ...base, kind };
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    setDrag(gesture.current);
  }

  function move(event: PointerEvent<HTMLButtonElement>) {
    const current = gesture.current;
    if (current?.pointerId !== event.pointerId) return;
    if (current.kind === "move") {
      const hit = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLElement>("[data-report-visual]");
      current.target = hit && grid.current?.contains(hit) ? hit.dataset.reportVisual : undefined;
    } else {
      current.size = {
        width: clamp(current.original.width + (current.columnWidth ? Math.round((event.clientX - current.startX) / current.columnWidth) : 0), MIN_WIDTH, COLUMNS),
        height: clamp(current.original.height + Math.round(event.clientY - current.startY), MIN_HEIGHT, MAX_HEIGHT),
      };
    }
    setDrag({ ...current });
  }

  function finish(event: PointerEvent<HTMLButtonElement>, commit: boolean) {
    const current = gesture.current;
    if (current?.pointerId !== event.pointerId) return;
    gesture.current = null;
    setDrag(null);
    if (!commit) return;
    if (current.kind === "move" && current.target && current.target !== current.id) onMove(current.id, current.target);
    if (current.kind === "resize" && (current.size.width !== current.original.width || current.size.height !== current.original.height)) {
      onResize(current.id, current.size);
    }
  }

  return (
    <div ref={grid} role="region" aria-label="Report canvas" className="grid w-full min-w-0 flex-1 grid-cols-1 items-start gap-3 md:grid-cols-12">
      {widgets.map((widget, index) => {
        const resizing = drag?.kind === "resize" && drag.id === widget.id ? drag.size : undefined;
        const dropTarget = drag?.kind === "move" && drag.id !== widget.id && drag.target === widget.id;
        const title = widget.title.trim() || "Untitled visual";
        return (
          <div key={widget.id} data-report-visual={widget.id}
            style={{ "--report-span": resizing?.width ?? visualWidth(widget) } as CSSProperties}
            className={cn("group relative min-w-0 rounded-lg md:[grid-column:span_var(--report-span)]",
              dropTarget && "outline-2 outline-offset-2 outline-primary",
              drag?.kind === "move" && drag.id === widget.id && "opacity-60")}>
            {!preview && (
              <div className="absolute right-2.5 top-2.5 z-20 flex items-center gap-0.5 rounded-full border border-border bg-card/95 px-1 py-0.5 shadow-xs backdrop-blur-xs opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100">
                <button type="button" aria-label={`Move ${title}`} title="Drag onto another visual or press an arrow key to reorder"
                  className="flex size-6 touch-none cursor-grab items-center justify-center rounded-full text-muted-foreground hover:bg-accent hover:text-primary active:cursor-grabbing"
                  onPointerDown={event => start(event, widget, "move")} onPointerMove={move}
                  onPointerUp={event => finish(event, true)} onLostPointerCapture={event => finish(event, false)}
                  onKeyDown={event => {
                    if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(event.key)) return;
                    event.preventDefault();
                    const next = widgets[index + (event.key === "ArrowUp" || event.key === "ArrowLeft" ? -1 : 1)];
                    if (next) onMove(widget.id, next.id);
                  }}><GripVertical className="size-3.5" aria-hidden="true" /></button>
                <button type="button" aria-label={`Resize ${title}`} title="Drag or use arrow keys to resize"
                  className="flex size-6 touch-none cursor-nwse-resize items-center justify-center rounded-full text-muted-foreground hover:bg-accent hover:text-primary"
                  onPointerDown={event => start(event, widget, "resize")} onPointerMove={move}
                  onPointerUp={event => finish(event, true)} onLostPointerCapture={event => finish(event, false)}
                  onKeyDown={event => {
                    const horizontal = event.key === "ArrowLeft" || event.key === "ArrowRight";
                    const vertical = event.key === "ArrowUp" || event.key === "ArrowDown";
                    if (!horizontal && !vertical) return;
                    event.preventDefault();
                    onResize(widget.id, {
                      width: clamp(visualWidth(widget) + (horizontal ? event.key === "ArrowRight" ? 1 : -1 : 0), MIN_WIDTH, COLUMNS),
                      height: clamp(visualHeight(widget) + (vertical ? event.key === "ArrowDown" ? STEP : -STEP : 0), MIN_HEIGHT, MAX_HEIGHT),
                    });
                  }}><MoveDiagonal2 className="size-3.5" aria-hidden="true" /></button>
              </div>
            )}
            {renderVisual(resizing ? { ...widget, ...resizing } : widget)}
          </div>
        );
      })}
    </div>
  );
}
