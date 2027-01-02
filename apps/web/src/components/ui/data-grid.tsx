"use client";

import { useMemo, useRef, useState } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight, Search } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

const DEFAULT_WIDTH = 168;
const MIN_WIDTH = 96;
const MAX_WIDTH = 560;
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

function cellText(value: unknown) {
  if (value == null) return "null";
  if (value === "") return '""';
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

function compareValues(a: unknown, b: unknown, descending: boolean) {
  if (a == null || b == null) return a == null ? Number(b != null) : -1;
  const result = typeof a === "number" && typeof b === "number"
    ? a - b
    : collator.compare(cellText(a), cellText(b));
  return descending ? -result : result;
}

interface DataGridProps {
  title: string;
  columns: string[];
  rows: Record<string, unknown>[];
  initialPageSize?: 10 | 25 | 50;
  maxBodyHeight?: number;
  columnLabels?: Record<string, string>;
  onSelectRow?: (row: Record<string, unknown>) => void;
  formatCell?: (value: unknown, column: string) => string;
}

export function DataGrid({
  title, columns, rows, initialPageSize = 10, maxBodyHeight, columnLabels, onSelectRow, formatCell,
}: DataGridProps) {
  const [search, setSearch] = useState("");
  const [filters, setFilters] = useState<Record<string, string>>({});
  const [sort, setSort] = useState<{ column: string; descending: boolean }>();
  const [widths, setWidths] = useState(new Map<string, number>());
  const [pageSize, setPageSize] = useState(initialPageSize);
  const [page, setPage] = useState(0);
  const drag = useRef<{ pointerId: number; startX: number; width: number } | null>(null);
  const activeFilters = columns.filter(column => Object.hasOwn(filters, column) && filters[column].trim());
  const sortColumn = sort && columns.includes(sort.column) ? sort.column : undefined;
  const columnWidth = (column: string) => widths.get(column) ?? DEFAULT_WIDTH;
  const columnLabel = (column: string) =>
    columnLabels && Object.hasOwn(columnLabels, column) ? columnLabels[column] : column;
  const tableWidth = columns.reduce((width, column) => width + columnWidth(column), 0);

  const matchingRows = useMemo(() => {
    const term = search.trim().toLocaleLowerCase();
    const rules = Object.entries(filters)
      .filter(([column, value]) => columns.includes(column) && value.trim())
      .map(([column, value]) => [column, value.trim().toLocaleLowerCase()]);
    const matches = (value: unknown, query: string) => cellText(value).toLocaleLowerCase().includes(query);
    const filtered = rows.map((row, index) => ({ row, index })).filter(({ row }) =>
      (!term || columns.some(column => matches(row[column], term))) &&
      rules.every(([column, query]) => matches(row[column], query))
    );
    return sortColumn
      ? filtered.sort((a, b) => compareValues(a.row[sortColumn], b.row[sortColumn], Boolean(sort?.descending)))
      : filtered;
  }, [columns, filters, rows, search, sortColumn, sort?.descending]);
  const pageCount = Math.max(1, Math.ceil(matchingRows.length / pageSize));
  const currentPage = Math.min(page, pageCount - 1);
  const start = currentPage * pageSize;
  const pageRows = matchingRows.slice(start, start + pageSize);

  function resize(column: string, width: number) {
    setWidths(previous => new Map(previous).set(column, Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, width))));
  }

  return (
    <section aria-label={title} className="bi-card min-w-0 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b p-3 sm:px-4">
        <div className="min-w-0">
          <h3 className="workspace-heading break-words">{title}</h3>
          <p className="text-[13px] text-muted-foreground">{rows.length.toLocaleString()} loaded rows · {columns.length.toLocaleString()} columns</p>
        </div>
        <div className="relative w-full sm:w-60">
          <Search aria-hidden="true" className="pointer-events-none absolute left-2.5 top-3 size-4 text-muted-foreground" />
          <Input type="search" aria-label="Search rows" placeholder="Search rows" className="pl-8" value={search}
            onChange={event => { setSearch(event.target.value); setPage(0); }} />
        </div>
      </div>
      {columns.length > 0 && (
        <details className="border-b">
          <summary className="cursor-pointer px-4 py-2 text-sm font-medium">
            Column filters{activeFilters.length > 0 && ` (${activeFilters.length} active)`}
          </summary>
          <div className="grid max-h-56 gap-2 overflow-auto px-4 pb-3 sm:grid-cols-2 lg:grid-cols-3">
            {columns.map(column => (
              <label key={column} className="min-w-0 space-y-1 text-[13px] text-muted-foreground">
                <span className="block truncate" title={columnLabel(column)}>{columnLabel(column)}</span>
                <Input aria-label={`Filter ${columnLabel(column)}`} placeholder="Contains…" value={Object.hasOwn(filters, column) ? filters[column] : ""}
                  onChange={event => {
                    const value = event.target.value;
                    setFilters(previous => ({ ...previous, [column]: value }));
                    setPage(0);
                  }} />
              </label>
            ))}
          </div>
        </details>
      )}
      <div tabIndex={0} role="region" aria-label={`${title} table`} className="max-h-96 overflow-auto focus-visible:-outline-offset-2" style={{ maxHeight: maxBodyHeight }}>
        {columns.length > 0 && (
          <table aria-label={title} className="table-fixed border-separate border-spacing-0 text-sm" style={{ width: tableWidth, minWidth: "100%" }}>
            <colgroup>
              {columns.map(column => <col key={column} style={{ width: columnWidth(column) }} />)}
            </colgroup>
            <thead className="sticky top-0 z-10 bg-muted">
              <tr>
                {columns.map(column => {
                  const label = columnLabel(column);
                  const active = sortColumn === column;
                  const descending = Boolean(active && sort?.descending);
                  const width = columnWidth(column);
                  const SortIcon = active ? (descending ? ArrowDown : ArrowUp) : ArrowUpDown;
                  return (
                    <th key={column} scope="col" aria-sort={active ? (descending ? "descending" : "ascending") : undefined}
                      className="relative border-b border-r text-left last:border-r-0">
                      <button type="button" title={label} aria-label={`Sort by ${label}`}
                        className="flex min-h-11 w-full min-w-0 items-center gap-1 px-3 pr-5 text-[13px] font-semibold hover:text-primary focus-visible:-outline-offset-2"
                        onClick={() => {
                          setSort(active && descending ? undefined : { column, descending: active });
                          setPage(0);
                        }}>
                        <span className="truncate">{label}</span>
                        <SortIcon aria-hidden="true" className="ml-auto size-3.5 shrink-0" />
                      </button>
                      <div role="separator" tabIndex={0} aria-orientation="vertical" aria-label={`Resize ${label}`}
                        aria-valuemin={MIN_WIDTH} aria-valuemax={MAX_WIDTH} aria-valuenow={width}
                        title={`Resize ${label}. Use left and right arrow keys to adjust.`}
                        className="absolute inset-y-0 right-0 w-4 cursor-col-resize touch-none border-r-2 border-transparent hover:border-primary focus-visible:border-primary"
                        onDoubleClick={() => resize(column, DEFAULT_WIDTH)}
                        onPointerDown={event => {
                          if (event.button !== 0) return;
                          event.currentTarget.setPointerCapture(event.pointerId);
                          drag.current = { pointerId: event.pointerId, startX: event.clientX, width };
                          event.preventDefault();
                        }}
                        onPointerMove={event => {
                          const activeDrag = drag.current;
                          if (activeDrag?.pointerId === event.pointerId) resize(column, activeDrag.width + event.clientX - activeDrag.startX);
                        }}
                        onLostPointerCapture={() => { drag.current = null; }}
                        onKeyDown={event => {
                          if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
                          event.preventDefault();
                          resize(column, width + (event.key === "ArrowRight" ? 16 : -16));
                        }} />
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {pageRows.map(({ row, index }) => (
                <tr key={index} className={cn("even:bg-muted/35 hover:bg-accent/50", onSelectRow && "cursor-pointer")}
                  onClick={onSelectRow ? () => onSelectRow(row) : undefined}>
                  {columns.map((column, columnIndex) => {
                    const value = row[column];
                    const text = formatCell?.(value, column) ?? cellText(value);
                    return (
                      <td key={column} title={text} className={cn(
                        "h-11 truncate border-b px-3 py-2.5 text-sm tabular-nums",
                        typeof value === "number" && "text-right",
                        value == null && "italic text-muted-foreground",
                      )}>
                        {onSelectRow && columnIndex === 0 ? (
                          <button type="button" className="block max-w-full truncate rounded-sm hover:underline" onClick={event => {
                            event.stopPropagation();
                            onSelectRow(row);
                          }}>{text}</button>
                        ) : text}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {matchingRows.length === 0 && (
          <p className="p-5 text-center text-sm text-muted-foreground">{rows.length ? "No rows match your search or filters." : "No rows to show."}</p>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 border-t px-3 py-2 text-[13px] text-muted-foreground sm:px-4">
        <p role="status">
          {matchingRows.length ? `${start + 1}–${start + pageRows.length} of ${matchingRows.length} rows` : "0 rows"}
        </p>
        {(search || activeFilters.length > 0) && (
          <Button type="button" size="sm" variant="ghost" onClick={() => { setSearch(""); setFilters({}); setPage(0); }}>Clear filters</Button>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5">
            Rows per page
            <select className="h-8 rounded-md border border-input bg-card px-1.5 text-foreground" value={pageSize} onChange={event => {
              setPageSize(Number(event.target.value) as typeof pageSize);
              setPage(0);
            }}>
              <option value={10}>10</option>
              <option value={25}>25</option>
              <option value={50}>50</option>
            </select>
          </label>
          <Button type="button" variant="outline" size="icon" className="size-8" aria-label="Previous page" disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)}><ChevronLeft /></Button>
          <span>Page {currentPage + 1} of {pageCount}</span>
          <Button type="button" variant="outline" size="icon" className="size-8" aria-label="Next page" disabled={currentPage + 1 === pageCount} onClick={() => setPage(currentPage + 1)}><ChevronRight /></Button>
        </div>
      </div>
    </section>
  );
}
