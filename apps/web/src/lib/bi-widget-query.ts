import type { runBIQuery } from "./api";
import type { BIWidgetConfig, DatasetProfile } from "./types";

export type BIQuery = Parameters<typeof runBIQuery>[1];
export type BIQueryResult = Awaited<ReturnType<typeof runBIQuery>>;

export function isDateDimension(profile: DatasetProfile | undefined, dimension?: string) {
  return Boolean(dimension && (
    profile?.columns.some(column => column.name === dimension && column.type === "datetime") ||
    profile?.detectedDateTimeColumns?.includes(dimension)
  ));
}

export function buildWidgetQuery(widget: BIWidgetConfig, filters: BIQuery["filters"], dateDimension: boolean) {
  const dimension = widget.type === "kpi" ? "" : widget.dimension || "";
  const metric = dimension === "metric_value" ? "metric_value_aggregate" : "metric_value";
  const measure = widget.measure || "*";
  const agg = measure === "*" ? "count" : widget.agg;
  const order = widget.sort ?? "auto";
  const byDimension = Boolean(dimension) && (order === "dimensionAsc" || order === "dimensionDesc" ||
    (order === "auto" && (dateDimension || ["line", "area", "scatter"].includes(widget.type))));
  const ascending = byDimension ? order !== "dimensionDesc" : order === "metricAsc";
  const query: BIQuery = {
    group_by: dimension ? [dimension] : [],
    aggregations: [{ column: measure, func: agg, alias: metric }],
    filters,
    order_by: byDimension ? dimension : metric,
    order_dir: ascending ? "asc" : "desc",
    limit: dimension ? Math.min(500, Math.max(1, Math.trunc(widget.limit || 12))) : 1,
    preserve_null_groups: true,
    order_as_datetime: byDimension && dateDimension,
  };
  return { dimension, metric, measureLabel: measure === "*" ? "Row count" : `${agg.toUpperCase()}(${measure})`, query };
}

export function widgetNumberFormat(widget: BIWidgetConfig) {
  return new Intl.NumberFormat(undefined, {
    notation: widget.numberFormat === "compact" ? "compact" : "standard",
    maximumFractionDigits: 3,
  });
}
