# AutoSage Data | White workspace redesign

## Design decision

Build the first design around one question. Can an analyst tell what will happen to their data before they click Import?

Use reference 1 for aligned operational rows, reference 2 for grouped navigation, reference 3 for restraint and reference 4 for the white workspace and source terminology. Keep the current project and stage model. Leave the pipeline diagram in the lineage view and show the connector catalog only when choosing a source. This gives the data preview room to breathe.

The current app already loads Geist locally and has light theme tokens. The source form, workflow rail and stage header mix 10–11 px labels, uppercase text and separate stone, slate and indigo styles. Fix those inconsistencies before judging the typeface. These observations come from source inspection. Capture the running UI before implementation.

## The first screen to design

Proposed desktop layout for a saved connection. All names and numbers below are illustrative.

~~~text
AutoSage Data     |  Retail analytics  /  Sources                     Search     Account
------------------+--------------------------------------------------------------------
Overview          |  Import data
                  |
Data              |  Saved connection     Upload file     Image archive
  Sources         |  ────────────────
  Discover        |
  Profile         |  Connection                 Table or query
  Refine          |  Sales reporting     ▾      public.orders             Preview rows
                  |
                  |  Preview · 25 sample rows                                8 columns
                  |  Order ID        Order date       Region                   Amount
                  |  10482           12 May 2026      West                   1,250.00
                  |  10483           13 May 2026      North                     84.50
                  |  …
                  |
                  |  Create a snapshot in Retail analytics           Import snapshot
~~~

Keep the table, its caption and the destination on the same visual axis. Use sentence case for controls and preserve actual column names and raw values in previews. Align numbers on the right. Keep identifiers as text, including leading zeros. Show nulls distinctly from empty strings. Provide a way to inspect long values.

### How the screen changes

1. **First visit.** Offer file upload, saved connection, new connection and the existing sample path. Explain supported formats beside the relevant action. Hide empty metrics. Keep image archive guidance separate from tabular data.
2. **Preview.** Use the existing connector preview of up to 25 rows. Show the returned sample size. Clear stale results when the connection or query changes and ignore late responses. Keep Preview as the only filled action until a current preview is available. Offer an explicit review path for imports that cannot be previewed.
3. **Review.** Show source, destination project, dataset name and operation. Use “Import snapshot” for the connector snapshot flow. Distinguish adding a dataset, joining data and replacing anything. Confirm destructive changes separately and state the consequence. Never imply continuous sync.
4. **In progress.** Prevent repeat submissions. Show the operation by name. Only display percentage progress if measured. If the outcome is uncertain, verify it before offering a retry.
5. **Complete.** Show the actual dataset name, recorded row and column counts when available, and a clear next step to inspect the dataset. Show discrepancies only when comparable source totals exist. A sample cannot verify completeness.
6. **Failure.** Keep non-sensitive selections, redact credentials, explain what failed and offer a specific recovery action. Put technical details behind disclosure. Example for a known permissions error — “Couldn’t read public.orders. Choose another table or ask the database owner for read access.”

File uploads currently start on selection. Stage the selected file locally for review before upload. Show name, size and project. Treat pre-upload file parsing, source reconciliation, persistent import history and rollback as separate capabilities to verify before promising them.

## Visual specification

| Role | Value | Usage |
| --- | --- | --- |
| Paper | #FFFFFF | Main canvas, tables and forms |
| Soft neutral | #F7F8F8 | Sidebar, table headers and hover backgrounds |
| Ink | #19232D | Titles, body and values |
| Secondary | #53616D | Help, metadata and secondary navigation |
| Divider | #DFE4E7 | Decorative separators only |
| Control edge | #78848E | Input outlines on white |
| Deep blue | #174A78 | Primary actions, links and focus outlines |
| Selection | #EAF1F7 | Active row with deep blue text and a leading rule |
| Success / attention / error | #176649 / #875000 / #A3312A | Pair with text and a distinct icon |

Use white text on filled blue actions. Use a 2 px offset focus outline. Reserve semantic colors for meaningful states. Charts start with blue and gray, with direct labels or line patterns for distinction. Avoid decorative gradients, floating panels, colorful icon tiles and repeated status pills.

| Typeface | Size / line height | Weight | Role |
| --- | --- | --- | --- |
| Geist Sans | 26 / 34 px | 600 | Single page title |
| Geist Sans | 17 / 24 px | 600 | Section heading |
| Geist Sans | 14 / 21 px | 400 | Body and table values |
| Geist Sans | 14 / 20 px | 500 | Navigation, labels and buttons |
| Geist Sans | 13 / 18 px | 400 | Supporting details |
| Geist Mono | 13 / 20 px | 400 | SQL, schema identifiers and logs |

Use tabular figures for comparable numbers. Keep normal letter spacing except for a slight tightening on page titles. Compare Geist Sans with IBM Plex Sans on the same real table and form before locking the choice. Check 0/O, 1/l/I, decimal alignment, long names and Windows rendering at 100% and 125%. Keep Geist by default to avoid a new dependency.

Use a 232 px rail, 56 px header, 32 px desktop gutters, 24 px section spacing, 16 px form gaps, 40 px controls and 44 px table rows. Use 6 px control corners and 8 px panel corners. Reserve shadows for overlays. Use consistent 16–18 px Lucide icons. At tablet widths collapse the rail and wrap actions. On phones use a drawer, stacked fields, 44 px touch targets and horizontal scrolling confined to the table. Keep keyboard focus visible above any sticky controls.

## Rollout and acceptance

| Order | Work | Exit condition |
| --- | --- | --- |
| 1. Baseline | Capture Home, Sources, preview, import failure and a dense report. Inventory current actions, permissions and backend fields. | Every existing path has a destination in the redesign. Record baseline task time and errors. |
| 2. Prototype | Draw empty, populated and failed imports plus a returning user's Home. Test both font options on identical content. | Users can identify the source, destination and effect before committing. |
| 3. Foundation | Update apps/web/src/app/globals.css, layout.tsx and shared UI controls. Replace hard-coded color and size overrides in WorkflowRail and StageHeader. | Shared controls pass keyboard, contrast and zoom checks. Preserve sidebar customization, history and search. |
| 4. Pilot | Update SourceStage and HomeDashboard. Lead Home with recent projects and one primary action. Surface failed jobs and actionable alerts before routine activity. | Upload, connector preview, import, sample data, vision and joins still work. No stale previews or duplicate imports in tests. |
| 5. Expand | Apply the proven patterns to discovery, profiling, refinement, reports, training, deployment and monitoring. Keep complex canvases full width. | Review screenshots and task results stage by stage before removing legacy styles. |

### Release checks

- Test 390, 768, 1280 and 1440 px widths, 200% zoom, keyboard-only navigation, focus return, screen reader table headings and announced progress. Target WCAG 2.2 AA, including 4.5:1 normal text and 3:1 essential control boundaries.
- Exercise empty, loading, stale, offline, permission-denied and partial-result states. Include long project names, wide tables, missing counts and large numbers. Never turn unknown values into zero or a green status.
- Run a proposed five-person usability pilot with people who import data. Ask each to preview a table, explain what will change, import it, verify the result and recover from a failed preview. Target at least four unassisted completions and zero wrong-destination imports. Investigate every misunderstanding of snapshot versus sync before rollout.
- Compare time to a verified import, failure recovery and abandonment with the baseline. Track outcomes without recording raw queries, credentials or sample rows.
