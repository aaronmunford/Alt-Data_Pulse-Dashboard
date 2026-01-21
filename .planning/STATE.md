# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-01-16)

**Core value:** Surface revenue momentum before earnings announcements using real-world behavioral signals — giving traders actionable deltas vs consensus.
**Current focus:** Phase 3 — Predictor Integration

## Current Position

Phase: 3 of 4 (Predictor Integration)
Plan: Not started
Status: Ready to plan
Last activity: 2026-01-21 — Phase 2 complete

Progress: █████░░░░░ 50%

## Performance Metrics

**Velocity:**
- Total plans completed: 2
- Average duration: 2 min
- Total execution time: ~5 min

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| 1. GCS Data Loader | 1/1 | — | — |
| 2. Hiring Metrics | 1/1 | — | — |

**Recent Trend:**
- Last 5 plans: 01-01 ✓, 02-01 ✓
- Trend: Fast execution

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Use GCS parquet directly (no re-download via Dewey)
- Classify jobs into 8 categories (store_operations, technology, corporate, marketing, supply_chain, finance, hr, unknown)
- Static snapshot metrics (no time series) due to missing posting_date in source data
- Hiring velocity set to 0.0 placeholder until time-series data available

### Existing Infrastructure

Key files discovered during codebase mapping:
- `ingest/fetch_job_records.py` — BigQuery loader (needs GCS alternative)
- `ingest/job_taxonomy.py` — Job classifier (used successfully)
- `ingest/fetch_hiring.py` — Hiring metrics (needs GCS data source)
- `ingest/fetch_linkup_gcs.py` — GCS parquet loader (working)

### Data Artifacts

- `data/job_postings_raw.csv` — 120,939 QSR job records from GCS
- `data/job_postings_clean.csv` — Classified with job_category and seniority
- `data/hiring_metrics.csv` — Aggregate metrics by brand (static snapshot)

### Pending Todos

None.

### Blockers/Concerns

**Data Gap:** Source parquet files have no posting_date values. Cannot calculate:
- Monthly hiring trends
- Hiring velocity (MoM % change)
- Time-series analysis

**Recommendation:** Investigate LinkUp API or alternate data files with CREATED column populated before Phase 3 integration.

## Session Continuity

Last session: 2026-01-21
Stopped at: Phase 2 complete, ready to plan Phase 3
Resume file: None
