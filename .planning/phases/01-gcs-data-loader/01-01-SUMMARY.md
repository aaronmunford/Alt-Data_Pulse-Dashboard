# Plan 01-01 Summary: GCS Parquet Loader

## Status: Complete

## Deliverables

| Artifact | Description | Lines |
|----------|-------------|-------|
| `ingest/fetch_linkup_gcs.py` | GCS parquet loader for LinkUp job records | 261 |
| `data/job_postings_raw.csv` | QSR-filtered job records | 120,940 rows |

## What Was Built

**GCS Parquet Loader** — Reads LinkUp job records directly from GCS bucket `raw-data-2025/linkup_job_records/`, filters to QSR brands, and outputs clean CSV.

Key components:
- `fetch_linkup_from_gcs()` — Main function connecting to GCS via `storage.Client()`
- `QSR_COMPANY_PATTERNS` — 14 company name patterns for filtering
- `COMPANY_TO_BRAND` — Maps company patterns to normalized brand names (STARBUCKS, MCDONALD'S, etc.)
- `map_to_brand()` — Helper for brand normalization

Output schema: `brand, company_name, job_title, job_id, city, state, posting_date, removal_date, days_open, data_source, ingested_at`

## Data Summary

| Brand | Job Postings |
|-------|--------------|
| TACO BELL | 62,833 |
| DOMINO'S | 24,815 |
| MCDONALD'S | 13,845 |
| STARBUCKS | 7,834 |
| CHIPOTLE | 5,442 |
| WENDY'S | 2,871 |
| DUNKIN | 2,652 |
| BURGER KING | 612 |
| SUBWAY | 35 |

## Verification

- [x] Module imports without errors
- [x] Exports: `fetch_linkup_from_gcs`, `QSR_COMPANY_PATTERNS`, `COMPANY_TO_BRAND`
- [x] GCS connection via `storage.Client()` → `bucket.list_blobs()`
- [x] Parquet reading with `.snappy.parquet` filter
- [x] Brand normalization using `COMPANY_TO_BRAND` mapping
- [x] CSV output with required schema

## Issues

None.

## Decisions

None — followed plan as specified.

---
*Completed: 2026-01-20*
