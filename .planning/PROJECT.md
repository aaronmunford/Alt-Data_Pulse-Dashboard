# Alt-Data Pulse Dashboard

## What This Is

A hedge fund-grade quantitative signal platform for QSR equities. Fuses alternative data (credit card spend, foot traffic, app engagement, hiring) with Wall Street consensus to generate "Beat/Miss" trade signals ahead of earnings.

## Core Value

Surface revenue momentum before earnings announcements using real-world behavioral signals — giving traders actionable deltas vs consensus.

## Requirements

### Validated

- ✓ Revenue prediction from Consumer Edge spend + Advan traffic — existing
- ✓ Wall Street consensus integration (LSEG/Refinitiv) with caching — existing
- ✓ KPI cards: revenue proxy, consensus, delta %, signal strength — existing
- ✓ Time-series charts: foot traffic, ticket size, app engagement — existing
- ✓ News panel with brand-filtered LSEG headlines — existing
- ✓ Bloomberg Terminal-style dark theme — existing
- ✓ CSV export with date filtering — existing
- ✓ Auto-refresh with configurable intervals — existing
- ✓ ETL pipeline: Dewey → GCS → BigQuery → local CSV — existing
- ✓ Brand coverage: SBUX, MCD, CMG, DPZ, DNKN, and others — existing

### Active

- [ ] Load LinkUp job records from GCS bucket `raw-data-2025/linkup_job_records/`
- [ ] Process parquet files and filter by QSR brands
- [ ] Calculate hiring metrics: job posting volume, hiring velocity, role breakdown
- [ ] Classify job titles into categories (Store Ops, Corporate, Tech)
- [ ] Add hiring signals as features in RevenuePredictor model
- [ ] Create hiring dashboard charts (volume trends, velocity, category mix)
- [ ] Integrate hiring panel into main dashboard UI

### Out of Scope

- Real-time streaming data — batch refresh is sufficient for earnings plays
- Non-QSR verticals — focus on current brand coverage first
- Mobile app — web dashboard only

## Context

**Data Source:**
- LinkUp job records stored in GCS: `gs://raw-data-2025/linkup_job_records/`
- Format: Snappy-compressed parquet files (`job-records_*.snappy.parquet`)
- Created: Jan 15, 2026

**Existing Infrastructure:**
- `ingest/fetch_hiring.py` — partial hiring integration exists
- `ingest/job_taxonomy.py` — job title classifier exists
- `ingest/predictor.py` — model already supports optional hiring features
- `dash_app/charts.py` — hiring chart builders may exist

**Signal Hypothesis:**
Hiring velocity (acceleration/deceleration in job postings) may be a leading indicator of revenue momentum — companies staff up before growth and cut back before slowdowns.

## Constraints

- **Data**: Must use existing GCS bucket and parquet format
- **Stack**: Python, Pandas, Plotly Dash (match existing patterns)
- **Architecture**: Follow existing layered approach (ingest → predictor → dashboard)

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Use parquet directly from GCS | Data already in bucket, no need to re-download via Dewey | — Pending |
| Classify jobs into 3 categories | Store Ops vs Corporate vs Tech provides actionable hiring signal breakdown | — Pending |

---
*Last updated: 2026-01-16 after initialization*
