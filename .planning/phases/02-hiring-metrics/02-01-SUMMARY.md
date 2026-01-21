---
phase: 02-hiring-metrics
plan: 01
subsystem: data-processing
tags: [job-classification, hiring-metrics, pandas, job-taxonomy]

# Dependency graph
requires:
  - phase: 01-gcs-data-loader
    provides: "job_postings_raw.csv with 120,939 QSR job records"
provides:
  - "Classified job postings with category and seniority columns"
  - "Aggregate hiring metrics by brand with category breakdown"
affects: [03-predictor-integration, 04-dashboard-charts]

# Tech tracking
tech-stack:
  added: []
  patterns: ["job title classification via keyword matching"]

key-files:
  created:
    - data/job_postings_clean.csv
    - data/hiring_metrics.csv
  modified: []

key-decisions:
  - "Use static snapshot metrics (no time series) due to missing posting_date in source data"
  - "Set hiring_velocity to 0.0 as placeholder until time-series data available"

patterns-established:
  - "Job taxonomy classification via ingest/job_taxonomy.py CLI"
  - "Category columns: store_operations, technology, corporate, marketing, supply_chain, finance, hr, unknown"

# Metrics
duration: 2min
completed: 2026-01-21
---

# Phase 2 Plan 01: Classify Job Postings and Calculate Hiring Metrics Summary

**Classified 120,939 job postings into 8 categories and generated aggregate hiring metrics by brand**

## Performance

- **Duration:** 2 min
- **Started:** 2026-01-21T01:37:40Z
- **Completed:** 2026-01-21T01:40:20Z
- **Tasks:** 2
- **Files created:** 2

## Accomplishments

- Classified all 120,939 job postings using job_taxonomy.py
- Added job_category column (store_operations: 84%, unknown: 9%, supply_chain: 6%, etc.)
- Added seniority column (mid: 35%, entry: 28%, unknown: 21%, senior: 14%, executive: 1%)
- Generated hiring_metrics.csv with category breakdown for 9 QSR brands
- All 9 expected brands present in metrics output

## Task Commits

Note: Data files (*.csv) are gitignored per project conventions. No code changes were required as existing job_taxonomy.py was used.

1. **Task 1: Classify job postings** - (data artifact, not committed)
2. **Task 2: Calculate monthly hiring metrics** - (data artifact, not committed)

## Files Created/Modified

- `data/job_postings_clean.csv` - Classified job records with job_category, seniority, is_tech_innovation, is_sustainability, normalized_title columns (120,939 rows)
- `data/hiring_metrics.csv` - Aggregate metrics by brand with category counts, percentages, and hiring_velocity placeholder (9 rows)

## Decisions Made

1. **Static snapshot instead of time series** - Source parquet data from GCS has no posting_date values populated. All 120,939 records have NULL posting_date. Created aggregate metrics without monthly breakdown.

2. **Hiring velocity set to 0.0** - Cannot calculate MoM % change without time-series data. Set to 0.0 as placeholder for schema compatibility.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Adapted to missing posting_date data**

- **Found during:** Task 2 (Calculate monthly hiring metrics)
- **Issue:** Source parquet files from GCS have no CREATED/posting_date values. All 120,939 job records have NULL posting_date. Cannot calculate monthly aggregation or hiring velocity.
- **Fix:** Created aggregate (non-time-series) metrics by brand. Used current month as snapshot date. Set hiring_velocity to 0.0 placeholder.
- **Files modified:** data/hiring_metrics.csv (structure adapted)
- **Verification:** hiring_metrics.csv created with expected schema, all 9 brands present
- **Impact:** Time-series hiring velocity will require re-ingesting data with actual posting dates from LinkUp source

---

**Total deviations:** 1 auto-fixed (blocking issue with data)
**Impact on plan:** Partial completion. Classification complete. Time-series metrics not possible with current data source. Future work needed to obtain posting dates.

## Issues Encountered

- **Missing posting_date in source data:** The LinkUp parquet files in GCS do not have CREATED column populated. This is a data source issue, not a code bug. The fetch_linkup_gcs.py loader attempted to map CREATED to posting_date but the source data was empty.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

**Ready with caveats:**
- job_postings_clean.csv is fully usable for classification-based analysis
- hiring_metrics.csv provides static category breakdown by brand
- Hiring velocity (MoM %) is NOT functional - requires time-series data

**Blocker for full functionality:**
- Need to obtain job posting dates from LinkUp data source
- May require re-ingesting from a different data endpoint or file format
- Recommend investigating LinkUp API or alternate parquet files with CREATED column populated

---
*Phase: 02-hiring-metrics*
*Completed: 2026-01-21*
