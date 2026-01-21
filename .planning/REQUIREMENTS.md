# Requirements: LinkUp Job Records Integration

## Scope

**Milestone:** v1.1 — LinkUp Hiring Data Integration
**Goal:** Integrate LinkUp job records from GCS to provide hiring signals for QSR revenue prediction and dashboard visualization.

## Requirements

### Data Ingestion (DATA)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| DATA-01 | Load LinkUp job records from GCS bucket `raw-data-2025/linkup_job_records/` | v1 | Parquet files with snappy compression |
| DATA-02 | Process parquet files and filter by QSR brands | v1 | Use existing brand mappings |
| DATA-03 | Handle schema mapping (COMPANY_NAME, TITLE, CREATED, DELETE_DATE, STATE, CITY) | v1 | Per data dictionary |

### Hiring Metrics (METRIC)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| METRIC-01 | Calculate job posting volume by brand and time period | v1 | Monthly aggregation |
| METRIC-02 | Calculate hiring velocity (acceleration/deceleration) | v1 | MoM % change |
| METRIC-03 | Calculate role breakdown by category | v1 | Store Ops, Corporate, Tech |

### Job Classification (CLASS)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| CLASS-01 | Classify job titles into categories (Store Ops, Corporate, Tech) | v1 | Use existing job_taxonomy.py |
| CLASS-02 | Extract seniority level from job titles | v1 | Executive, Senior, Mid, Entry |

### Predictor Integration (PRED)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| PRED-01 | Add hiring signals as features in RevenuePredictor model | v1 | Optional feature flag |
| PRED-02 | Calculate hiring-based revenue delta signal | v1 | Complement spend/traffic signals |

### Dashboard Visualization (DASH)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| DASH-01 | Create hiring volume trends chart | v1 | Time series by brand |
| DASH-02 | Create hiring velocity chart | v1 | Show acceleration/deceleration |
| DASH-03 | Create category mix chart | v1 | Store Ops vs Corporate vs Tech |
| DASH-04 | Integrate hiring panel into main dashboard UI | v1 | New tab or section |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Phase 1 | Complete |
| DATA-02 | Phase 1 | Complete |
| DATA-03 | Phase 1 | Complete |
| METRIC-01 | Phase 2 | Complete |
| METRIC-02 | Phase 2 | Partial (no dates in source) |
| METRIC-03 | Phase 2 | Complete |
| CLASS-01 | Phase 2 | Complete |
| CLASS-02 | Phase 2 | Complete |
| PRED-01 | Phase 3 | Pending |
| PRED-02 | Phase 3 | Pending |
| DASH-01 | Phase 4 | Pending |
| DASH-02 | Phase 4 | Pending |
| DASH-03 | Phase 4 | Pending |
| DASH-04 | Phase 4 | Pending |

**Coverage:**
- v1 requirements: 14 total
- Mapped to phases: 14 ✓
- Unmapped: 0

---
*Created: 2026-01-16*
