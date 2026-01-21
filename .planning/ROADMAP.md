# Roadmap: LinkUp Job Records Integration

## Overview

Integrate LinkUp job records data from GCS parquet files into the Alt-Data Pulse Dashboard. This adds hiring signals (job posting volume, velocity, category breakdown) as complementary features to existing spend and traffic data for QSR revenue prediction.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3, 4): Planned milestone work
- Decimal phases (e.g., 2.1): Urgent insertions if needed

- [x] **Phase 1: GCS Data Loader** - Load LinkUp parquet files from GCS bucket
- [ ] **Phase 2: Hiring Metrics** - Calculate volume, velocity, category breakdown
- [ ] **Phase 3: Predictor Integration** - Add hiring signals to revenue model
- [ ] **Phase 4: Dashboard Charts** - Visualize hiring data in dashboard

## Phase Details

### Phase 1: GCS Data Loader
**Goal**: Load LinkUp job records from GCS parquet files and filter to QSR brands
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03
**Success Criteria** (what must be TRUE):
  1. Script can connect to GCS bucket `raw-data-2025/linkup_job_records/`
  2. Parquet files (snappy compressed) are read and decoded correctly
  3. QSR brands are filtered using existing company patterns
  4. Output CSV generated with schema: brand, company_name, job_title, city, state, posting_date, removal_date
**Research**: Unlikely (GCS + pyarrow patterns established in codebase)
**Plans**: 1 plan

Plans:
- [x] 01-01: Create GCS parquet loader function

### Phase 2: Hiring Metrics
**Goal**: Calculate hiring metrics and classify jobs by category
**Depends on**: Phase 1
**Requirements**: METRIC-01, METRIC-02, METRIC-03, CLASS-01, CLASS-02
**Success Criteria** (what must be TRUE):
  1. Job posting volume calculated by brand and month
  2. Hiring velocity (MoM % change in postings) calculated
  3. Jobs classified into Store Ops, Corporate, Tech categories
  4. Category metrics CSV generated with breakdown by brand/month
**Research**: Unlikely (job_taxonomy.py already exists with classification logic)
**Plans**: TBD

Plans:
- [x] 02-01: Classify job postings and calculate hiring metrics
- [ ] 02-02: Generate category metrics output

### Phase 3: Predictor Integration
**Goal**: Add hiring signals as features in the revenue prediction model
**Depends on**: Phase 2
**Requirements**: PRED-01, PRED-02
**Success Criteria** (what must be TRUE):
  1. RevenuePredictor loads hiring data when available
  2. Hiring features (volume, velocity) included in model
  3. Hiring-based revenue delta signal calculated
  4. Model works with and without hiring data (graceful fallback)
**Research**: Likely (need to understand existing predictor feature integration)
**Research topics**: How predictor.py handles optional features, feature normalization approach
**Plans**: TBD

Plans:
- [ ] 03-01: Add hiring feature loading to predictor
- [ ] 03-02: Integrate hiring signal into prediction output

### Phase 4: Dashboard Charts
**Goal**: Create hiring visualizations and integrate into dashboard UI
**Depends on**: Phase 3
**Requirements**: DASH-01, DASH-02, DASH-03, DASH-04
**Success Criteria** (what must be TRUE):
  1. Hiring volume trends chart displays time series by brand
  2. Hiring velocity chart shows acceleration/deceleration
  3. Category mix chart shows Store Ops vs Corporate vs Tech breakdown
  4. Hiring panel integrated into main dashboard (new tab or section)
**Research**: Unlikely (Plotly Dash patterns established in charts.py and app.py)
**Plans**: TBD

Plans:
- [ ] 04-01: Create hiring chart builder functions
- [ ] 04-02: Integrate hiring panel into dashboard layout

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. GCS Data Loader | 1/1 | Complete | 2026-01-20 |
| 2. Hiring Metrics | 1/2 | In progress | - |
| 3. Predictor Integration | 0/2 | Not started | - |
| 4. Dashboard Charts | 0/2 | Not started | - |

---
*Created: 2026-01-16*
