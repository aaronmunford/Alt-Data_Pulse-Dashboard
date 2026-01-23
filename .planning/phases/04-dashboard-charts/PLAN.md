# Phase 4: Dashboard Charts - Implementation Plan

## Status: COMPLETE (Pre-implemented)

Phase 4 was already implemented as part of the original dashboard development. All hiring charts, KPIs, and dashboard integration were completed prior to this roadmap phase being planned.

## Overview

This phase adds hiring visualizations to the Alt-Data Pulse Dashboard, displaying LinkUp job posting data alongside existing spend/traffic metrics.

## Requirements Addressed

From ROADMAP.md:
- **DASH-01**: Hiring volume trends chart displays time series by brand ✅
- **DASH-02**: Hiring velocity chart shows acceleration/deceleration ✅
- **DASH-03**: Category mix chart shows Store Ops vs Corporate vs Tech breakdown ✅
- **DASH-04**: Hiring panel integrated into main dashboard (new section) ✅

## Implementation Summary

### 1. Chart Builder Functions (`dash_app/charts.py`)

All hiring chart functions already exist:

| Function | Purpose | Lines |
|----------|---------|-------|
| `create_employee_count_chart()` | Job posting volume over time (area chart) | ~400-450 |
| `create_job_openings_donut()` | New vs closed/filled postings donut | ~450-500 |
| `create_hiring_flow_chart()` | Inflows vs outflows bar chart | ~500-550 |
| `create_hiring_velocity_chart()` | MoM % change velocity bars | ~550-600 |
| `create_category_breakdown_chart()` | Stacked bar by job category | ~600-650 |
| `create_tech_hiring_index_chart()` | Tech hiring as % of total | ~650-700 |

### 2. Dashboard Layout Integration (`dash_app/app.py`)

Hiring section fully integrated:

| Component | Lines | Description |
|-----------|-------|-------------|
| Section Header | 586-615 | "Hiring Insights" with LinkUp attribution |
| Total Job Postings Panel | 617-700 | Large KPI + area chart (8 columns) |
| Job Activity Donut | 701-730 | Donut chart (4 columns) |
| Hiring Flow Chart | 738-797 | New vs closed postings |
| Hiring Velocity Chart | 798-857 | MoM velocity bars |
| Category Breakdown Chart | 865-924 | Store Ops/Corporate/Tech breakdown |
| Tech Hiring Index Chart | 925-985 | Tech % of total postings |

### 3. KPIs Displayed

LinkedIn-style inline KPIs:
- **Total active job postings** (large number)
- **6-month growth** (% with arrow)
- **1-year growth** (% with arrow)
- **2-year growth** (% with arrow)
- **Trend indicator** (Expanding/Contracting/Stable)
- **Latest inflows/outflows** (New vs Closed counts)
- **Velocity average** (Average MoM %)
- **Store Ops %** and **Tech %** (category breakdown)

### 4. Data Flow

```
data/clean_hiring_monthly.csv
        ↓
ingest/predictor.py → get_hiring_trend_data(brand)
        ↓
dash_app/utils.py → load_brand_hiring_data(brand)
        ↓
dash_app/app.py → update_dashboard() callback
        ↓
dash_app/charts.py → create_*_chart() functions
```

### 5. Fullscreen Support

All hiring charts support fullscreen mode via:
- Button click (⛶ icon)
- Double-click on chart

## Verification

To verify Phase 4 is working:

```bash
cd /Users/aaron/Desktop/VScode/Alt-Data_Pulse-Dashboard
streamlit run dash_app/app.py  # or: python dash_app/app.py
```

Navigate to http://localhost:8050 and:
1. Scroll to "Hiring Insights" section
2. Verify Total Job Postings panel shows data
3. Verify all 6 hiring charts render
4. Test fullscreen mode on each chart
5. Switch brands and verify data updates

## Notes

- Category breakdown requires `data/job_postings_clean.csv` with classified jobs
- If classified data unavailable, shows "Awaiting data" placeholder
- LinkUp Ticker Analytics data starts Oct 2022 to cover Starbucks fiscal calendar
- All charts follow Bloomberg Terminal dark theme styling

## Completion

Phase 4 was pre-implemented and verified complete as of 2026-01-21.
