# Phase 03-01 Summary: Predictor Integration

**Completed:** 2026-01-21
**Duration:** ~10 min
**Status:** Complete

## What Was Done

### Task 1: Transform hiring data to predictor schema
- Fetched LinkUp Ticker Analytics data via Dewey API (33 files, 74.71 MB)
- Processed 7.1M rows into 231 QSR brand-monthly records
- Merged with Phase 2 category mix percentages (store_operations_pct, corporate_pct, etc.)
- Created `data/clean_hiring_monthly.csv` with full predictor-compatible schema

**Data coverage:**
- Brands: BURGER KING, CHIPOTLE, DOMINO'S, MCDONALD'S, STARBUCKS, TACO BELL, WENDY'S
- Date range: 2023-01-01 to 2025-09-01 (33 months)

### Task 2: Add category mix features to predictor
- Updated `_get_quarterly_hiring_metrics()` to extract store_operations_pct, corporate_pct, technology_pct
- Added `store_ops_pct` to training records when hiring metrics available
- Updated feature selection logic to include `store_ops_pct` as additional feature
- Updated `predict_revenue()` to inject store_ops_pct for prediction

### Task 3: Test predictor with hiring features
- Verified hiring data loads correctly (231 rows, 21 columns)
- Tested predictions for STARBUCKS, MCDONALD'S, CHIPOTLE
- Verified graceful fallback works when hiring data missing

## Results

| Brand | Features Used | R² |
|-------|--------------|-----|
| STARBUCKS | spend, visits, retail_yoy | 0.628 |
| MCDONALD'S | spend, visits, hiring_velocity, retail_yoy, **store_ops_pct** | 0.892 |
| CHIPOTLE | spend, visits, hiring_velocity, retail_yoy, **store_ops_pct** | 0.967 |

**Key insight:** McDonald's and Chipotle now use hiring features including category mix (`store_ops_pct`), showing improved model fit. Starbucks doesn't have full data overlap yet so uses base features.

## Files Modified

- `data/clean_hiring_monthly.csv` — Created (231 rows, predictor-compatible schema)
- `ingest/predictor.py` — Added category mix feature extraction and integration

## Verification

- [x] `data/clean_hiring_monthly.csv` exists with correct schema
- [x] `ingest/predictor.py` loads hiring data without errors
- [x] Model produces predictions for STARBUCKS, MCDONALD'S, CHIPOTLE
- [x] Graceful fallback works when hiring data missing

## Data Dependencies Resolved

**Before:** Phase 2 had static snapshot with hiring_velocity = 0.0 (no time dimension)
**After:** LinkUp Ticker Analytics provides monthly time-series with actual hiring velocity

## Next Phase

Phase 4: Dashboard Charts — Visualize hiring data in dashboard
