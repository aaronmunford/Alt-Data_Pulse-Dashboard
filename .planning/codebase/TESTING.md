# Testing Patterns

**Analysis Date:** 2026-01-16

## Test Framework

**Runner:**
- None configured
- No pytest, unittest, or other test framework

**Assertion Library:**
- Not applicable

**Run Commands:**
- No test commands in project

## Test File Organization

**Location:**
- No test files found
- No `tests/` directory
- No `test_*.py` or `*_test.py` files

**Current Structure:**
```
(No test directories exist)
```

## Manual Testing Patterns

**Script-based Testing:**
- CLI entry points with `if __name__ == "__main__":` blocks
- Example: `ingest/fetch_consensus.py` has `main()` function

**Debug Scripts:**
- `debug_lseg_news.py` - Manual LSEG news client debugging

**Preview Functions:**
- `preview_linkup_job_records()` in `ingest/fetch_hiring.py`
- `test_wrds_connection()` in `ingest/fetch_hiring.py`

## Coverage

**Requirements:**
- No coverage targets
- No coverage tooling configured

## Test Types

**Unit Tests:**
- Not implemented

**Integration Tests:**
- Not implemented

**E2E Tests:**
- Not implemented

## Areas Needing Tests

**High Priority:**

1. **Data Transformations** (`ingest/predictor.py`):
   - `_normalize_brand()` - brand name normalization
   - `_get_fiscal_quarter()` - fiscal calendar logic
   - Division by zero guards in delta calculation

2. **API Clients** (`ingest/lseg_client.py`, `ingest/news_client.py`):
   - Cache read/write operations
   - Circuit breaker logic
   - Fallback chain behavior

3. **Mappings** (`ingest/ticker_mapping.py`):
   - `brand_to_ticker()` - all brand lookups
   - `ticker_to_brand()` - reverse lookups
   - Edge cases for unknown brands

4. **Job Classification** (`ingest/job_taxonomy.py`):
   - `classify_job_title()` - category assignment
   - Edge cases and ambiguous titles

**Medium Priority:**

1. Fiscal quarter calculations across brands
2. CSV loading with missing/corrupt files
3. Chart builder functions
4. Dashboard data loading utilities

## Recommended Test Setup

**Framework:** pytest (Python standard for data/ML)

**Suggested Structure:**
```
tests/
├── unit/
│   ├── test_predictor.py
│   ├── test_ticker_mapping.py
│   ├── test_job_taxonomy.py
│   └── test_pipeline.py
├── integration/
│   ├── test_lseg_client.py
│   └── test_data_pipeline.py
└── fixtures/
    ├── sample_data.py
    └── mock_clients.py
```

**Dependencies to Add:**
```
pytest>=7.0.0
pytest-cov>=4.0.0
pytest-mock>=3.0.0
```

---

*Testing analysis: 2026-01-16*
*Update when test infrastructure is added*
