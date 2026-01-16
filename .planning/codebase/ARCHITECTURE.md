# Architecture

**Analysis Date:** 2026-01-16

## Pattern Overview

**Overall:** Layered Monolith with Modular Components

**Key Characteristics:**
- Single Python application with horizontal layers
- Data pipeline feeding dual frontends (Dash + Streamlit)
- Singleton predictor for session state
- Cache-first pattern for external APIs

## Layers

**Data Ingestion Layer (`ingest/`):**
- Purpose: ETL from external sources to local CSVs and BigQuery
- Contains: Pipeline orchestrator, data fetchers, loaders
- Depends on: External APIs (Dewey, LSEG, yfinance, FRED)
- Used by: Core logic layer

**Core Logic Layer (`ingest/predictor.py`):**
- Purpose: ML-based revenue prediction and signal generation
- Contains: RevenuePredictor class, linear regression model
- Depends on: CSV data files, LSEG client for consensus
- Used by: Presentation layer

**Presentation Layer (`dash_app/`, `dashboard/`):**
- Purpose: UI frontends for data visualization
- Contains: Dash app (primary), Streamlit app (legacy)
- Depends on: Core logic layer, chart builders
- Used by: End users

**Utilities Layer:**
- Purpose: Shared helpers and mappings
- Contains: Ticker mapping, job taxonomy, chart builders
- Depends on: Standard libraries
- Used by: All other layers

## Data Flow

**ETL Pipeline (Scheduled/Manual):**

1. Dewey API downloads raw data → GCS
2. GCS files loaded to BigQuery
3. `pipeline.py` transforms: clean by QSR brands, map fiscal quarters
4. Output to `data/*.csv` files
5. Optional: LSEG consensus/news fetched separately

**Dashboard Request:**

1. User selects brand/date range
2. Callback triggers `utils.load_brand_signal(brand)`
3. Singleton `RevenuePredictor` loaded (or reused)
4. Predictor fuses spend + traffic data
5. Linear regression predicts quarterly revenue
6. LSEG client fetches consensus (with cache/fallback)
7. Delta calculated (predicted vs consensus)
8. Signal dict returned to callback
9. Charts rendered via `charts.py` builders

**State Management:**
- File-based: Data lives in CSV files
- Singleton: RevenuePredictor instance per process
- Cache: JSON files for LSEG data with TTL

## Key Abstractions

**RevenuePredictor:**
- Purpose: Core quantitative model for revenue prediction
- Location: `ingest/predictor.py`
- Pattern: Class with lazy-loaded data, trained model
- Key methods: `predict_revenue()`, `_normalize_brand()`, `_get_fiscal_quarter()`

**LSEGConsensusClient:**
- Purpose: Wall Street consensus with cache/fallback
- Location: `ingest/lseg_client.py`
- Pattern: Circuit breaker + TTL cache
- Key methods: `get_consensus()`, `_read_cache()`, `_write_cache()`

**LSEGNewsClient:**
- Purpose: News headlines with brand filtering
- Location: `ingest/news_client.py`
- Pattern: Circuit breaker + shorter TTL (2 min)
- Key methods: `get_news()`, `_should_attempt_connection()`

**Chart Builders:**
- Purpose: Consistent Plotly chart styling
- Location: `dash_app/charts.py`
- Pattern: Factory functions with stock chart features
- Key functions: `create_traffic_chart()`, `create_ticket_chart()`, etc.

## Entry Points

**Dash Dashboard (Primary):**
- Location: `dash_app/app.py`
- Run: `python dash_app/app.py`
- URL: http://127.0.0.1:8050
- Triggers: HTTP requests, callback executions

**Streamlit Dashboard (Legacy):**
- Location: `dashboard/app.py`
- Run: `streamlit run dashboard/app.py`
- URL: http://localhost:8501

**ETL Pipeline:**
- Location: `ingest/pipeline.py`
- Run: `python ingest/pipeline.py --full --start-date 2023-01-01`
- Triggers: Manual or scheduled execution

**Data Fetchers:**
- `ingest/fetch_consensus.py` - LSEG consensus
- `ingest/fetch_hiring.py` - Job postings
- `ingest/fetch_app_data.py` - App engagement
- `ingest/fetch_traffic.py` - BigQuery traffic
- `ingest/fetch_market_data.py` - Stock prices + FRED

## Error Handling

**Strategy:** Exception catching with fallback chains

**Patterns:**
- Try live API → cache → hardcoded fallback
- Circuit breaker after N consecutive failures
- Silent degradation (dashboard shows "—" for missing data)

## Cross-Cutting Concerns

**Logging:**
- Console print statements (no structured logging)
- Warnings for missing optional data sources

**Validation:**
- Type hints throughout codebase
- `require_env()` pattern for mandatory config
- Graceful degradation for optional data

**Caching:**
- JSON files with TTL for LSEG data
- Singleton predictor for session state
- CSV files as persistent cache

---

*Architecture analysis: 2026-01-16*
*Update when major patterns change*
