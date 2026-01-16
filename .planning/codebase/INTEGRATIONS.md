# External Integrations

**Analysis Date:** 2026-01-16

## APIs & External Services

**Dewey Data - Multi-source Alternative Data Aggregator:**
- Purpose: Consumer Edge spend, Advan traffic, LinkUp jobs, Similarweb app engagement
- SDK/Client: `deweydatapy` - `ingest/pipeline.py`
- Auth: `DEWEY_API_KEY` environment variable
- Integration Points:
  - Consumer Edge (spend): `ingest/pipeline.py` - `CONSUMER_EDGE_URL`
  - Advan (traffic): `ingest/pipeline.py` - `ADVAN_URL`
  - LinkUp (jobs): `ingest/pipeline.py` - `LINKUP_URL`
  - Similarweb (apps): `ingest/fetch_app_data.py` - `SIMILARWEB_APP_URL`

**LSEG Workspace (Refinitiv) - Wall Street Consensus:**
- Purpose: Revenue estimates, EPS consensus, analyst forecasts, news
- SDK/Client: `refinitiv-data` (optional) - `ingest/lseg_client.py`
- Auth: `LSEG_APP_KEY` or local Workspace session
- Integration Points:
  - Consensus client: `ingest/lseg_client.py`
  - News client: `ingest/news_client.py`
- Caching: JSON files with TTL (15 min consensus, 2 min news)
- Circuit Breaker: 5 min suspension after 3 failures

**yfinance - Stock Price Data:**
- Purpose: Stock prices for market correlation (SBUX, CMG, MCD, DPZ, TGT)
- SDK/Client: `yfinance` - `ingest/fetch_market_data.py`
- Auth: None (free, public)
- Output: `data/market_data_stocks.csv`

**FRED API - Macro Economic Data:**
- Purpose: US retail sales (RSFSXMV series) for YoY context
- SDK/Client: `pandas-datareader` - `ingest/fetch_market_data.py`
- Auth: None (free, public)
- Output: `data/market_data_retail_sales.csv`

**WRDS (Wharton Research Data Services):**
- Purpose: Revelio Labs headcount data (institutional access)
- SDK/Client: `wrds` - `ingest/fetch_hiring.py`
- Auth: `WRDS_USERNAME` (requires institutional account)

## Data Storage

**Google Cloud Storage (GCS):**
- Purpose: Raw data staging from Dewey
- Config: `GCS_BUCKET_NAME` environment variable
- Client: `google-cloud-storage`

**BigQuery:**
- Purpose: Data warehouse for transformed data
- Config: `GCP_PROJECT_ID`, `BQ_DATASET_ID`
- Client: `google-cloud-bigquery`
- Default dataset: `alternative_data`

**Local CSV Cache:**
- Location: `data/` directory (gitignored)
- Files:
  - `clean_spend_daily.csv` - Consumer Edge spend
  - `clean_traffic_daily.csv` - Advan foot traffic
  - `clean_app_daily.csv` - App engagement
  - `clean_hiring_monthly.csv` - Job posting aggregates
  - `job_postings_clean.csv` - Classified job records
  - `market_data_stocks.csv` - Stock prices
  - `market_data_retail_sales.csv` - FRED retail sales
  - `consensus_cache.json` - Cached LSEG consensus
  - `news_cache.json` - Cached LSEG news

## Authentication & Identity

**Auth Provider:**
- None (internal tool, no user authentication)
- All authentication is service-to-service via API keys

## Monitoring & Observability

**Error Tracking:**
- None configured
- Console logging only

**Logs:**
- stdout/stderr (print statements)
- No structured logging framework

## CI/CD & Deployment

**Hosting:**
- Local development: `python dash_app/app.py` (localhost:8050)
- No cloud deployment configuration

**CI Pipeline:**
- None configured
- No GitHub Actions or similar

## Environment Configuration

**Development:**
- Required: `.env` file with API keys (copy from `.env.example`)
- Secrets: `DEWEY_API_KEY`, `GCP_PROJECT_ID`, `BQ_DATASET_ID`, `GCS_BUCKET_NAME`
- Optional: `LSEG_APP_KEY`, `WRDS_USERNAME`

**Production:**
- Not deployed (portfolio/demo project)

## Data Flow Summary

```
External Sources:
├─ Dewey Data API → GCS → BigQuery → local CSVs
├─ LSEG Workspace → cache JSON files
├─ yfinance → market_data_stocks.csv
└─ FRED API → market_data_retail_sales.csv

Processing:
├─ RevenuePredictor (ingest/predictor.py)
│  └─ Fuses all signals → beat/miss prediction
└─ Dashboard (dash_app/app.py)
   └─ Renders KPIs, charts, news
```

---

*Integration audit: 2026-01-16*
*Update when adding/removing external services*
