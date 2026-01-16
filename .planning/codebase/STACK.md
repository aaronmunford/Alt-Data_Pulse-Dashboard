# Technology Stack

**Analysis Date:** 2026-01-16

## Languages

**Primary:**
- Python 3.x - All application code (ETL, ML, dashboards)

**Secondary:**
- SQL - BigQuery queries

## Runtime

**Environment:**
- Python 3.x (no `.python-version` specified)
- No browser runtime (server-side dashboards)

**Package Manager:**
- pip with `requirements.txt`
- No lockfile (versions loosely pinned)

## Frameworks

**Core:**
- Plotly Dash 2.14.0+ - Primary UI framework (`dash_app/app.py`)
- Dash Bootstrap Components 1.5.0+ - Layout and styling
- Streamlit - Legacy UI (`dashboard/app.py`)

**Data Processing:**
- Pandas - Data manipulation and CSV handling
- NumPy - Numerical computing
- SciPy - Statistical functions
- Statsmodels - Statistical modeling

**Machine Learning:**
- scikit-learn - LinearRegression for revenue prediction (`ingest/predictor.py`)

**Charting:**
- Plotly - Interactive time-series and financial charts (`dash_app/charts.py`)
- Altair - Declarative visualization (legacy Streamlit)

**Build/Dev:**
- python-dotenv - Environment variable management

## Key Dependencies

**Critical:**
- `dash>=2.14.0` - Dashboard framework
- `pandas` - Core data manipulation
- `scikit-learn` - ML model (LinearRegression, r2_score)
- `deweydatapy` - Dewey Data API client for alternative data

**Infrastructure:**
- `google-cloud-storage` - GCS bucket operations
- `google-cloud-bigquery` - Data warehouse integration
- `db-dtypes` - BigQuery-specific data types

**Data Fetching:**
- `yfinance` - Stock price data (SBUX, CMG, MCD, DPZ, TGT)
- `pandas-datareader` - FRED macro data (US retail sales)
- `pyarrow` - Arrow columnar format support

**Optional/Enterprise:**
- `refinitiv-data` - LSEG Workspace API (consensus estimates, news)
- `wrds` - Wharton Research Data Services (Revelio Labs hiring data)

**Utilities:**
- `beautifulsoup4` - HTML parsing for news content
- `requests` - HTTP library (used in news client)

## Configuration

**Environment:**
- `.env` files with `python-dotenv`
- Required: `DEWEY_API_KEY`, `GCP_PROJECT_ID`, `BQ_DATASET_ID`, `GCS_BUCKET_NAME`
- Optional: `LSEG_APP_KEY`, `WRDS_USERNAME`, `LSEG_CACHE_TTL_MINUTES`

**Build:**
- `requirements.txt` - Python dependencies
- No build step (pure Python)

## Platform Requirements

**Development:**
- Any platform with Python 3.x
- Optional: LSEG Workspace Desktop for live consensus data
- Optional: WRDS account for Revelio Labs hiring data

**Production:**
- Runs as Python process on localhost:8050 (Dash)
- Single worker process recommended (singleton predictor)
- Cloud: GCS/BigQuery integration requires service account

---

*Stack analysis: 2026-01-16*
*Update after major dependency changes*
