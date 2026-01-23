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
- ✓ LinkUp job records loaded via Dewey Ticker Analytics API — milestone 2026-01-21
- ✓ Hiring metrics: job posting volume, hiring velocity, store_ops_pct — milestone 2026-01-21
- ✓ Job title classification (Store Ops, Corporate, Tech) — milestone 2026-01-21
- ✓ Hiring signals integrated as predictor features — milestone 2026-01-21
- ✓ Hiring dashboard: 6 charts + LinkedIn-style KPIs — milestone 2026-01-21
- ✓ Automated revenue from WRDS Compustat (replaces hardcoded) — milestone 2026-01-21

### Active

**Milestone v2.0: Real-time News & Sentiment**

- [ ] Stream live news from multiple sources (LSEG/Refinitiv, RavenPack via WRDS)
- [ ] Integrate social sentiment (Twitter/X, Reddit, StockTwits)
- [ ] Use pre-scored sentiment from providers (RavenPack, Refinitiv)
- [ ] Add sentiment as predictor feature in revenue model
- [ ] Integrate sentiment indicators throughout dashboard UI (badges, inline with charts)
- [ ] Build WebSocket infrastructure for streaming updates
- [ ] Create alert system: in-dashboard notifications + email
- [ ] Filter by brand-specific news, sector trends, and earnings mentions
- [ ] Success metric: Sentiment shifts lead price moves

### Out of Scope

- Real-time streaming data — batch refresh is sufficient for earnings plays
- Non-QSR verticals — focus on current brand coverage first
- Mobile app — web dashboard only

## Current Milestone: v2.0 Real-time News & Sentiment

**Goal:** Add streaming news and sentiment analysis as a leading indicator for price movements, integrated throughout the dashboard with real-time alerts.

**Target features:**
- Multi-source news aggregation (LSEG/Refinitiv, RavenPack, social)
- Pre-scored sentiment from providers
- WebSocket streaming infrastructure
- Sentiment badges integrated throughout UI
- In-dashboard + email alerts on sentiment spikes
- Sentiment as predictor feature

## Context

**Data Sources:**
- LinkUp job records stored in GCS: `gs://raw-data-2025/linkup_job_records/`
- LSEG/Refinitiv: Real-time news API (existing integration for headlines)
- RavenPack via WRDS: Pre-scored sentiment (`ravenpack_trial` subscription, PostgreSQL via `wrds` library)
- Twitter/X: ❌ Not available (no WRDS subscription, official API $5k/month)
- Reddit: API access via PRAW (r/stocks, brand mentions)
- StockTwits: Ticker-specific social sentiment

**Existing Infrastructure:**
- `ingest/fetch_consensus.py` — LSEG Refinitiv integration exists
- `ingest/predictor.py` — model supports optional features
- `dash_app/app.py` — news panel exists (brand-filtered LSEG headlines)
- `dash_app/charts.py` — chart builders exist

**Signal Hypothesis (News/Sentiment):**
Social sentiment and news flow shifts often precede stock price movements by hours to days. Aggregating multiple sources and filtering for QSR brands should surface actionable signals before earnings.

## Constraints

- **Data**: Must use existing GCS bucket and parquet format
- **Stack**: Python, Pandas, Plotly Dash (match existing patterns)
- **Architecture**: Follow existing layered approach (ingest → predictor → dashboard)

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Use Dewey Ticker Analytics API | Cleaner monthly aggregates vs raw parquet files; includes pre-computed metrics | ✓ Adopted |
| Classify jobs into 3 categories | Store Ops vs Corporate vs Tech provides actionable hiring signal breakdown | ✓ Adopted |
| Automate revenue from WRDS Compustat | Replaces hardcoded values; auto-refreshes quarterly | ✓ Adopted |
| Extend hiring data to Oct 2022 | Covers Starbucks fiscal Q1 (Oct-Dec) for complete training data | ✓ Adopted |
| WRDS via PostgreSQL (not REST) | WRDS uses `wrds` Python library with PostgreSQL connection | ✓ Adopted |
| RavenPack via `ravenpack_trial` | User has trial subscription on WRDS for sentiment data | ✓ Adopted |
| Gmail SMTP for alerts | Already using Google Cloud products; simpler than SendGrid/SES | ✓ Adopted |
| Defer Twitter/X sentiment | No WRDS subscription, official API $5k/month; focus on Reddit + StockTwits | ✓ Adopted |

## Potential Next Milestones

1. **Expand brand coverage** — Add WEN, YUM, QSR to dashboard (Compustat data exists)
2. **Backtesting framework** — Compare predictions vs actual earnings historically
3. **Alert system** — Email/Slack when delta exceeds threshold before earnings
4. **Model improvements** — Ensemble methods, feature importance analysis
5. **Granular job records** — Use raw LinkUp parquet for job-title-level analysis

---
*Last updated: 2026-01-22 — Milestone v2.0 Real-time News & Sentiment started*
