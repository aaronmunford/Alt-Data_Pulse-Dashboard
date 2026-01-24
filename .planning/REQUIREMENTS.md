# Requirements: Alt-Data Pulse Dashboard v2.0

**Defined:** 2026-01-22
**Core Value:** Surface revenue momentum before earnings announcements through real-time news and sentiment analysis integrated with existing alt-data signals.

---

## v2.0 Requirements

### News Ingestion (NEWS)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| NEWS-01 | User can view streaming news from LSEG/Refinitiv filtered by QSR brands | v2.0 | WebSocket streaming, brand filtering |
| NEWS-02 | System ingests RavenPack sentiment data via WRDS batch | v2.0 | `ravenpack_trial` via PostgreSQL (`wrds` library) |
| NEWS-03 | News items display source attribution and timestamp | v2.0 | Drill-down to source articles |

### Sentiment Scoring (SENT)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| SENT-01 | User can view sentiment score (-100 to +100) for each QSR brand | v2.0 | Normalized across sources |
| SENT-02 | User can view historical sentiment trends (24h, 1w, 1m sparklines) | v2.0 | Per-brand aggregation |
| SENT-03 | System aggregates sentiment by brand/ticker across all sources | v2.0 | Weighted by source reliability |
| SENT-04 | System supports 41-bin granular sentiment from RavenPack | v2.0 | Native RavenPack scale |

### Social Sentiment (SOCL)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| SOCL-01 | System ingests Reddit sentiment via PRAW | v2.0 | r/stocks, r/wallstreetbets, QSR subreddits |
| SOCL-02 | System ingests StockTwits ticker-specific sentiment | v2.0 | Cashtag filtering |
| SOCL-04 | User can filter dashboard by sentiment source | v2.0 | Toggle LSEG, RavenPack, Social |

### Alert System (ALRT)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| ALRT-01 | User receives email alerts when sentiment drops significantly | v2.0 | Gmail SMTP (Google Cloud) |
| ALRT-02 | User sees in-dashboard notifications for sentiment spikes | v2.0 | Real-time WebSocket push |
| ALRT-03 | System limits alerts to prevent fatigue | v2.0 | <5 alerts/day threshold |

### Dashboard UI (DASH)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| DASH-01 | User can view sentiment gauge widget | v2.0 | Per-brand and aggregate |
| DASH-02 | User can view news feed panel with sentiment badges | v2.0 | Color-coded sentiment indicators |
| DASH-03 | User can drill-down from sentiment score to underlying articles | v2.0 | Source attribution |
| DASH-04 | Sentiment indicators appear throughout existing charts | v2.0 | Bloomberg Terminal-style integration |

### Predictor Integration (PRED)

| ID | Requirement | Priority | Notes |
|----|-------------|----------|-------|
| PRED-01 | Predictor model includes sentiment as optional feature | v2.0 | Feature flag toggle |
| PRED-02 | User can view sentiment + alt-data divergence signals | v2.0 | Flag when sentiment vs traffic/spend conflict |
| PRED-03 | User can backtest sentiment-based trading rules | v2.0 | Historical sentiment archive |

---

## v2.1 Deferred

| ID | Feature | Reason |
|----|---------|--------|
| SOCL-03 | Twitter/X sentiment ingestion | No WRDS subscription; official API $5k/month |
| DEFER-01 | Custom alert rules | v2.0 focuses on sensible defaults first |
| DEFER-02 | AI-summarized context for sentiment spikes | v2.0 focuses on core sentiment first |
| DEFER-03 | Sarcasm detection for social sentiment | NLP limitations; provide drill-down instead |
| DEFER-04 | Sentiment-only trade signals | ~5% causality; requires multi-source validation |

---

## Out of Scope

- Binary sentiment (use 41-bin or 5-tier scale)
- >5 alerts/day (causes alert fatigue)
- Twitter/X scraping without official API
- Real-time sentiment for non-QSR tickers

---

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| NEWS-01 | Phase 5 | Complete |
| NEWS-02 | Phase 6 | Pending |
| NEWS-03 | Phase 5 | Complete |
| SENT-01 | Phase 6 | Pending |
| SENT-02 | Phase 6 | Pending |
| SENT-03 | Phase 6 | Pending |
| SENT-04 | Phase 6 | Pending |
| SOCL-01 | Phase 7 | Pending |
| SOCL-02 | Phase 7 | Pending |
| SOCL-03 | — | Deferred |
| SOCL-04 | Phase 7 | Pending |
| ALRT-01 | Phase 8 | Pending |
| ALRT-02 | Phase 8 | Pending |
| ALRT-03 | Phase 8 | Pending |
| DASH-01 | Phase 10 | Pending |
| DASH-02 | Phase 10 | Pending |
| DASH-03 | Phase 10 | Pending |
| DASH-04 | Phase 10 | Pending |
| PRED-01 | Phase 9 | Pending |
| PRED-02 | Phase 9 | Pending |
| PRED-03 | Phase 9 | Pending |

**Coverage:**
- v2.0 requirements: 20 total
- Mapped to phases: 20 ✓
- Deferred to v2.1: 5

---
*Created: 2026-01-22*
