# Milestones

## Completed

### v1.0 LinkUp Job Records Integration

**Completed:** 2026-01-21

**Deliverables:**
- Hiring features in predictor (store_ops_pct, hiring_velocity)
- 6 hiring charts in dashboard with LinkedIn-style KPIs
- Automated Compustat revenue (replaced hardcoded values)
- 252 rows of monthly hiring data (Oct 2022 - Sep 2025)
- Job title classification into 8 categories

**Key Decisions:**
- Use Dewey Ticker Analytics API (cleaner monthly aggregates)
- Classify jobs into categories (Store Ops, Corporate, Tech, etc.)
- Automate revenue from WRDS Compustat
- Extend hiring data to Oct 2022 (Starbucks fiscal calendar)

---

## In Progress

### v2.0 Real-time News & Sentiment

**Started:** 2026-01-22
**Status:** Defining requirements

**Target Features:**
- Multi-source news aggregation (LSEG/Refinitiv, RavenPack, social)
- Pre-scored sentiment from providers
- WebSocket streaming infrastructure
- Sentiment badges integrated throughout UI
- In-dashboard + email alerts on sentiment spikes
- Sentiment as predictor feature

**Success Metric:** Sentiment shifts lead price moves
