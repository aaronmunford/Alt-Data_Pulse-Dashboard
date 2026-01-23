# Project Research Summary

**Project:** Alt-Data Pulse Dashboard - Milestone v2.0
**Domain:** Real-time News & Sentiment for QSR Equities
**Researched:** 2026-01-22
**Confidence:** HIGH

## Executive Summary

This research covers adding real-time news streaming and sentiment analysis to the existing Dash-based quantitative signal platform. The findings indicate a clear path forward using a **hybrid batch + streaming architecture** that preserves existing infrastructure while adding WebSocket-based real-time updates.

The recommended approach uses **LSEG/Refinitiv** (already integrated) as the primary news source, **RavenPack via WRDS** for institutional sentiment scoring, and **Reddit via PRAW** for social sentiment. Twitter/X should be **deferred** due to prohibitive API costs ($5k/month) and severe rate limits since the 2023 API changes.

Key risks include **sentiment overfitting** (models that backtest well but fail live), **latency arbitrage illusion** (sentiment signals arriving after price moved), and **alert fatigue** (>5 alerts/day kills effectiveness). Mitigation requires multi-source validation, realistic latency measurement, and strict alert thresholds.

## Key Findings

### Recommended Stack

**Core technologies for v2.0:**

- **WebSockets:** `websockets 12.0+` — Pure asyncio, industry standard for real-time Python
- **Sentiment:** `transformers 4.36+` with DistilBERT — 85-92% accuracy, 50ms latency
- **Fast sentiment:** `nltk 3.8.1+` with VADER — 65-75% accuracy, 5ms latency (for tweets)
- **Task scheduling:** `APScheduler 3.10+` for MVP, `Celery 5.4+` for production
- **Dashboard updates:** `dash-extensions 1.0.16+` — WebSocket component for Dash
- **Social:** `PRAW 7.7+` — Reddit API wrapper (free, well-maintained)

**What NOT to use:**
- Tweepy/Twint — Twitter/X API broken since 2023
- TextBlob alone — Only 70% accuracy for financial text
- Flask + threading — Race conditions; use FastAPI + asyncio

### Expected Features

**Table Stakes (must have):**
- Real-time news feed with sentiment scoring (-100 to +100)
- Historical sentiment trends (24h, 1w, 1m sparklines)
- Brand-level aggregation by ticker
- Drill-down to source articles
- News source filtering (toggle LSEG, RavenPack, Social)

**Differentiators:**
- Sentiment + Alt-Data Fusion — Show divergence between traffic/spend and sentiment
- Sentiment Divergence Alerts — Flag when news vs social sentiment conflict
- AI-Summarized Context — Auto-generate 2-sentence explanations for sentiment spikes

**Anti-Features to avoid:**
- Binary sentiment (use 41-bin or 5-tier scale instead)
- Sentiment-only trade signals (~5% actual causality)
- >5 alerts/day (causes alert fatigue)
- Sarcasm detection assumptions (NLP fails; provide drill-down instead)

### Architecture Approach

**Hybrid Batch + Streaming:**
- Keep existing batch ETL (Dewey → GCS → BigQuery → CSV) for historical data
- Add WebSocket streaming layer for real-time news/sentiment
- Use Redis for hot cache (latest sentiment, recent news)
- Keep CSV for cold storage (historical aggregates)

**Dash Real-Time Options:**
1. **dcc.Interval** polling (conservative) — 5min latency, current approach
2. **WebSocket + server push** (recommended) — <500ms latency
3. **Hybrid** — WebSocket for sentiment, dcc.Interval for consensus

**Major components:**
1. **Stream Integrator** — Connects to LSEG, RavenPack, Reddit APIs
2. **Sentiment Aggregator** — Normalizes sources, brand filtering, dedup
3. **Hot Cache (Redis)** — Latest scores, recent news, alert state
4. **Alert Dispatcher** — Email + in-dashboard notifications
5. **Dashboard Layer** — WebSocket callbacks + existing Dash components

### Critical Pitfalls

1. **Sentiment Overfitting** — Models fail out-of-sample; use multiple independent sources
2. **Latency Arbitrage Illusion** — Sentiment arrives after price moved; accept medium-term signal use
3. **Data Quality Gaps** — API downtime, ticker mismatches; log failures, version all scores
4. **Alert Fatigue** — >5/day kills effectiveness; use strict thresholds, weekly review
5. **Memory Leaks** — Streaming processes crash from OutOfMemory; implement TTL + max queue size

## Implications for Roadmap

Based on research, suggested phase structure:

### Phase 1: News Infrastructure
**Rationale:** Foundation needed before sentiment scoring
**Delivers:** LSEG news streaming, brand filtering, basic news panel
**Addresses:** Real-time news feed (table stakes)
**Avoids:** Latency issues by measuring end-to-end from start

### Phase 2: Sentiment Scoring
**Rationale:** Build on news infrastructure
**Delivers:** VADER + DistilBERT sentiment, historical trends
**Uses:** transformers, nltk from STACK.md
**Implements:** Sentiment aggregator component

### Phase 3: Social Integration
**Rationale:** Add social after core sentiment works
**Delivers:** Reddit sentiment via PRAW, social filtering
**Addresses:** Multi-source validation (avoids overfitting pitfall)
**Avoids:** Twitter API costs by deferring to future

### Phase 4: Alert System
**Rationale:** Alerts need reliable sentiment first
**Delivers:** Email alerts, in-dashboard notifications
**Addresses:** Alert system requirement
**Avoids:** Alert fatigue via strict thresholds

### Phase 5: Predictor Integration
**Rationale:** Integration after sentiment proven
**Delivers:** Sentiment as predictor feature, fusion with alt-data
**Implements:** Sentiment + traffic/spend divergence signals

### Phase 6: Dashboard Polish
**Rationale:** UI after all features working
**Delivers:** Sentiment badges throughout UI, sparklines, drill-downs
**Addresses:** Bloomberg Terminal-style integration

### Phase Ordering Rationale

- **News before sentiment:** Can't score sentiment without news data flowing
- **Core before social:** RavenPack/LSEG more reliable than social; prove core first
- **Alerts after scoring:** Need reliable sentiment before triggering notifications
- **Predictor last:** Integration requires stable sentiment pipeline

### Research Flags

Phases likely needing deeper research during planning:
- **Phase 3 (Social):** Reddit API rate limits, subreddit selection for QSR
- **Phase 4 (Alerts):** Email provider selection (SMTP vs SendGrid vs SES)

Phases with standard patterns (skip research-phase):
- **Phase 1 (News):** LSEG integration exists, WebSocket patterns well-documented
- **Phase 2 (Sentiment):** transformers/VADER are standard, well-documented

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | Verified with WebSearch, well-documented libraries |
| Features | HIGH | Based on Bloomberg/Refinitiv patterns, industry standard |
| Architecture | HIGH | Hybrid batch+streaming is established pattern |
| Pitfalls | HIGH | From post-mortems and experienced developer warnings |

**Overall confidence:** HIGH

### Gaps to Address

- **RavenPack via WRDS:** Need to verify exact API access and data format
- **Email provider:** Decision needed (built-in SMTP vs SendGrid vs AWS SES)
- **Redis deployment:** Single instance vs cluster for production
- **Twitter/X:** Deferred, but may revisit if API pricing changes

## Sources

### Primary (HIGH confidence)
- LSEG/Refinitiv official documentation
- RavenPack WRDS documentation
- Plotly Dash documentation
- transformers/Hugging Face documentation

### Secondary (MEDIUM confidence)
- WebSearch results for 2024-2025 best practices
- Community discussions on Plotly forums
- Reddit API (PRAW) documentation

### Tertiary (LOW confidence)
- Twitter/X API status (evolving rapidly, defer implementation)

---
*Research completed: 2026-01-22*
*Ready for roadmap: yes*
