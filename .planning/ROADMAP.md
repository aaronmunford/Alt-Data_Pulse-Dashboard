# Roadmap: Alt-Data Pulse Dashboard

## Milestones

- ✅ **v1.0 LinkUp Integration** - Phases 1-4 (shipped 2026-01-21)
- 🚧 **v2.0 Real-time News & Sentiment** - Phases 5-10 (in progress)

## Phases

<details>
<summary>✅ v1.0 LinkUp Integration (Phases 1-4) — SHIPPED 2026-01-21</summary>

### Phase 1: GCS Data Loader
**Goal**: Load LinkUp job records from GCS parquet files
**Requirements**: DATA-01, DATA-02, DATA-03
**Plans**: 1/1 complete

### Phase 2: Hiring Metrics
**Goal**: Calculate volume, velocity, category breakdown
**Requirements**: METRIC-01, METRIC-02, METRIC-03, CLASS-01, CLASS-02
**Plans**: 1/1 complete

### Phase 3: Predictor Integration
**Goal**: Add hiring signals to revenue model
**Requirements**: PRED-01, PRED-02
**Plans**: 1/1 complete

### Phase 4: Dashboard Charts
**Goal**: Visualize hiring data in dashboard
**Requirements**: DASH-01, DASH-02, DASH-03, DASH-04
**Plans**: 1/1 complete

</details>

---

### 🚧 v2.0 Real-time News & Sentiment (In Progress)

**Milestone Goal:** Add streaming news and sentiment analysis as a leading indicator for price movements, integrated throughout the dashboard with real-time alerts.

---

### Phase 5: News Infrastructure
**Goal**: Stream live LSEG news with brand filtering
**Depends on**: v1.0 complete
**Requirements**: NEWS-01, NEWS-03
**Success Criteria** (what must be TRUE):
  1. User can view live LSEG news headlines filtered by QSR brands
  2. News items show source name and publication timestamp
  3. News feed updates without manual refresh (WebSocket or polling)
**Research**: Unlikely (LSEG integration exists in fetch_consensus.py)
**Plans**: TBD

Plans:
- [ ] 05-01: TBD

---

### Phase 6: Sentiment Scoring
**Goal**: RavenPack integration + sentiment aggregation
**Depends on**: Phase 5
**Requirements**: NEWS-02, SENT-01, SENT-02, SENT-03, SENT-04
**Success Criteria** (what must be TRUE):
  1. User can view sentiment score (-100 to +100) for each brand
  2. System displays RavenPack 41-bin sentiment data
  3. User can view 24h/1w/1m sentiment trend sparklines
  4. Sentiment aggregates multiple sources per brand
**Research**: Unlikely (transformers/VADER well-documented in research)
**Plans**: TBD

Plans:
- [ ] 06-01: TBD

---

### Phase 7: Social Integration
**Goal**: Reddit, StockTwits, and Twitter/X sentiment
**Depends on**: Phase 6
**Requirements**: SOCL-01, SOCL-02, SOCL-03, SOCL-04
**Success Criteria** (what must be TRUE):
  1. System displays Reddit sentiment from r/stocks and QSR subreddits
  2. System displays StockTwits cashtag sentiment
  3. System displays Twitter/X sentiment (if API available)
  4. User can toggle sentiment sources on/off
**Research**: Likely (Reddit API rate limits, subreddit selection for QSR)
**Research topics**: PRAW rate limits, optimal subreddits, StockTwits API status, Twitter/X API pricing
**Plans**: TBD

Plans:
- [ ] 07-01: TBD

---

### Phase 8: Alert System
**Goal**: Email + in-dashboard notifications
**Depends on**: Phase 7
**Requirements**: ALRT-01, ALRT-02, ALRT-03
**Success Criteria** (what must be TRUE):
  1. User receives email when brand sentiment drops below threshold
  2. User sees in-dashboard notification for sentiment spikes
  3. System limits to <5 alerts per day per user
**Research**: Likely (email provider selection: SMTP vs SendGrid vs AWS SES)
**Research topics**: Email provider comparison, APScheduler vs Celery for alert jobs
**Plans**: TBD

Plans:
- [ ] 08-01: TBD

---

### Phase 9: Predictor Integration
**Goal**: Sentiment as model feature + divergence signals
**Depends on**: Phase 8
**Requirements**: PRED-01, PRED-02, PRED-03
**Success Criteria** (what must be TRUE):
  1. Predictor model accepts sentiment as optional feature
  2. User can view divergence signal (sentiment vs alt-data conflict)
  3. User can backtest sentiment rules on historical data
**Research**: Unlikely (existing predictor patterns in predictor.py)
**Plans**: TBD

Plans:
- [ ] 09-01: TBD

---

### Phase 10: Dashboard Polish
**Goal**: Sentiment gauge, badges, drill-downs throughout UI
**Depends on**: Phase 9
**Requirements**: DASH-01, DASH-02, DASH-03, DASH-04
**Success Criteria** (what must be TRUE):
  1. User can view sentiment gauge widget (per-brand and aggregate)
  2. News feed shows color-coded sentiment badges
  3. User can drill down from sentiment score to source articles
  4. Existing charts show inline sentiment indicators
**Research**: Unlikely (Dash patterns established in codebase)
**Plans**: TBD

Plans:
- [ ] 10-01: TBD

---

## Progress

**Execution Order:**
Phases execute in numeric order: 5 → 6 → 7 → 8 → 9 → 10

| Phase | Milestone | Plans Complete | Status | Completed |
|-------|-----------|----------------|--------|-----------|
| 1-4 | v1.0 | 4/4 | Complete | 2026-01-21 |
| 5. News Infrastructure | v2.0 | 0/? | Not started | - |
| 6. Sentiment Scoring | v2.0 | 0/? | Not started | - |
| 7. Social Integration | v2.0 | 0/? | Not started | - |
| 8. Alert System | v2.0 | 0/? | Not started | - |
| 9. Predictor Integration | v2.0 | 0/? | Not started | - |
| 10. Dashboard Polish | v2.0 | 0/? | Not started | - |

---
*Created: 2026-01-16*
*Updated: 2026-01-23 — v2.0 phases added*
