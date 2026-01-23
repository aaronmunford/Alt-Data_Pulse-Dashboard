# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-01-22)

**Core value:** Surface revenue momentum before earnings announcements using real-world behavioral signals — giving traders actionable deltas vs consensus.
**Current focus:** Milestone v2.0 Real-time News & Sentiment

## Current Position

Phase: Not started (run /gsd:create-roadmap)
Plan: —
Status: Requirements defined (21 requirements, 6 categories)
Last activity: 2026-01-23 — Requirements defined

Progress: ░░░░░░░░░░ 0%

## Milestone v2.0: Real-time News & Sentiment

**Goal:** Add streaming news and sentiment analysis as a leading indicator for price movements.

**Target Features:**
- Multi-source news aggregation (LSEG/Refinitiv, RavenPack, social)
- Pre-scored sentiment from providers
- WebSocket streaming infrastructure
- Sentiment badges integrated throughout UI
- In-dashboard + email alerts on sentiment spikes
- Sentiment as predictor feature

**Data Sources Available:**
- LSEG/Refinitiv (existing integration)
- RavenPack via WRDS
- Twitter/X firehose
- Reddit API
- StockTwits

**Success Metric:** Sentiment shifts lead price moves

## Previous Milestone Summary: v1.0 LinkUp Job Records Integration

**Completed:** 2026-01-21

| Phase | Description | Status |
|-------|-------------|--------|
| 1. GCS Data Loader | Load LinkUp data via Dewey Ticker Analytics | ✓ Complete |
| 2. Hiring Metrics | Calculate volume, velocity, category breakdown | ✓ Complete |
| 3. Predictor Integration | Add hiring signals to revenue model | ✓ Complete |
| 4. Dashboard Charts | Visualize hiring data in dashboard | ✓ Complete |

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.

### Data Artifacts

- `data/clean_hiring_monthly.csv` — 252 rows, monthly time-series (Oct 2022 - Sep 2025)
- `data/compustat_revenue.csv` — 78 quarterly revenue records for 7 brands
- `data/job_postings_raw.csv` — 120,939 QSR job records from GCS
- `data/job_postings_clean.csv` — Classified with job_category and seniority

### Key Files

- `ingest/predictor.py` — Revenue prediction model
- `ingest/fetch_consensus.py` — LSEG/Refinitiv integration
- `dash_app/app.py` — Main dashboard
- `dash_app/components/linkedin_hiring.py` — LinkedIn-style hiring panels

### Research Documents (v2.0)

- `.planning/research/SUMMARY.md` — Executive summary with roadmap implications
- `.planning/research/STACK.md` — 26KB technical stack research
- `.planning/research/ARCHITECTURE.md` — Hybrid batch+streaming patterns
- `.planning/research/FEATURES.md` — Table stakes vs differentiators
- `.planning/research/PITFALLS.md` — Common mistakes to avoid

### Pending Todos

None — starting fresh milestone.

### Blockers/Concerns

None.

## Session Continuity

Last session: 2026-01-23
Stopped at: Requirements defined, ready for roadmap
Resume file: None

## Next Steps

1. ~~`/gsd:research-project`~~ — ✓ Complete (see .planning/research/SUMMARY.md)
2. ~~`/gsd:define-requirements`~~ — ✓ Complete (21 requirements in REQUIREMENTS.md)
3. `/gsd:create-roadmap` — Create phased implementation plan
