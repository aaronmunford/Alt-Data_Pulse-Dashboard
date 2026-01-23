# Research Documentation Index

This directory contains comprehensive research for Phase 3: Real-Time News Streaming & Sentiment Analysis

## Documents

### 1. **STACK.md** (589 lines) - Full Technical Reference
**Status:** Complete research document with 14 sections

**Contents:**
- Core Technologies table (14 libraries with versions & recommendations)
- Supporting Libraries (14 packages)
- Installation commands (copy-paste ready)
- Architecture patterns (4 diagrams)
- Implementation patterns (code examples)
- Data sources priority matrix
- Alternatives considered (3 comparison tables)
- What NOT to use (technology blacklist)
- Version compatibility matrix (14 libraries)
- Infrastructure requirements (single-server vs. distributed)
- Recommended phased implementation (5 phases)
- Open questions & decisions (10 unresolved questions)
- Cost estimates (annual breakdown)
- Comprehensive references (30+ sources)

**Read Time:** 45-60 minutes

**Best For:** Architecture decisions, detailed technical planning, reference lookup

---

### 2. **STACK-QUICK-START.md** (242 lines) - Implementation Guide
**Status:** Practical quick-reference for developers

**Contents:**
- One-line pip install command
- Key decisions table
- Architecture decision tree
- Recommended MVP (4-week plan)
- Integration points with existing code
- File structure after Phase 3
- Cost analysis
- Performance targets
- Common pitfalls to avoid
- Success criteria checklist
- Next steps

**Read Time:** 10-15 minutes

**Best For:** Getting started immediately, copying installation commands, understanding high-level approach

---

### 3. Supporting Research Documents

#### **ARCHITECTURE.md** (50K)
- Comprehensive system design
- Data flow diagrams
- Component interactions

#### **FEATURES.md** (20K)
- Feature specifications
- Use cases for each technology
- Real-world examples

#### **PITFALLS.md** (25K)
- Common mistakes and how to avoid them
- Performance considerations
- Security implications

---

## Quick Navigation

### I need to...

**Understand the high-level approach?**
→ Start with STACK-QUICK-START.md (10 min read)

**Make a specific technology decision?**
→ Go to STACK.md → Section 7 (Alternatives Considered)

**Choose a sentiment model?**
→ STACK.md → Section 7.2 (Sentiment Model Alternatives table)

**Install everything?**
→ STACK-QUICK-START.md → "What to Install" + STACK.md → Section 3

**Understand implementation phases?**
→ STACK-QUICK-START.md → "Recommended MVP Implementation" OR
→ STACK.md → Section 11 (Phased Implementation)

**See what NOT to do?**
→ STACK.md → Section 8 (What NOT to Use)

**Find external references?**
→ STACK.md → Section 14 (References & Sources)

**Ask an unresolved question?**
→ STACK.md → Section 12 (Open Questions & Decisions)

---

## Key Findings Summary

### Best Practices for 2025

1. **WebSocket Library:** Use `websockets` 12.0+ (pure asyncio, industry standard)

2. **Sentiment Analysis:** Use hybrid approach
   - VADER for tweets/short text (5ms, 65-75% accuracy)
   - DistilBERT for news articles (50ms, 85-92% accuracy)
   - Optional: RoBERTa-sentiment for highest accuracy (100ms, 90-95%)

3. **Real-Time Architecture:** Two paths
   - **Path A (MVP):** Dash Interval polling + dcc.Store (simple, no new infra)
   - **Path B (Production):** FastAPI + websockets (complex, sub-second latency)

4. **Task Scheduling:**
   - Development: Use APScheduler (no external dependencies)
   - Production: Use Celery + Redis (distributed, fault-tolerant)

5. **News Data Sources:**
   - Primary: LSEG (already in stack)
   - Secondary: RavenPack via WRDS (if available)
   - Tertiary: NewsAPI.org or Stock News API
   - Avoid: Twitter/X scraping (too risky in 2025)

6. **Social Media:**
   - Include: Reddit via PRAW (official API, reliable)
   - Exclude: Twitter/X (free API dead since 2023)
   - Exclude: StockTwits (no Python API)

### Version Requirements

- Python: 3.9+ (target 3.11-3.12)
- websockets: 12.0+
- transformers: 4.36+
- torch: 2.1+ (CPU fine, GPU optional)
- Dash: 2.14+ (already have)

### Cost Analysis

| Deployment | Cost | Use Case |
|------------|------|----------|
| MVP (Free) | $0 | Development, testing, proof-of-concept |
| Scaling | $100-200/yr | Production single-server |
| Enterprise | $5k-15k/yr | Add RavenPack, distributed setup |

---

## Implementation Roadmap

### Phase 3A (Weeks 1-2)
- Add Dash Interval polling to news feed
- Integrate VADER sentiment scoring
- Display sentiment gauge in dashboard

### Phase 3B (Weeks 2-4)
- Add DistilBERT for higher accuracy
- Create sentiment trend chart
- Cache sentiment scores

### Phase 3C (Weeks 4-6)
- Add Reddit sentiment via PRAW
- Create Reddit widget
- Background job for periodic refresh

### Phase 3D (Weeks 6-8)
- Add Celery + APScheduler
- Email alert system
- Sentiment history archive

### Phase 3E (Weeks 8-10, Optional)
- Migrate to FastAPI + websockets
- True real-time updates (<1 sec latency)
- Distributed Celery workers

---

## Unresolved Questions

See STACK.md Section 12 for 10 open questions needing team input:

1. Email provider choice (SMTP vs. SendGrid vs. AWS SES)
2. GPU support for sentiment models
3. RavenPack availability via WRDS
4. Real-time latency requirements
5. Social media scope (Reddit-only vs. X/Twitter)
6. Cache strategy (files vs. Redis)
7. Historical archive depth (7-day rolling vs. permanent)
8. Alert frequency (daily digest vs. real-time)
9. Foreign language support depth
10. StockTwits integration viability

---

## Research Sources

Total: 30+ external references verified

### Key Sources
- [Python WebSocket Libraries 2025](https://www.videosdk.live/developer-hub/websocket/python-websocket-library)
- [Sentiment Analysis Python 2025](https://www.wedowebapps.com/python-sentiment-analysis-libraries/)
- [Plotly Dash Real-Time Updates](https://community.plotly.com/t/is-it-possible-to-use-plotly-dash-with-real-time-data-/90257)
- [RavenPack on WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/ravenpack/)
- [PRAW Reddit API](https://praw.readthedocs.io/)
- [Celery Task Scheduling](https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html)

All sources linked in STACK.md Section 14.

---

## Document Maintenance

| Document | Last Updated | Next Review | Maintainer |
|----------|--------------|-------------|-----------|
| STACK.md | Jan 22, 2026 | Before Phase 3 | @aaron |
| STACK-QUICK-START.md | Jan 22, 2026 | After MVP | @aaron |
| ARCHITECTURE.md | Jan 22, 2026 | After Phase 3A | @aaron |
| FEATURES.md | Jan 22, 2026 | After Phase 3B | @aaron |
| PITFALLS.md | Jan 22, 2026 | Ongoing | @aaron |

---

## How to Use This Research

### For Technical Leaders
1. Read STACK.md Sections 1-2 (technologies overview)
2. Review Section 7 (alternatives considered)
3. Review Section 12 (unresolved questions)
4. Make decisions on sections 3 technologies

### For Developers
1. Read STACK-QUICK-START.md (full overview)
2. Copy Section 1 pip install command
3. Review Section 4 (MVP implementation)
4. Reference STACK.md Section 14 when needed

### For Architects
1. Study ARCHITECTURE.md (system design)
2. Review STACK.md Section 10 (infrastructure)
3. Review Section 11 (phased implementation)
4. Plan deployment strategy

---

**Generated:** January 22, 2026
**Version:** 1.0
**Status:** Ready for Phase 3 planning
