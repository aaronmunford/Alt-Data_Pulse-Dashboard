# Quick Start: Real-Time News & Sentiment Stack

**TL;DR for Phase 3 Implementation**

---

## What to Install (Copy-Paste Ready)

```bash
# One command - add to requirements.txt
pip install websockets==12.0 aiohttp==3.9.2 fastapi==0.104.1 uvicorn==0.24.0 transformers==4.36.0 torch==2.1.2 nltk==3.8.1 praw==7.7.1 dash-extensions==1.0.16 celery==5.4.0 redis==5.0.1 apscheduler==3.10.4 pydantic==2.5.0 python-dateutil==2.8.2 beautifulsoup4==4.12.2
```

---

## Key Decisions Made

| Decision | Choice | Why |
|----------|--------|-----|
| **WebSocket Library** | `websockets` | Pure asyncio, industry standard, 2025 best practice |
| **FastAPI Backend** | Yes, optional | Better than Flask for streaming, but Dash polling works too |
| **Sentiment Model** | VADER + DistilBERT hybrid | Fast tweets + accurate news articles |
| **Task Scheduler** | Celery (prod) / APScheduler (dev) | Distributed, reliable, monitoring ready |
| **Cache Layer** | Redis (ideal) / File-based (current) | Redis recommended for scaling |
| **News Source Priority** | LSEG → RavenPack → NewsAPI | LSEG already in stack, use it first |
| **Social Media** | Reddit only (PRAW) | Twitter/X too risky to scrape in 2025 |

---

## Architecture Decision Tree

```
Q: Need real-time (< 1 sec latency)?
├─ NO → Use Dash dcc.Interval polling (60s) + dcc.Store ✓ Current approach
│       Keep existing architecture, add sentiment scoring
│
└─ YES → Use FastAPI + websockets
         Async-native, scales better for 10k+ updates/min
         More infrastructure complexity

Q: Single server or distributed?
├─ SINGLE → Use APScheduler + file-based cache
│          Simpler, no Redis/Celery overhead
│
└─ DISTRIBUTED → Use Celery + Redis + PostgreSQL
                Production-grade, scalable

Q: Email alerts needed?
├─ NO → Skip Celery, use APScheduler only
│
└─ YES → Use Celery for email queue + background jobs
         Email alerts via SMTP (SendGrid, AWS SES, or local)
```

---

## Recommended MVP Implementation (Phase 3A-3B)

### Week 1-2: Add LSEG News Feed + Basic Sentiment
```python
# Step 1: Add sentiment scoring to existing news_client.py
from nltk.sentiment import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()

# Step 2: Integrate into dash_app/app.py
# Modify fetch_latest_news_cached() to add sentiment scores
# Add sentiment gauge to dashboard

# Result: Dashboard shows news + sentiment score for each headline
```

### Week 2-4: Add Transformers for Better Accuracy
```python
# Use DistilBERT for news articles (existing headlines)
from transformers import pipeline

classifier = pipeline("sentiment-analysis",
                     model="distilbert-base-uncased-finetuned-sst-2-english")

# Cache results in data/sentiment_cache.json
# Update dashboard charts with sentiment history
```

### Week 4-6: Add Reddit Sentiment (Optional)
```python
# Use PRAW to fetch r/stocks mentions
import praw

reddit = praw.Reddit(client_id='...', client_secret='...')
# Score sentiment on comments
# Display in separate widget
```

### Week 6-8: Add Email Alerts (Optional)
```python
# Use APScheduler for simple setup
from apscheduler.schedulers.background import BackgroundScheduler

scheduler = BackgroundScheduler()
scheduler.add_job(check_sentiment_thresholds, 'interval', minutes=5)
scheduler.start()

# Send email when sentiment crosses threshold
```

---

## Integration Points with Existing Code

### Modify `/ingest/news_client.py`
```python
# Add sentiment scoring after _fetch_live_headlines()
def score_headlines_sentiment(self, headlines: List[Dict]) -> List[Dict]:
    """Add sentiment scores to headlines"""
    from nltk.sentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()

    for headline in headlines:
        score = sia.polarity_scores(headline['headline'])
        headline['sentiment'] = score['compound']
        headline['sentiment_label'] = (
            'positive' if score['compound'] > 0.05
            else 'negative' if score['compound'] < -0.05
            else 'neutral'
        )
    return headlines
```

### Add to `/dash_app/components/`
```
news_sentiment.py     # New component for sentiment gauge
sentiment_chart.py    # New component for historical trend
alerts_panel.py       # New component for alert settings
```

### Add to `/ingest/`
```
sentiment_scorer.py   # Reusable sentiment pipeline (VADER + transformers)
reddit_collector.py   # Reddit sentiment collection (PRAW)
alert_manager.py      # Email alert logic
```

---

## File Structure After Phase 3

```
Alt-Data_Pulse-Dashboard/
├── ingest/
│   ├── news_client.py         ← ADD: score_headlines_sentiment()
│   ├── sentiment_scorer.py     ← NEW: Sentiment pipeline
│   ├── reddit_collector.py     ← NEW: PRAW integration
│   ├── alert_manager.py        ← NEW: Email alerts
│   └── pipeline.py             ← MODIFY: Add sentiment refresh
│
├── dash_app/
│   ├── app.py                  ← MODIFY: Add sentiment callbacks
│   ├── charts.py               ← ADD: Sentiment charts
│   └── components/
│       ├── news_feed.py        ← MODIFY: Show sentiment scores
│       ├── sentiment_card.py   ← NEW: Sentiment gauge
│       ├── alerts.py           ← NEW: Alert config modal
│       └── reddit_feed.py      ← NEW: Reddit sentiment widget
│
├── data/
│   ├── news_cache.json         ← (already exists)
│   ├── sentiment_cache.json    ← NEW: Cached sentiment scores
│   ├── reddit_cache.json       ← NEW: Reddit sentiment history
│   └── alerts_config.json      ← NEW: User alert preferences
│
├── requirements.txt            ← UPDATE: Add new dependencies
├── .env                        ← UPDATE: Add sentiment API keys
│
└── .planning/research/
    └── STACK.md               ← NEW: This document
```

---

## Cost Analysis

| Scenario | Annual Cost | Notes |
|----------|------------|-------|
| **MVP (Free)** | $0 | LSEG only + VADER sentiment + PRAW Reddit |
| **+ NewsAPI** | $50-100/yr | Add major news sources |
| **+ Celery + Redis** | $100-200/yr | Production-grade alert system |
| **+ RavenPack** | $5k-15k/yr | Premium institutional sentiment (if WRDS available) |

---

## Performance Targets

| Metric | Target | Tool |
|--------|--------|------|
| **News fetch latency** | < 5 sec | Cache + async fetching |
| **Sentiment scoring** | 50-100ms/headline | DistilBERT on CPU |
| **Dashboard update** | 60 sec interval | Dash Interval component |
| **Email alert latency** | < 2 min after detection | Celery background task |
| **Memory overhead** | < 2GB | Transformers cache + news data |

---

## Common Pitfalls to Avoid

1. **❌ GPU requirement:** transformers work fine on CPU. Only add GPU if 1000+ headlines/min.

2. **❌ Rate limiting:** News APIs have limits. Cache results locally (TTL: 5-15 min).

3. **❌ Email spam:** Don't send alert per sentiment change. Use thresholds + batching.

4. **❌ Twitter/X:** Too risky to scrape in 2025. Stick to LSEG + Reddit + NewsAPI.

5. **❌ Polling everything:** Use event-driven (Redis pub/sub) when possible, not polling loops.

6. **❌ Foreign language:** Handle automatically in news_client.py (already does translation).

---

## Success Criteria for Phase 3

- [ ] LSEG news feed appears in dashboard with sentiment scores
- [ ] Sentiment gauge updates every 60 seconds
- [ ] Historical sentiment chart shows 7-day trend
- [ ] Reddit sentiment widget displays r/stocks mentions
- [ ] Email alerts send when sentiment crosses ±0.7 threshold
- [ ] No crashes after 24h continuous running
- [ ] Memory stable < 2GB
- [ ] All tests pass

---

## Next Steps

1. **Review** `/Users/aaron/Desktop/VScode/Alt-Data_Pulse-Dashboard/.planning/research/STACK.md` for full details
2. **Run:** `pip install -r requirements.txt` (with new dependencies added)
3. **Test:** Run `python ingest/sentiment_scorer.py --test` (after implementation)
4. **Integrate:** Start with Week 1-2 tasks above
5. **Document:** Add code comments with sentiment model justifications

---

**Ready to start Phase 3? See STACK.md Section 11 (Phased Implementation) for detailed timeline.**
