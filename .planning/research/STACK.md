# Real-Time News Streaming & Sentiment Analysis Stack Research

**Date:** January 2026
**Domain:** Financial Dashboard for QSR Equities
**Objective:** Integrate real-time news streaming and sentiment analysis into existing Dash app with WebSocket infrastructure and email alerts
**Requirements:** Python, Pandas, Plotly Dash (existing stack)

---

## 1. Core Technologies

| Name | Version | Purpose | Why Recommended | Status |
|------|---------|---------|-----------------|--------|
| **websockets** | 12.0+ | Async WebSocket client/server | Pure asyncio, non-blocking I/O, scales to thousands of connections. Leading choice for 2025. Industry standard for real-time Python. | Production-ready |
| **aiohttp** | 3.9+ | Async HTTP client + WebSocket | Combines HTTP + WebSocket support. Great for dashboard-to-external-API communication. Handles connection pooling. | Production-ready |
| **FastAPI** | 0.104+ | Modern async framework + native WebSocket | Type-safe, auto-docs, built-in WebSocket support. Better than Flask for streaming apps. Pairs well with Uvicorn. | Production-ready |
| **transformers** (Hugging Face) | 4.36+ | State-of-the-art sentiment analysis models | Pre-trained DistilBERT, RoBERTa-sentiment. Supports multilingual. ~100M downloads/month. SOTA accuracy. | Production-ready |
| **VADER** (nltk) | 3.8.1+ | Fast social media sentiment | Specialized for financial tweets/short text. Real-time performance (no GPU needed). Best for short texts < 512 chars. | Production-ready |
| **celery** | 5.4+ | Async task queue + scheduling | Distributed task processing. Background jobs for email alerts. Celery Beat for periodic news refresh. | Production-ready |
| **APScheduler** | 3.10+ | Simple in-process task scheduling | For single-server deployments. No external broker needed. Good for dev/small prod. Lighter than Celery. | Production-ready |
| **dash-extensions** | 1.0.16+ | WebSocket component for Dash | Enables real-time Dash updates. Custom WebSocket component via `dash_extensions.WebSocket`. | Community |
| **async-dash** | (GitHub) | Async port of Dash | Replaces Flask backend with Quart. Full asyncio support. Event-driven architecture. More experimental. | Experimental |
| **refinitiv.data** | 1.3+ | LSEG Workspace news/consensus API | Already in stack. Real-time LSEG news feed. Requires Workspace Desktop running. | Production-ready |
| **WRDS** | Latest | RavenPack sentiment via WRDS | Institutional sentiment data. 7,000+ events/day. Clean API via `wrds` Python package. Requires WRDS credentials. | Production-ready |
| **PRAW** | 7.7+ | Reddit API wrapper | Reddit thread/comment sentiment. Async-PRAW for concurrent requests. Easy to use, well-maintained. | Production-ready |
| **requests** | 2.31+ | HTTP client for news APIs | Synchronous HTTP. Good for batch fetches. Consider `httpx` for async alternative. | Production-ready |
| **smtplib** + **email** | Built-in | Email alert system | Python standard library. Use with `email-validator` for validation. SMTP over TLS/SSL. | Production-ready |

---

## 2. Supporting Libraries

| Library | Version | Purpose | Integration |
|---------|---------|---------|-------------|
| **pandas** | 2.1+ | Data manipulation, aggregation | Already in stack. Used for sentiment timeseries, news aggregation. |
| **numpy** | 1.24+ | Numerical operations | Score weighting, percentile calculations for sentiment. |
| **plotly** | 5.18+ | Charting + Dash dependency | Already in stack. Real-time chart updates via Dash callbacks. |
| **dash** | 2.14+ | Core dashboard framework | Already in stack. Use `Interval` + `dcc.Store` for polling pattern. |
| **dash-bootstrap-components** | 1.5+ | UI components | Already in stack. Modal for news detail view, alerts. |
| **python-dotenv** | 1.0+ | Environment configuration | Already in stack. Store API keys, WRDS credentials, LSEG settings. |
| **pydantic** | 2.5+ | Data validation | Validate API response schemas, config. Use for type hints. |
| **python-dateutil** | 2.8+ | Timezone handling | Convert news timestamps across timezones (EST, UTC, Asia markets). |
| **beautifulsoup4** | 4.12+ | HTML parsing | Parse news articles, extract key entities (optional). |
| **lxml** | 4.9+ | Fast XML/HTML parsing | Performance boost for BeautifulSoup. Required for LSEG HTML parsing. |
| **pytz** | 2024.1 | Timezone database | Market hours detection, trading session scheduling. |
| **croniter** | 2.0+ | Cron expression parsing | Schedule news refresh using cron syntax (APScheduler integration). |
| **redis** | 5.0+ | In-memory cache + Celery broker | Cache sentiment scores, rate-limit API calls. Celery message broker. |
| **sqlalchemy** | 2.0+ | Database ORM (optional) | Store sentiment history, news archive. Use if moving beyond CSV. |

---

## 3. Installation Commands

### Core Setup

```bash
# Base sentiment + news streaming
pip install websockets aiohttp
pip install transformers torch[cpu]  # or torch[cuda] for GPU
pip install nltk  # For VADER (auto-downloads data)
pip install praw  # Reddit sentiment

# Dashboard + async
pip install dash-extensions>=1.0.16
pip install fastapi uvicorn  # If using FastAPI backend

# Task scheduling + background jobs
pip install celery redis  # Or: pip install celery rabbitmq
pip install apscheduler

# External APIs
pip install refinitiv-data  # LSEG (already in stack)
pip install wrds  # RavenPack via WRDS (already in stack)
pip install requests  # NewsAPI, custom APIs

# Data validation + utilities
pip install pydantic python-dateutil beautifulsoup4
pip install redis  # Cache layer

# Development
pip install python-dotenv pytest pytest-asyncio
```

### Complete Requirements.txt Entry

Add to existing `/requirements.txt`:

```txt
# Real-Time News Streaming & Sentiment Analysis (Phase 3)

# Core WebSocket & Async
websockets==12.0
aiohttp==3.9.2
fastapi==0.104.1
uvicorn==0.24.0

# Sentiment Analysis
transformers==4.36.0
torch==2.1.2  # or torch[cuda]==2.1.2 for GPU support
nltk==3.8.1
numpy==1.24.4

# Social Media & Reddit
praw==7.7.1
beautifulsoup4==4.12.2
lxml==4.9.3

# Dash real-time components
dash-extensions==1.0.16

# Task Scheduling
celery==5.4.0
redis==5.0.1
apscheduler==3.10.4

# Data validation + utilities
pydantic==2.5.0
python-dateutil==2.8.2
pytz==2024.1
croniter==2.0.1

# Existing stack (already present)
pandas>=2.1.0
plotly>=5.18
dash>=2.14.0
dash-bootstrap-components>=1.5.0
refinitiv-data
wrds
python-dotenv
```

---

## 4. Architecture Patterns

### 4.1 Real-Time News Feed Architecture

```
External APIs                  WebSocket Server              Browser/Dashboard
─────────────────────────────────────────────────────────────────────────────
LSEG (via refinitiv.data) ──┐
RavenPack (via WRDS)       ├─► FastAPI + WebSocket ───► dcc.Store (JSON) ──┐
NewsAPI / StockNewsAPI     │   + APScheduler/Celery     + Sentiment Store  │
Reddit (PRAW)              │   + Sentiment Pipeline                        │
Twitter/X (twscrape)       ┘                           Real-Time Callbacks
                                                              │
                                                              ▼
                                                    Plotly Dash Charts
                                                    + News Feed Component
                                                    + Alert System
```

### 4.2 Sentiment Pipeline Flow

```
Raw News/Posts
      │
      ▼
Text Preprocessing (NLTK/regex)
      │
      ▼
    ┌─────────────────────────────┐
    │  Choose Sentiment Model:    │
    │  • VADER (fast, tweets)     │
    │  • DistilBERT (accurate)    │
    │  • RoBERTa-sentiment (best) │
    └─────────────────────────────┘
      │
      ▼
Sentiment Score + Confidence
      │
      ▼
├─► Redis Cache (TTL: 5 min)
├─► Pandas aggregation (brand-level, hourly, daily)
└─► Database/CSV archive

      ▼
    Dashboard Display
    (Real-time gauge + historical chart)
```

---

## 5. Implementation Patterns

### 5.1 WebSocket with FastAPI (Recommended for streaming)

```python
# Why: Async-native, simpler than Dash-only polling
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
import asyncio
import json

app = FastAPI()
active_connections: list[WebSocket] = []

@app.websocket("/ws/news")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)
    try:
        while True:
            # Receive filter criteria (ticker, sentiment_threshold)
            data = await websocket.receive_text()
            # Process and broadcast
            filtered_news = await fetch_news(json.loads(data))
            await websocket.send_json(filtered_news)
    except Exception as e:
        active_connections.remove(websocket)

async def broadcast_news(message: dict):
    for connection in active_connections:
        try:
            await connection.send_json(message)
        except Exception:
            pass
```

### 5.2 Dash with Polling (Simpler, no backend changes)

```python
# Existing Dash pattern - easiest integration
from dash import dcc, callback, Input
import time

app.layout = dbc.Container([
    dcc.Interval(
        id='news-interval',
        interval=60*1000,  # Refresh every 60 seconds
        n_intervals=0
    ),
    dcc.Store(id='news-store', data=[]),
    html.Div(id='news-feed-output')
])

@callback(
    Output('news-store', 'data'),
    Input('news-interval', 'n_intervals')
)
def update_news_feed(n):
    # Fetch from cache or API
    headlines = fetch_latest_news_cached()
    sentiment_scores = score_sentiment(headlines)
    return headlines  # JSON serializable
```

### 5.3 Background Tasks with Celery (for email alerts)

```python
# Celery app configuration
from celery import Celery
from celery.schedules import crontab

celery_app = Celery('news_system', broker='redis://localhost:6379')

@celery_app.task
def send_sentiment_alert(ticker: str, sentiment: float, threshold: float):
    """Send email when sentiment crosses threshold"""
    if abs(sentiment) > threshold:
        send_email(
            subject=f"Sentiment Alert: {ticker}",
            body=f"Sentiment score: {sentiment:.2f}"
        )

@celery_app.task
def refresh_news_cache():
    """Periodic refresh (runs every 5 minutes)"""
    headlines = fetch_lseg_news(tickers)
    scores = batch_score_sentiment(headlines)
    cache_results(scores)

# Schedule in celery beat config
celery_app.conf.beat_schedule = {
    'refresh-news-every-5-min': {
        'task': 'tasks.refresh_news_cache',
        'schedule': crontab(minute='*/5')
    },
}
```

### 5.4 Sentiment Model Selection

```python
# Fast path: VADER for real-time tweets/short text
from nltk.sentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()
score = sia.polarity_scores("SBUX earnings beat expectations!")['compound']
# Returns: -1 (very negative) to +1 (very positive), ~5ms per request

# Accurate path: DistilBERT for news articles
from transformers import pipeline

classifier = pipeline("sentiment-analysis",
                     model="distilbert-base-uncased-finetuned-sst-2-english",
                     device=0)  # GPU if available
result = classifier("Company announces record revenue")[0]
# Returns: {'label': 'POSITIVE', 'score': 0.9987}
# ~50-100ms per request (faster than BERT, good accuracy)

# Best accuracy: RoBERTa-sentiment (financial domain)
classifier = pipeline("sentiment-analysis",
                     model="cardiffnlp/twitter-roberta-base-sentiment",
                     device=0)
# ~100-200ms per request, best for nuanced financial text
```

---

## 6. Data Sources Priority Matrix

| Source | Update Frequency | Coverage | Sentiment Quality | Cost | Priority |
|--------|------------------|----------|-------------------|------|----------|
| LSEG/Refinitiv News | Real-time | Global 300k+ entities | Reuters/Dow Jones curated | ✓ (existing) | ⭐⭐⭐⭐⭐ |
| RavenPack (WRDS) | Real-time | 300k entities, 7k events/day | ML-scored, 20+ years history | ✓ (WRDS access) | ⭐⭐⭐⭐ |
| NewsAPI.org | 5-min delay | 150k+ sources | Basic pos/neg/neutral | $$$-$$$$ | ⭐⭐⭐ |
| Stock News API | 5-min delay | 600+ sources | Built-in sentiment | $$$ | ⭐⭐⭐ |
| Finnhub | Real-time | 10k+ stocks | Community + ML | $$-$$$ | ⭐⭐ |
| Reddit (PRAW) | Real-time | Community sentiment | VADER + manual | Free | ⭐⭐ |
| Twitter/X (twscrape) | Real-time | Retail sentiment | Brittle scraping | Risky | ⭐ |

---

## 7. Alternatives Considered

### 7.1 WebSocket Alternatives

| Option | Pros | Cons | Status |
|--------|------|------|--------|
| **websockets** (Recommended) | Pure asyncio, proven, 2025 standard | None significant | ✅ USE |
| **socket.io** + python-socketio | Fallback support (older browsers), events | Extra complexity, overkill for Dash | ⚠️ Consider if legacy browser support needed |
| **Tornado** | Built-in WebSocket, async-ready | Less maintained, older framework | ⚠️ Legacy, not recommended |
| **Autobahn** | Advanced WebSocket features | Steeper learning curve, Twisted dependency | ⚠️ Overkill |
| **Polling** (Dash Interval) | No new dependencies, simple | Higher latency (2-5 sec), CPU overhead | ✅ Fallback |

**Decision:** Use **websockets + FastAPI** for real-time, fall back to **Dash Interval** if infrastructure constraints.

### 7.2 Sentiment Model Alternatives

| Model | Speed | Accuracy | Use Case | Cost |
|-------|-------|----------|----------|------|
| **VADER** (Recommended) | ⚡ ~5ms | 65-75% | Tweets, short text, real-time | Free |
| **DistilBERT** (Recommended) | ⚡⚡ ~50ms | 85-92% | Balanced: news articles, speed | Free (HF) |
| **RoBERTa-sentiment** | ⚡⚡⚡ ~100ms | 90-95% | Financial domain, best accuracy | Free (HF) |
| **BERT** | ⚡⚡⚡⚡ ~200ms | 91-96% | Most accurate, slow | Free (HF) |
| **GPT-4** | N/A | 95-98% | Best, but API costs, latency | $$$$ |
| **FinBERT** | ⚡⚡ ~80ms | 88-94% | Specialized for financial text | Free (HF) |
| **Blenderbot** | ⚡⚡⚡⚡ ~300ms | Context-aware, conversational | Overkill for sentiment | Free (HF) |

**Decision:** Use **VADER for tweets/Reddit** (fast), **DistilBERT for news** (balanced), optional **FinBERT for high-precision** forecasts.

### 7.3 Task Scheduling Alternatives

| Option | Use Case | Pros | Cons |
|--------|----------|------|------|
| **APScheduler** (Single-server) | Email alerts, periodic news refresh | Simple, no external broker, in-process | Single point of failure, not distributed |
| **Celery + Redis** (Recommended) | Distributed background jobs, email queue | Scales, fault-tolerant, monitoring (Flower) | Redis dependency, more complex |
| **schedule** library | Simple cron-like scheduling | Dead simple API, no broker | No error handling, basic |
| **systemd timers** / **cron** | System-level scheduling | Reliable, OS-native | Not Python-aware, manual setup |
| **Cloud functions** (AWS Lambda, GCP Cloud Functions) | Serverless tasks | Scales infinitely, managed | Cost, cold starts, vendor lock-in |

**Decision:** Use **Celery + Redis** for production (scales), **APScheduler** for dev/single-server.

---

## 8. What NOT to Use

### ❌ Avoid These for 2025

| Technology | Why NOT |
|------------|---------|
| **Tweepy** (for Twitter) | X.com killed free API in 2023. Tweepy is no longer maintained for active X scraping. Use **twscrape** instead. |
| **Twint** | Completely broken against X.com's 2024+ anti-scraping measures. Don't use. |
| **TextBlob** (alone) | 70% accuracy for financial text. Too simplistic. Use as fallback only. |
| **Flask + threading** | Race conditions, not scalable. Use **FastAPI + asyncio**. |
| **SQLite for high-volume** | Not designed for 10k+ writes/sec. Use **PostgreSQL** or **Redis** for sentiment cache. |
| **Polling every 1 second** | Hammers API, violates rate limits. Minimum 30-60 sec intervals. |
| **Storing raw news text in RAM** | Will OOM with 10k+ articles. Use Redis or DB. |
| **Email on every sentiment change** | Spam alerts. Use thresholds + aggregation (e.g., daily digest). |
| **Requests library with 100+ concurrent calls** | Use `aiohttp` or `httpx` async instead. |
| **BeautifulSoup on all HTML** | Slow. Pre-filter by API, use CSS selectors, not regex parsing. |

---

## 9. Version Compatibility Matrix (2026)

| Library | Minimum | Recommended | Latest | Python Min |
|---------|---------|-------------|--------|------------|
| **websockets** | 11.0 | 12.0+ | 14.1 | 3.8+ |
| **fastapi** | 0.100 | 0.104+ | 0.109 | 3.8+ |
| **aiohttp** | 3.8 | 3.9+ | 3.10 | 3.8+ |
| **transformers** | 4.30 | 4.36+ | 4.40 | 3.8+ |
| **torch** | 2.0 | 2.1+ | 2.3 | 3.8+ |
| **nltk** | 3.7 | 3.8+ | 3.9 | 3.6+ |
| **praw** | 7.0 | 7.7+ | 7.8 | 3.9+ |
| **celery** | 5.2 | 5.4+ | 5.5 | 3.8+ |
| **redis** | 4.5 | 5.0+ | 5.1 | 3.7+ |
| **apscheduler** | 3.9 | 3.10+ | 3.11 | 3.6+ |
| **dash** | 2.13 | 2.14+ | 2.15 | 3.7+ |
| **dash-extensions** | 1.0.13 | 1.0.16+ | 1.1 | 3.7+ |
| **pydantic** | 2.4 | 2.5+ | 2.6 | 3.7+ |
| **pandas** | 2.0 | 2.1+ | 2.2 | 3.9+ |
| **plotly** | 5.16 | 5.18+ | 5.20 | 3.7+ |

**Python Version:** Minimum 3.9, Recommended 3.10+, Target 3.11/3.12

---

## 10. Infrastructure Requirements

### Minimum Setup (Single Server)
```
┌─────────────────────┐
│   Single Server     │
├─────────────────────┤
│ • FastAPI app       │
│ • Dash (via ASGI)   │
│ • APScheduler       │ ← In-process scheduling
│ • Sentiment models  │ ← Transformers cache (~3GB)
│ • Local file cache  │ ← news_cache.json
└─────────────────────┘
Resources: 4-8 CPU cores, 8-16GB RAM (for transformers)
```

### Production Setup (Distributed)
```
┌──────────────────┬──────────────────┬──────────────────┐
│   FastAPI/Dash   │   Celery Worker  │   Celery Worker  │
│    (Port 8000)   │   (Process Jobs) │   (Process Jobs) │
└──────────────────┴──────────────────┴──────────────────┘
         │                  │                  │
         └──────────┬───────┴────────┬─────────┘
                    │                │
          ┌─────────▼────────────────▼─────────┐
          │ Redis Broker (Celery + Cache)      │
          │ • Queue: email alerts              │
          │ • Cache: sentiment scores (TTL)    │
          │ • Session: Flask session storage   │
          └──────────────────────────────────┘
                    │
          ┌─────────▼──────────────┐
          │ PostgreSQL (Optional)  │
          │ • News archive         │
          │ • Sentiment history    │
          │ • Audit logs           │
          └────────────────────────┘
```

---

## 11. Recommended Phased Implementation

### Phase 3A: LSEG Real-Time News Feed (Weeks 1-2)
```
✅ Already have: refinitiv.data + LSEGNewsClient
🔄 Add: Dash Interval polling (60s) + dcc.Store
📊 Deliverable: News feed component updating in dashboard
```

### Phase 3B: Sentiment Analysis (Weeks 2-4)
```
✅ Add: Transformers pipeline (DistilBERT)
✅ Add: VADER for fast sentiment
✅ Integrate: Score LSEG headlines in real-time
📊 Deliverable: Sentiment gauge + historical chart
```

### Phase 3C: Social Media Sentiment (Weeks 4-6)
```
✅ Add: PRAW for Reddit r/stocks, r/stockmarkets
❌ Skip: Twitter/X (too risky with scraping)
✅ Add: Celery background job for hourly refresh
📊 Deliverable: Reddit sentiment dashboard widget
```

### Phase 3D: Email Alerts + Scheduled Refresh (Weeks 6-8)
```
✅ Add: Celery Beat + APScheduler
✅ Add: Email alerting for sentiment crossovers
✅ Add: WRDS RavenPack integration (if available)
📊 Deliverable: Alert system + archived sentiment history
```

### Phase 3E: WebSocket Real-Time (Optional, Weeks 8-10)
```
✅ Add: FastAPI + websockets for true real-time
✅ Refactor: Dash callbacks to WebSocket client
❌ Skip: If single-server deployment sufficient
📊 Deliverable: Sub-second sentiment updates
```

---

## 12. Open Questions & Decisions

1. **Email Provider:** Use built-in SMTP (sendgrid, mailgun) or AWS SES? Cost vs. reliability trade-off?

2. **Sentiment Model GPU:** Use GPU for transformers? Requires CUDA/cuDNN setup. Trade-off: speed vs. infrastructure.

3. **RavenPack vs. Custom Scoring:** Is WRDS RavenPack access available? If not, rely on open-source models only?

4. **Real-Time vs. Polling:** Is sub-1-sec latency required? Polling (60s) vs. WebSocket complexity trade-off?

5. **Social Media Scope:** Include Reddit only, or attempt Twitter/X via risky scrapers? Legal/ethical implications?

6. **Cache Strategy:** File-based (`data/news_cache.json`) vs. Redis? Redis better for distributed setup.

7. **Historical Archive:** Store all news/sentiment in DB (PostgreSQL) or just keep rolling 7-day window in CSV?

8. **Alert Frequency:** Daily digest emails vs. real-time alerts? Spam vs. actionability balance?

9. **Foreign Language Support:** Auto-translate non-English headlines (LibreTranslate) before sentiment? Already in `news_client.py`.

10. **StockTwits Integration:** Include StockTwits sentiment? No Python API available. Requires scraping or paid data.

---

## 13. Cost Estimates (Annual, 2026)

| Component | Free Tier | Cost | Notes |
|-----------|-----------|------|-------|
| LSEG Workspace | ✓ | Included | Already subscribed |
| WRDS RavenPack | ✗ | $5k-15k | Institutional only |
| NewsAPI.org | ~500/day | $49-449/mo | Free tier OK for MVP |
| Stock News API | ✗ | $29-299/mo | Better sentiment |
| Finnhub | ~60/day | $199-999/mo | Optional |
| Redis Cloud | 30MB cache | $7-100+/mo | Self-hosted free alternative |
| Email (SendGrid) | 100/day | $20-100+/mo | AWS SES cheaper |
| **Total** | | ~$100-300/mo | Optional components only |

---

## 14. References & Sources

### WebSocket & Real-Time
- [Complete Guide to Python WebSocket Library (2025)](https://www.videosdk.live/developer-hub/websocket/python-websocket-library)
- [Building Dependable Real-Time Apps with Python and WebSockets](https://ably.com/topic/websockets-python)
- [Build Real-Time Dash App with WebSockets](https://jackylishi.medium.com/build-a-realtime-dash-app-with-websockets-5d25fa627c7a)
- [Dash Extensions WebSocket Documentation](https://www.dash-extensions.com/components/websocket)
- [async-dash GitHub Repository](https://github.com/snehilvj/async-dash)

### Sentiment Analysis
- [Python Sentiment Analysis Libraries 2025](https://www.wedowebapps.com/python-sentiment-analysis-libraries/)
- [TextBlob vs VADER vs Flair Comparison](https://neptune.ai/blog/sentiment-analysis-python-textblob-vs-vader-vs-flair)
- [Introduction to Sentiment Analysis in Python](https://blog.jetbrains.com/pycharm/2024/12/introduction-to-sentiment-analysis-in-python/)
- [Sentiment Analysis with Transformers & BERT](https://spotintelligence.com/2022/12/16/sentiment-analysis-tools-in-python/)

### Financial News APIs
- [Stock News API Documentation](https://stocknewsapi.com/)
- [EODHD Financial News API](https://eodhd.com/financial-apis/stock-market-financial-news-api)
- [Finnhub News Sentiment](https://finnhub.io/docs/api/news-sentiment)
- [Financial News Sentiment Analysis with NewsAPI](https://medium.com/neural-engineer/financial-news-sentiment-analysis-for-us-stocks-using-newsapi-org-31d0417895b1)

### RavenPack & WRDS
- [RavenPack on WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/ravenpack/)
- [RavenPack Sentiment Models](https://www.ravenpack.com/technology/sentiment-models)
- [RavenPack Python API](https://github.com/RavenPack/python-api)

### Social Media & Reddit
- [PRAW Documentation](https://praw.readthedocs.io/)
- [PRAW GitHub Repository](https://github.com/praw-dev/praw)
- [Sentiment Analysis with Reddit and PRAW](https://github.com/MoeenH/Sentiment-analysis-with-Reddit-Api)
- [Reddit Post & Comments Sentiment Analysis](https://github.com/AtharvaMutsaddi/Reddit-Post-Comments-Sentiment-Analysis-with-Webscraping)

### Twitter/X Scraping
- [Twscrape GitHub Repository](https://github.com/vladkens/twscrape)
- [How to Scrape X.com (Twitter) in 2025](https://liveproxies.io/blog/x-twitter-scraping)
- [Best X Scraping APIs 2025](https://medium.com/@darshankhandelwal12/4-best-x-twitter-scraping-apis-in-2025-tested-for-scalability-speed-pricing-e6f50866182f)
- [Web Scraping Twitter with Python 2025 Guide](https://gologin.com/blog/web-scraping-twitter-with-python/)

### Task Scheduling
- [Celery and Dash Integration](https://dash.plotly.com/dash-enterprise/celery-process)
- [Scheduling Background Tasks with Celery and RabbitMQ](https://blog.appsignal.com/2025/08/27/scheduling-background-tasks-in-python-with-celery-and-rabbitmq.html)
- [APScheduler vs Celery Beat](https://leapcell.io/blog/scheduling-tasks-in-python-apscheduler-vs-celery-beat)
- [Periodic Tasks in Celery](https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html)
- [How to Schedule Tasks with APScheduler](https://www.kubeblogs.com/how-to-schedule-simple-tasks-using-apscheduler-a-devops-focused-guide/)

### Dash & Plotly
- [Real-Time Data in Plotly Dash](https://community.plotly.com/t/is-it-possible-to-use-plotly-dash-with-real-time-data-/90257)
- [DashSocketIO Component](https://community.plotly.com/t/new-websocket-component-dashsocketio/82774)
- [Python for Real-Time Analytics Dashboards](https://medium.com/@sweetabdulrehman01/python-for-real-time-analytics-dashboards-with-websockets-42554a759860)
- [Live Updating with Django-Plotly-Dash](https://django-plotly-dash.readthedocs.io/en/latest/updating.html)

---

**Document Version:** 1.0
**Last Updated:** January 22, 2026
**Next Review:** Before Phase 3 implementation begins
