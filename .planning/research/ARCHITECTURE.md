# Real-Time News & Sentiment Integration Architecture

**Research Date:** 2026-01-22
**Project:** Alt-Data Pulse Dashboard (Milestone v2.0)
**Scope:** WebSocket streaming, multi-source aggregation, sentiment integration, alerts

---

## 1. System Overview

### Current State (Batch-Based)
```
┌─────────────────────────────────────────────────────────────────┐
│                      BATCH ETL PIPELINE                         │
└─────────────────────────────────────────────────────────────────┘

    Dewey API          LSEG/Refinitiv          External APIs
         │                    │                      │
         │                    ▼                      ▼
         │            fetch_consensus.py      fetch_market_data.py
         │                    │                      │
         └────────────────────┼──────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  GCS Bucket      │
                    │  (Raw Parquet)   │
                    └──────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │   BigQuery       │
                    │  (Transformed)   │
                    └──────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  Local CSV       │
                    │  (cache/state)   │
                    └──────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │ Dash Dashboard   │
                    │ (5min refresh)   │
                    └──────────────────┘

Characteristics:
- Pull-based (fetch-on-demand)
- Scheduled batch intervals (5 min, 2 min)
- File-based state (CSV)
- Limited to available historical data
- ~2-5 minute latency to display
```

### Proposed State (Hybrid Batch + Streaming)
```
┌────────────────────────────────────────────────────────────────────────────┐
│                    HYBRID BATCH + STREAMING PIPELINE                       │
└────────────────────────────────────────────────────────────────────────────┘

BATCH SOURCES (Scheduled, 5-60min)        STREAMING SOURCES (Real-time)
    │                                              │
    ├─ Dewey API                                   ├─ LSEG News API (WebSocket)
    ├─ Refinitiv Consensus                        ├─ RavenPack Sentiment (WebSocket)
    ├─ WRDS Compustat Revenue                     ├─ Twitter/X Firehose (WebSocket)
    ├─ FRED Macro Data                            ├─ Reddit API (Polling/EventSource)
    └─ yfinance Stock Data                        └─ StockTwits API (Polling)
         │                                             │
         │                                             ▼
         │                                    ┌─────────────────────┐
         │                                    │  Stream Aggregator  │
         │                                    │  (python-socketio)  │
         │                                    │                     │
         │                                    │ - Normalize sources │
         │                                    │ - Brand filtering   │
         │                                    │ - Sentiment scoring │
         │                                    │ - Dedup/throttle    │
         │                                    └─────────────────────┘
         │                                             │
         ▼                                             ▼
    ┌────────────────────────────────────────────────────────────┐
    │           Dual-Layer Data Store (Redis + CSV)              │
    │                                                              │
    │  Redis (ephemeral, hot):                                    │
    │  - Latest sentiment scores (brand)                          │
    │  - Recent news items (past 2 hours)                         │
    │  - Alert state (active/dismissed)                           │
    │  - Streaming message queue                                  │
    │                                                              │
    │  CSV (persistent, cold):                                    │
    │  - Daily/hourly aggregates                                  │
    │  - Historical trending                                      │
    │  - Archive for backtesting                                  │
    └────────────────────────────────────────────────────────────┘
         │
         ▼
    ┌────────────────────────────────────┐
    │   BigQuery (Analytics)              │
    │   - Event log tables               │
    │   - Sentiment time series          │
    │   - Alert audit trail              │
    └────────────────────────────────────┘
         │
         ▼
    ┌────────────────────────────────────┐
    │   Dash Dashboard                    │
    │   + WebSocket Layer                │
    │   (real-time updates <1sec)        │
    └────────────────────────────────────┘
         │
         ▼
    ┌────────────────────────────────────┐
    │   Alert System                      │
    │   - In-dashboard notifications      │
    │   - Email/Slack webhooks            │
    │   - Browser push notifications      │
    └────────────────────────────────────┘

Key Additions:
- WebSocket connections for sub-second latency
- Stream aggregator for normalization & dedup
- Redis for hot data + message queues
- Alert dispatcher for multi-channel notifications
- Streaming-aware state management in dashboard
```

---

## 2. Component Responsibilities

| Component | Responsibility | Input | Output | Tech Stack | Latency |
|-----------|----------------|-------|--------|------------|---------|
| **Stream Integrator** | Connect to external APIs; manage WebSocket lifecycle; handle backpressure | API credentials, connection config | Normalized messages on queue | python-socketio, websockets, aiohttp | Real-time |
| **Stream Aggregator** | Normalize schemas across sources; brand filtering; sentiment normalization; deduplication | Raw stream messages | Deduplicated, scored events | Pandas, Redis Streams | <500ms |
| **Hot Cache (Redis)** | Store ephemeral state: latest sentiment, recent news, alert flags | Aggregated events | Key-value queries | Redis Cluster/Sentinel | <10ms |
| **Cold Store (CSV)** | Persist historical aggregates; enable backtest data | Daily/hourly summaries | Historical time series | Parquet, local CSV | N/A |
| **Data Warehouse (BQ)** | Analytical repository; event log; audit trail; long-term trends | Aggregated events, daily snapshots | Query results for dashboards | BigQuery | 1-5min |
| **Predictor (Enhanced)** | Fuse alternative data + sentiment; linear regression with optional sentiment feature | Spend, traffic, hiring, sentiment, revenue, consensus | Revenue delta, signal strength, confidence | scikit-learn, Pandas | 1-5min |
| **Dashboard (Dash)** | Display real-time updates; show alerts; render charts; manage UI state | WebSocket stream, REST API, dcc.Store | HTML/Plotly charts, notifications | Plotly Dash, Socket.IO client | <1sec |
| **Alert Dispatcher** | Evaluate thresholds; route to multi-channel outlets | Sentiment spikes, predictions, thresholds | Notifications, email, Slack | APScheduler, SMTP, webhooks | <30sec |
| **News Router** | Filter news by brand; tag with sentiment; timestamp | Raw headlines | Scored, brand-tagged articles | Regex, spaCy NER (optional) | <100ms |

---

## 3. Project Structure Recommendation

```
Alt-Data_Pulse-Dashboard/
├── ingest/
│   ├── pipeline.py                    # Existing: batch ETL
│   ├── predictor.py                   # Enhanced: sentiment feature
│   ├── fetch_*.py                     # Existing: data fetchers
│   │
│   ├── streaming/                     # NEW: Real-time ingestion
│   │   ├── __init__.py
│   │   ├── aggregator.py              # Stream aggregation + dedup
│   │   ├── integrators/
│   │   │   ├── __init__.py
│   │   │   ├── base.py                # Abstract integrator class
│   │   │   ├── lseg.py                # LSEG News WebSocket
│   │   │   ├── ravenpack.py           # RavenPack Sentiment WebSocket
│   │   │   ├── twitter.py             # Twitter Firehose WebSocket
│   │   │   ├── reddit.py              # Reddit API Polling
│   │   │   └── stocktwits.py           # StockTwits Polling
│   │   ├── cache.py                   # Redis connection + operations
│   │   ├── normalizer.py              # Schema normalization
│   │   └── filters.py                 # Brand, sentiment, text filters
│   │
│   └── alerting/                      # NEW: Alert system
│       ├── __init__.py
│       ├── evaluator.py               # Threshold evaluation
│       ├── dispatcher.py              # Multi-channel routing
│       └── channels/
│           ├── __init__.py
│           ├── dashboard.py           # In-app notifications
│           ├── email.py               # SMTP
│           └── slack.py               # Webhooks
│
├── dash_app/
│   ├── app.py                         # Enhanced: WebSocket layer
│   ├── charts.py                      # Enhanced: sentiment visualizations
│   ├── callbacks.py                   # NEW: WebSocket + streaming callbacks
│   ├── components/
│   │   ├── sentiment_badges.py        # NEW: sentiment indicators
│   │   ├── alert_panel.py             # NEW: notification center
│   │   ├── live_feed.py               # NEW: live news ticker
│   │   └── ...existing components...
│   └── store_schemas.py               # NEW: dcc.Store validation
│
├── server/                            # NEW: Flask + Socket.IO bridge
│   ├── __init__.py
│   ├── socketio_server.py             # Socket.IO app instance
│   ├── handlers/
│   │   ├── __init__.py
│   │   ├── stream_handlers.py         # Message routing from aggregator
│   │   ├── subscription.py            # Client subscriptions by brand
│   │   └── auth.py                    # Connection validation
│   └── middleware/
│       ├── __init__.py
│       ├── rate_limiter.py            # Prevent message flooding
│       └── message_validator.py       # Schema validation
│
├── data/
│   ├── clean_spend_daily.csv          # Existing
│   ├── clean_traffic_daily.csv        # Existing
│   ├── lseg_raw_estimates.csv         # Existing
│   │
│   ├── sentiment_cache.json           # NEW: latest sentiment scores
│   ├── news_archive_daily.csv         # NEW: daily sentiment aggregates
│   ├── alerts_state.json              # NEW: active alerts + state
│   └── stream_buffer/
│       ├── dedupe_cache.json          # Temporary: dedup tracking
│       └── batch_staging.parquet      # Staging for BigQuery
│
├── config/
│   ├── stream_sources.yaml            # NEW: provider credentials, subscriptions
│   ├── alert_rules.yaml               # NEW: thresholds, alert conditions
│   └── redis.yaml                     # NEW: Redis connection pool config
│
├── tests/
│   ├── streaming/
│   │   ├── test_aggregator.py         # NEW: unit tests
│   │   ├── test_integrators.py        # NEW: mock external APIs
│   │   └── test_cache.py              # NEW: Redis interaction
│   └── ...existing tests...
│
├── .planning/
│   └── research/
│       └── ARCHITECTURE.md            # This file
│
└── requirements.txt                   # Enhanced with streaming deps
    # NEW: python-socketio, python-engineio
    # NEW: aiohttp, websockets, redis
    # NEW: APScheduler (alerts)
```

---

## 4. Architectural Patterns

### 4.1 Dash Real-Time Update Patterns

#### Pattern A: dcc.Interval + Polling (Current / Conservative)
**When to use:** Stable data, predictable refresh frequency, simple UX

```python
# Current approach - works well for batch data
dcc.Interval(
    id="interval-component",
    interval=5 * 60 * 1000,  # 5 minutes
    n_intervals=0
)

@callback(
    Output("signal-kpis", "children"),
    Input("interval-component", "n_intervals")
)
def update_dashboard(n):
    signal = load_brand_signal(brand)
    return render_kpis(signal)
```

**Pros:**
- Simple, reliable, no browser compatibility issues
- Works with existing Dash architecture
- Load spreads evenly (all clients update at same time)

**Cons:**
- 5min latency for news/sentiment (unacceptable for trading)
- Wastes bandwidth if no data changed
- Spiky server load at interval boundaries

---

#### Pattern B: WebSocket + Server Push (Recommended for Sentiment)
**When to use:** Sub-second latency required, high-value signals (earnings announcements, sentiment spikes)

```python
# server/socketio_server.py
from flask import Flask
from flask_socketio import SocketIO, emit, join_room

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

@socketio.on("subscribe_brand")
def handle_subscribe(data):
    brand = data['brand']
    join_room(f"brand:{brand}")
    emit('subscription_confirmed', {'brand': brand})

@socketio.on("disconnect")
def handle_disconnect():
    print(f"Client disconnected")

# When aggregator receives new sentiment event:
def broadcast_sentiment_update(brand, sentiment_event):
    socketio.emit(
        'sentiment_update',
        sentiment_event,
        room=f'brand:{brand}'
    )
```

```javascript
// dash_app client-side (JavaScript)
const socket = io();

socket.on('connect', () => {
    // Subscribe to SBUX brand events
    socket.emit('subscribe_brand', { brand: 'SBUX' });
});

socket.on('sentiment_update', (event) => {
    // Update Dash store, which triggers callbacks
    document.getElementById('sentiment-store').setAttribute(
        'data-value',
        JSON.stringify(event)
    );
    // Trigger callback that re-renders charts
});
```

**Pros:**
- Sub-100ms latency (true real-time)
- Bidirectional communication
- Server can push without client polling
- Scales to thousands of connections with proper infrastructure

**Cons:**
- Requires stateful server (harder to scale)
- Browser WebSocket compatibility edge cases (older IE)
- More complex debugging

---

#### Pattern C: Server-Sent Events (SSE) - Middle Ground
**When to use:** Unidirectional push, simpler than WebSocket, good for alerts

```python
# Simpler than WebSocket, no back-channel needed
from flask import Flask, Response, stream_with_context
import json

@app.route('/stream/<brand>')
@stream_with_context
def stream_sentiment(brand):
    def generate():
        while True:
            # Pull from Redis stream
            event = redis_client.xread(
                {f'sentiment:{brand}': '0'},
                count=1,
                block=1000
            )
            if event:
                yield f"data: {json.dumps(event)}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream"
    )
```

```javascript
// Client: EventSource API (simpler than WebSocket)
const eventSource = new EventSource('/stream/SBUX');
eventSource.addEventListener('sentiment', (event) => {
    const data = JSON.parse(event.data);
    // Update dashboard
});
```

**Pros:**
- Simpler than WebSocket (HTTP/1.1 compatible)
- Unidirectional is often enough for dashboards
- Native browser EventSource API

**Cons:**
- Can't send data back to server (no alerts/filters)
- HTTP/1.1 connection overhead

---

### 4.2 Recommendation for Alt-Data Dashboard

**For Sentiment/News Layer:** WebSocket (Pattern B)
- Rationale: Sub-second updates are differentiator for trading signals; brand-specific subscriptions matter; alerts require back-channel

**For Consensus/Revenue Layer:** Continue dcc.Interval (Pattern A)
- Rationale: Updates every 5-60 min anyway; simpler ops; consensus doesn't change rapidly

**Hybrid Approach:**
```
┌─────────────────────────────────────────────────┐
│ Dash Application                                │
├─────────────────────────────────────────────────┤
│                                                 │
│  dcc.Interval (5min)                           │
│  ├─ Consensus, revenue, traffic (batch)        │
│  └─ Callbacks → charts update                  │
│                                                 │
│  WebSocket (real-time)                         │
│  ├─ News, sentiment spikes, alerts             │
│  └─ dcc.Store update → callbacks → badges      │
│                                                 │
│  User Actions (manual)                         │
│  └─ Refresh button, date selector              │
│                                                 │
└─────────────────────────────────────────────────┘
        ▲                           ▲
        │                           │
    dcc.Interval            Socket.IO Client
    callbacks                 messages
        │                           │
        └───────────────┬───────────┘
                        │
                   Dash Server
                   + Flask-SocketIO
```

---

## 5. Data Flow Diagrams

### 5.1 Stream Ingestion Flow (Real-Time)

```
EXTERNAL SOURCES                    STREAM LAYER                    AGGREGATION
─────────────────                   ────────────                   ────────────

LSEG News API
   (WebSocket)                      ┌──────────────────┐
      │                             │  Integrators     │
      └────────────────────────────▶│  (Manager)       │
                                    │                  │     ┌─────────────────┐
RavenPack Sentiment API             │  - LSEG          │     │   Aggregator    │
   (WebSocket)                      │  - RavenPack     │────▶│                 │
      │                             │  - Twitter       │     │ - Normalize     │
      └────────────────────────────▶│  - Reddit        │     │ - Brand filter  │
                                    │  - StockTwits    │     │ - Sentiment     │
Twitter Firehose                    │                  │     │   score         │
   (WebSocket)                      │  Connection      │     │ - Dedup         │
      │                             │  management      │     │ - Throttle      │
      └────────────────────────────▶└──────────────────┘     └────────┬────────┘
                                           ▲                         │
Reddit API                                 │                         ▼
   (HTTP Polling)                    Backpressure,              ┌──────────────┐
      │                              retry, circuit            │  Hot Cache   │
      └────────────────────────────┘  breaker                  │   (Redis)    │
                                                               │              │
StockTwits API                                              ┌──│  Latest     │
   (HTTP Polling)                                           │  │  sentiment  │
      │                                                     │  │  by brand   │
      └────────────────────────────────────────────────────┘  └──────────────┘
                                                                      │
                                                                      ▼
                                                            ┌──────────────────┐
                                                            │  Message Queue   │
                                                            │  (Redis Streams) │
                                                            └──────┬───────────┘
                                                                   │
                                                 ┌─────────────────┼──────────────┐
                                                 │                 │              │
                                                 ▼                 ▼              ▼
                                          Dashboard       Alert Evaluator   BigQuery
                                          (WebSocket      (Thresholds)      (Analytics)
                                           broadcast)
```

**Latency breakdown:**
- LSEG message → integrator: ~5ms
- Integrator → aggregator: ~50ms
- Aggregator dedup/filter: ~100ms
- Redis write: ~10ms
- Redis read by dashboard: ~10ms
- Dash callback + render: ~100-300ms
- **Total: 275-475ms** (acceptable for sentiment)

---

### 5.2 Batch Processing Flow (Existing, Enhanced)

```
SCHEDULED TASKS (Every 1-60 minutes)
────────────────────────────────────

fetch_consensus.py          fetch_traffic.py          fetch_market_data.py
   (LSEG Refinitiv)            (BigQuery)                (yfinance + FRED)
        │                            │                          │
        └────────────────────────────┼──────────────────────────┘
                                     │
                                     ▼
                          ┌──────────────────────┐
                          │  Data Validation     │
                          │  - Schema check      │
                          │  - Null handling     │
                          │  - Range validation  │
                          └──────┬───────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────────┐
                    │  Merge with sentiment data  │
                    │  (from Redis hot cache)     │
                    └──────┬──────────────────────┘
                           │
                ┌──────────┴──────────┐
                │                     │
                ▼                     ▼
           CSV (local)         BigQuery (warehouse)
           (cold store)        (analytics + history)
                │                     │
                └──────────┬──────────┘
                           │
                           ▼
                     Predictor Model
                  (Updated features)
                           │
                           ▼
                     Dashboard Display
                    (Next interval tick)
```

---

### 5.3 Alert Evaluation Flow

```
MESSAGE QUEUE                   ALERT EVALUATOR              DISPATCHER
(Redis Streams)                 (Threshold Engine)           (Multi-channel)
────────────────                ───────────────────          ─────────────

Sentiment event:          ┌──────────────────────┐         Dashboard
  {                       │  Load alert rules    │         (In-app badge)
    brand: 'SBUX',        │  from alert_rules.   │              │
    source: 'LSEG',       │  yaml:               │              │
    sentiment: -0.85,     │                      │              ▼
    time: 2026-01-22...   │  - SBUX sentiment    │     ┌─────────────────┐
  }                       │    < -0.80: ALERT    │     │ Dash notification
       │                  │                      │     │ Store update
       ▼                  │  Compare event       │     │ Callback →
    ┌────────────────┐    │  score vs threshold  │     │   render badge
    │ In evaluation  │    │                      │     └─────────────────┘
    │ queue          │    │  If triggered:       │
    └────┬───────────┘    │    - Log event       │     Email
         │                │    - Route to        │     (SMTP)
         │                │      dispatcher      │            │
         │                │    - Emit WebSocket  │            ▼
         │                │      message         │     ┌─────────────────┐
         └───────────────▶└──────────┬───────────┘     │ SMTP server
                                     │                 │ → user@example
                                     │                 └─────────────────┘
                                     │
                           ┌─────────┼─────────┐       Slack
                           │                   │       (Webhook)
                           │                   │            │
                           ▼                   ▼            ▼
                      Dashboard          Alert State    ┌─────────────────┐
                      (WebSocket          (Redis)       │ Slack API
                       emit)              - Mark         │ → #trading
                                          - Dismiss      │   notification
                                          - Expire       └─────────────────┘
```

---

### 5.4 Dashboard State Management (WebSocket + dcc.Interval Hybrid)

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    DASH CLIENT STATE MACHINE                              │
└──────────────────────────────────────────────────────────────────────────┘

┌─ Initialization ─┐
│ - Load from      │
│   local storage  │
│ - Subscribe to   │
│   WebSocket      │
└────────┬─────────┘
         │
         ▼
    ┌─────────────────────────────────────────┐
    │  Ready (listening for updates)          │
    │                                          │
    │  dcc.Store Components:                   │
    │  - sentiment-store: {brand, score, ts}  │
    │  - alerts-store: {active[], dismissed}  │
    │  - news-store: {recent_items[]}        │
    │                                          │
    │  Callbacks registered for:               │
    │  - WebSocket messages (real-time)       │
    │  - dcc.Interval (5min batch)            │
    │  - Manual refresh button                │
    └─────────────┬───────────────────────────┘
                  │
    ┌─────────────┼─────────────┐
    │             │             │
    │             ▼             ▼
WebSocket    dcc.Interval   User Action
message      (5 min)        (button click)
    │             │             │
    └─────────────┼─────────────┘
                  │
                  ▼
         ┌────────────────────┐
         │ UPDATE STATE       │
         │ (merge into Store) │
         └────────┬───────────┘
                  │
                  ▼
         ┌────────────────────┐
         │ VALIDATE DATA      │
         │ - Null checks      │
         │ - Type casting     │
         │ - De-duplicate     │
         └────────┬───────────┘
                  │
                  ▼
         ┌────────────────────┐
         │ TRIGGER CALLBACKS  │
         │ Pattern:           │
         │ Input: Store ID    │
         │ Output: Charts     │
         └────────┬───────────┘
                  │
                  ▼
         ┌────────────────────┐
         │ RENDER             │
         │ - Chart update     │
         │ - Badge update     │
         │ - Alert toast      │
         └────────────────────┘

Key dcc.Store Schemas:
{
  "sentiment-store": {
    "SBUX": { "score": -0.42, "source": "twitter", "count": 125, "ts": "2026-01-22T14:32:00Z" },
    "MCD": { "score": 0.18, "source": "reddit", "count": 48, "ts": "2026-01-22T14:30:45Z" }
  },
  "alerts-store": {
    "active": [
      { "id": "alert_1", "brand": "SBUX", "type": "sentiment_spike", "severity": "high", "ts": "..." }
    ],
    "dismissed": []
  },
  "news-store": {
    "items": [
      { "headline": "...", "source": "LSEG", "sentiment": -0.6, "brand": "SBUX", "ts": "..." }
    ]
  }
}
```

---

## 6. Integration Points for External Services

### 6.1 LSEG News & Sentiment

**Current:** HTTP polling, 2-minute interval
**Proposed:** WebSocket real-time stream

```python
# ingest/streaming/integrators/lseg.py
class LSEGNewsIntegrator:
    """Connect to LSEG Refinitiv real-time news API via WebSocket."""

    async def connect(self):
        """Establish WebSocket connection."""
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(
                f"wss://realtime-news-api.lseg.com/v1/stream",
                headers={"Authorization": f"Bearer {self.api_key}"}
            ) as ws:
                await self.subscribe_brands(ws)
                async for msg in ws:
                    await self.handle_message(msg)

    async def subscribe_brands(self, ws):
        """Subscribe to QSR brand news streams."""
        brands_to_subscribe = [
            {"ticker": "SBUX.O", "source": "news"},
            {"ticker": "MCD", "source": "news"},
            # ...
        ]
        for brand in brands_to_subscribe:
            await ws.send_json({"action": "subscribe", "params": brand})

    async def handle_message(self, msg):
        """Process incoming news message."""
        event = json.loads(msg.data)
        normalized = {
            "source": "lseg",
            "headline": event["headline"],
            "body": event.get("body", ""),
            "brand": self.normalize_brand(event["ticker"]),
            "published_at": event["timestamp"],
            "url": event.get("url"),
            "sentiment": None,  # LSEG provides separately
        }
        await self.aggregator.queue_event(normalized)
```

**Data contract:**
```json
{
  "source": "lseg",
  "headline": "Starbucks Q1 sales growth slows amid...",
  "body": "...",
  "brand": "SBUX",
  "published_at": "2026-01-22T14:30:00Z",
  "url": "https://...",
  "sentiment": null,
  "tags": ["earnings", "revenue"]
}
```

---

### 6.2 RavenPack Sentiment (via WRDS)

**Current:** None (data available but unused)
**Proposed:** Scheduled ETL → Redis → Dashboard

```python
# ingest/streaming/integrators/ravenpack.py
class RavenPackIntegrator:
    """Fetch pre-scored sentiment from WRDS RavenPack dataset."""

    def fetch_latest_sentiment(self):
        """Query WRDS for latest RavenPack sentiment scores."""
        query = """
        SELECT
          ticker,
          event_date,
          event_sentiment_score,
          event_relevance_score,
          story_count
        FROM ravenpack_events
        WHERE ticker IN ('SBUX', 'MCD', 'CMG', 'DPZ', 'DNKN', 'WEN')
          AND event_date >= CURRENT_DATE - INTERVAL 1 DAY
        ORDER BY event_date DESC
        """
        df = self.wrds_conn.raw_sql(query)
        return df

    def normalize_to_events(self, df):
        """Convert WRDS output to standard event format."""
        for _, row in df.iterrows():
            event = {
                "source": "ravenpack",
                "brand": self.normalize_ticker(row['ticker']),
                "sentiment": float(row['event_sentiment_score']),
                "relevance": float(row['event_relevance_score']),
                "story_count": int(row['story_count']),
                "published_at": row['event_date'],
            }
            yield event
```

**Scheduled invocation (APScheduler):**
```python
# server/scheduler.py
from apscheduler.schedulers.background import BackgroundScheduler

scheduler = BackgroundScheduler()

# Update RavenPack sentiment every 30 minutes
scheduler.add_job(
    RavenPackIntegrator().fetch_and_cache,
    'interval',
    minutes=30,
    id='ravenpack-sentiment'
)

scheduler.start()
```

---

### 6.3 Twitter/X Firehose (Optional, Advanced)

**Cost:** $5k+/month for enterprise Firehose
**Latency:** 1-3 seconds (near real-time)

```python
# ingest/streaming/integrators/twitter.py
class TwitterIntegrator:
    """Stream tweets mentioning QSR brands via Twitter API v2 WebSocket."""

    async def connect(self):
        """Connect to Twitter filtered stream."""
        search_query = self.build_brand_query()  # OR'd ticker:SBUX OR ...

        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(
                "wss://stream.twitter.com/2/tweets/search/stream",
                headers={"Authorization": f"Bearer {self.bearer_token}"}
            ) as ws:
                # Subscribe to filtered stream
                await ws.send_json({"type": "ADD_RULES", "data": [{"value": search_query}]})

                async for msg in ws:
                    await self.handle_tweet(msg)

    def build_brand_query(self):
        """Build Twitter search query for QSR brands."""
        return " OR ".join([
            "(ticker:SBUX OR @Starbucks)",
            "(ticker:MCD OR @McDonalds)",
            "(ticker:CMG OR @ChipotleTweets)",
            # ...
        ])

    async def handle_tweet(self, msg):
        """Process incoming tweet."""
        tweet_data = json.loads(msg.data)

        # Quick sentiment estimate (or call external API)
        sentiment = self.quick_sentiment_estimate(tweet_data['text'])

        event = {
            "source": "twitter",
            "brand": self.extract_brand_from_tweet(tweet_data),
            "text": tweet_data["text"],
            "author_followers": tweet_data["author_id"],  # Would need separate lookup
            "engagement": tweet_data.get("public_metrics", {}).get("like_count", 0),
            "sentiment": sentiment,
            "published_at": tweet_data["created_at"],
            "tweet_id": tweet_data["id"],
        }
        await self.aggregator.queue_event(event)
```

**Decision:** Keep optional, start with LSEG + RavenPack, add Twitter if needed for social sentiment.

---

### 6.4 Reddit API (Polling)

**Cost:** Free (rate limited)
**Latency:** 1-5 minutes (acceptable for social)

```python
# ingest/streaming/integrators/reddit.py
class RedditIntegrator:
    """Poll Reddit for r/stocks and brand-specific subreddit mentions."""

    def fetch_latest_mentions(self):
        """Search Reddit for QSR brand mentions."""
        subreddits = ["stocks", "wallstreetbets", "options", "investing"]
        for subreddit in subreddits:
            posts = self.reddit_client.subreddit(subreddit).search(
                "SBUX OR Starbucks",
                time_filter="hour",
                limit=50
            )
            for post in posts:
                event = {
                    "source": "reddit",
                    "brand": "SBUX",
                    "text": post.title + " " + post.selftext,
                    "subreddit": subreddit,
                    "upvotes": post.score,
                    "comments": post.num_comments,
                    "sentiment": self.quick_sentiment_estimate(post.title),
                    "published_at": datetime.fromtimestamp(post.created_utc),
                    "post_id": post.id,
                }
                yield event
```

**Invocation:** Every 5 minutes via APScheduler

---

## 7. Anti-Patterns to Avoid

### 7.1 Push Everything to WebSocket
**Anti-pattern:** Broadcasting every data point to all connected clients
**Problem:** Client browsers receive 1000s of messages/sec → CPU spike → unresponsive UI

**Solution:** Aggregate/throttle on server
```python
# ✗ BAD: Send raw stream
for event in raw_stream:
    socketio.emit('update', event, broadcast=True)

# ✓ GOOD: Throttle and aggregate
from collections import defaultdict
from datetime import datetime, timedelta

last_broadcast = defaultdict(lambda: datetime.min)
throttle_seconds = 0.5

for event in raw_stream:
    brand = event['brand']
    now = datetime.now()

    if (now - last_broadcast[brand]).total_seconds() > throttle_seconds:
        socketio.emit('update', event, room=f'brand:{brand}')
        last_broadcast[brand] = now
```

---

### 7.2 Mixing Real-Time & Batch Logic
**Anti-pattern:** Same callback handles both interval-based and WebSocket updates
**Problem:** Race conditions, inconsistent state, hard to debug

**Solution:** Separate callback layers
```python
# ✗ BAD: Single callback tries to handle both
@callback(
    Output("chart", "figure"),
    [
        Input("interval", "n_intervals"),      # Batch trigger
        Input("sentiment-store", "modified_timestamp"),  # Real-time trigger
    ]
)
def update_chart(n, ts):
    # Confusing: which path are we on?
    signal = load_brand_signal(brand)
    return create_chart(signal)

# ✓ GOOD: Separate, well-named callbacks
@callback(
    Output("kpi-batch", "children"),
    Input("interval", "n_intervals")
)
def update_batch_kpis(n):
    """Update KPIs from 5-minute batch data."""
    signal = load_brand_signal(brand)
    return render_kpis(signal)

@callback(
    Output("sentiment-badge", "children"),
    Input("sentiment-store", "data")
)
def update_sentiment_badge(sentiment_data):
    """Update sentiment indicator from real-time stream."""
    if not sentiment_data:
        return None
    return render_badge(sentiment_data)
```

---

### 7.3 Unbounded Message Queues
**Anti-pattern:** Queue grows without bounds; Redis memory fills; OOM crash

**Solution:** Set TTL and max size
```python
# ✗ BAD: Messages pile up forever
redis_client.xadd('sentiment:stream', {'data': event})

# ✓ GOOD: Bounded stream with TTL
redis_client.xadd(
    'sentiment:stream',
    {'data': json.dumps(event)},
    maxlen=10000,  # Keep only last 10k messages
    approximate=False
)

# Also set expiry
redis_client.expire('sentiment:stream', 3600)  # 1 hour TTL
```

---

### 7.4 Synchronous I/O in Stream Handler
**Anti-pattern:** Block on external API calls in WebSocket handler
**Problem:** One slow API call blocks entire stream

**Solution:** Use async/await
```python
# ✗ BAD: Blocking
def handle_sentiment(event):
    # This blocks all other WebSocket messages!
    lseg_news = requests.get("https://lseg.com/api/...")
    event['extra_data'] = lseg_news.json()
    broadcast(event)

# ✓ GOOD: Async
async def handle_sentiment(event):
    # Other WebSocket messages can proceed
    lseg_news = await aiohttp.get("https://lseg.com/api/...")
    event['extra_data'] = await lseg_news.json()
    broadcast(event)
```

---

### 7.5 No Deduplication
**Anti-pattern:** Same news headline appears 3x in dashboard from different sources
**Problem:** User confusion, alerts fire multiple times, cluttered UI

**Solution:** Deduplicate by content hash
```python
# ingest/streaming/aggregator.py
import hashlib

class Aggregator:
    def __init__(self):
        self.seen_hashes = set()

    async def queue_event(self, event):
        """Deduplicate before queueing."""
        # Hash headline + source to deduplicate same story from multiple sources
        content_hash = hashlib.md5(
            f"{event['headline']}:{event['source']}".encode()
        ).hexdigest()

        if content_hash not in self.seen_hashes:
            self.seen_hashes.add(content_hash)
            await self.redis_queue.xadd('events', {'data': json.dumps(event)})
```

---

### 7.6 No Circuit Breaker
**Anti-pattern:** External API goes down; app keeps hammering it with retries
**Problem:** Wasted bandwidth, cascading failures, unresponsive app

**Solution:** Implement circuit breaker
```python
# ingest/streaming/integrators/base.py
from circuitbreaker import circuit

class BaseIntegrator:
    @circuit(failure_threshold=5, recovery_timeout=60)
    async def connect_with_breaker(self):
        """Attempt connection; break after 5 failures."""
        try:
            await self.connect()
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            raise

    # After 5 failures, circuit opens for 60 seconds
    # Requests fail fast instead of hanging
```

---

### 7.7 Global State in Callbacks
**Anti-pattern:** Store brand, sentiment data in global variables
**Problem:** Race conditions, hard to test, thread-unsafe

**Solution:** Use dcc.Store for state
```python
# ✗ BAD: Global state
current_sentiment = {}  # Shared across requests!

@callback(Output("chart", "figure"), Input("interval", "n_intervals"))
def update(n):
    global current_sentiment
    current_sentiment = fetch_latest()  # Race condition!
    return render_chart(current_sentiment)

# ✓ GOOD: dcc.Store (per-session or global)
dcc.Store(id='sentiment-store', data={}, storage_type='memory')

@callback(
    Output('sentiment-store', 'data'),
    Input('interval', 'n_intervals')
)
def update_store(n):
    """Update store, not global variable."""
    return fetch_latest()

@callback(
    Output('chart', 'figure'),
    Input('sentiment-store', 'data')
)
def render_from_store(sentiment_data):
    """Read from store, not global."""
    return render_chart(sentiment_data)
```

---

### 7.8 No Alert Deduplication
**Anti-pattern:** User gets email alert every minute for same sentiment spike
**Problem:** Alert fatigue, user disables alerts

**Solution:** Track alert state
```python
# ingest/alerting/evaluator.py
class AlertEvaluator:
    def __init__(self):
        self.alert_state = {}  # {brand: {alert_id: last_triggered}}

    def should_alert(self, brand, alert_id, current_value):
        """Only alert once per event, unless threshold changes."""
        key = f"{brand}:{alert_id}"

        # Check if this exact alert was triggered recently
        if key in self.alert_state:
            last_triggered = self.alert_state[key]
            if (datetime.now() - last_triggered).total_seconds() < 300:
                return False  # Already alerted in last 5 minutes

        # New alert or threshold changed
        self.alert_state[key] = datetime.now()
        return True
```

---

## 8. Implementation Roadmap

### Phase 1: Stream Foundation (Week 1)
- [ ] Set up Flask + Socket.IO server
- [ ] Implement Redis connection pool + schema
- [ ] Create Stream Aggregator base class
- [ ] Build LSEG integrator (WebSocket)
- [ ] Add Dash WebSocket client-side handler

### Phase 2: Data Aggregation (Week 2)
- [ ] Implement normalizer for brand/sentiment mapping
- [ ] Build deduplication logic
- [ ] Add brand filter + throttling
- [ ] Create dcc.Store schemas for sentiment/alerts/news
- [ ] Test aggregator with mock data

### Phase 3: Multi-Source Feeds (Week 3)
- [ ] Implement RavenPack integrator (scheduled polling)
- [ ] Add Reddit integrator (optional)
- [ ] Add StockTwits integrator (optional)
- [ ] Build alert evaluator & dispatcher
- [ ] Test end-to-end sentiment flow

### Phase 4: Dashboard Integration (Week 4)
- [ ] Create sentiment badge component
- [ ] Build alert panel + notification center
- [ ] Create live news ticker
- [ ] Integrate sentiment into predictor model
- [ ] Add sentiment charts + visualizations

### Phase 5: Hardening (Week 5)
- [ ] Add comprehensive error handling
- [ ] Implement rate limiting + backpressure
- [ ] Load test with thousands of messages
- [ ] Add monitoring & alerting on stream health
- [ ] Document runbook + deployment

---

## 9. Unresolved Questions

1. **Twitter API:** Is $5k+/month spend justified for Twitter Firehose, or should we rely on LSEG + Reddit?
   - Decision needed: Proceed with Twitter or defer?

2. **Sentiment Scoring:** For sources without pre-scored sentiment (Twitter, Reddit), which NLP provider should we use?
   - Options: HuggingFace models (free, self-hosted), AWS Comprehend (managed), OpenAI (expensive)
   - Recommendation: Start with HuggingFace, evaluate quality

3. **Alert Email Domain:** Should alerts come from `alerts@dashboard.com` or company domain?
   - Affects SPF/DKIM configuration
   - Decision needed: Which domain?

4. **Redis Cluster vs Single Instance:** For production, should we use Redis Cluster (HA) or single instance with RDB persistence?
   - Single instance: Simpler, cheaper, risks data loss on crash
   - Cluster: More reliable, higher cost (~3x)
   - Recommendation: Start with single instance + daily snapshots to GCS; upgrade if needed

5. **Audit Trail Retention:** How long should we keep alert history in BigQuery?
   - 30 days: Cheaper, regulatory minimum
   - 1 year: Better for analysis/backtesting
   - Recommendation: 90 days (quarterly earnings cycle)

6. **Brand Expansion:** Should we support non-QSR brands (retail, tech)?
   - Affects filtering logic, data sources, model training
   - Recommendation: QSR-only for now; revisit if investor demand

7. **Sentiment Threshold Tuning:** What sentiment thresholds should trigger alerts?
   - -0.80 and below: High confidence bear signal
   - +0.80 and above: High confidence bull signal
   - Or more granular by brand?
   - Recommendation: Start with ±0.75, measure false positive rate, adjust

---

## Sources

- [An adaptive and real-time based architecture for financial data integration](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-019-0260-x)
- [Top 16 Sentiment Analysis Tools to Consider in 2026](https://sproutsocial.com/insights/sentiment-analysis-tools/)
- [Financial institutions advance mission-critical workloads and Agentic AI at re:Invent 2025](https://aws.amazon.com/blogs/industries/financial-institutions-advance-mission-critical-workloads-and-agentic-ai-at-reinvent-2025/)
- [MCP-Powered Financial AI Workflows on Databricks](https://www.databricks.com/blog/mcp-powered-financial-ai-workflows-databricks)
- [Ultimate Guide to Sentiment Analysis in Finance](https://accioanalytics.io/insights/ultimate-guide-to-sentiment-analysis-in-finance/)
- [Interactive Stock Sentiment Platform Features - StockGeist.ai](https://www.stockgeist.ai/stock-sentiment-features/)

---

*Research completed: 2026-01-22*
*Architecture revision: v1.0*
*Next step: Review findings with stakeholders, finalize Phase 1 plan*
