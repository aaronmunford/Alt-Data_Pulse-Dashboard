# Real-Time Sentiment Dashboard: Features Research

**Date:** January 22, 2026
**Domain:** QSR Equity Sentiment Analytics
**Context:** Adding sentiment layer to Alt-Data Pulse Dashboard with LSEG/Refinitiv news, RavenPack via WRDS, and social data

---

## 1. Table Stakes (Expected Features)

Features that traders expect from any professional sentiment dashboard. Absence = non-competitive.

| Feature | Complexity | Notes |
|---------|-----------|-------|
| **Real-Time News Feed** | Low | Display latest headlines with source, timestamp, sentiment score |
| **Sentiment Scoring (-100 to +100)** | Medium | Standardized scale like RavenPack (41-bin granularity preferred over binary) |
| **Historical Sentiment Trend** | Low | Sparkline/chart showing 24h, 1w, 1m rolling sentiment average |
| **News Source Filtering** | Low | Toggle filters: News (LSEG), RavenPack proprietary, Social (Twitter/Reddit/StockTwits) |
| **Brand-Level Sentiment** | Medium | Aggregate sentiment by QSR ticker (SBUX, MCD, CMG, etc.) across all sources |
| **Competitor Sentiment Tracking** | Low | View sentiment for entire QSR cohort, not just holding |
| **Sentiment Relevance Score** | Medium | Not all mentions equally important; weight by relevance (RavenPack native feature) |
| **Drill-Down to Source** | Low | Click sentiment score → see underlying news that drove it |
| **Mobile-Responsive Design** | Medium | Dashboard usable on tablet/phone (traders monitor on secondary screens) |
| **Performance Metrics** | Medium | Show historical win rate: how often positive sentiment beat next-day returns? |

---

## 2. Differentiators (Competitive Advantage)

Features that separate elite platforms from commodity dashboards. Justify investment for v2.0.

| Feature | Complexity | Competitive Value | Implementation Notes |
|---------|-----------|-------------------|----------------------|
| **Sentiment Divergence Alerts** | High | When consensus (LSEG SmartEst) conflicts with social sentiment, highlight anomaly | Combine structured news + social feeds; flag when 80th percentile bullish |
| **Correlated Event Detection** | High | Detect that negative QSR sector sentiment correlates with macro recession fears, not brand-specific issues | NLP on news entities (sector, macro) + statistical correlation |
| **Sentiment Term Structure** | Medium | Show intraday sentiment curve (morning pessimistic → afternoon bullish trend) to spot inflection points | Aggregate by hourly buckets with volume weighting |
| **AI-Summarized News Context** | High | "Why is sentiment negative?" — auto-generate 2-sentence executive summary per news spike | Use Claude API or in-house LLM fine-tuned on financial language |
| **Sentiment + Alternative Data Fusion** | High | Show: "Traffic up 15% vs. sentiment -20%" → divergence opportunity signal | Link predictor.py output to sentiment dashboard |
| **Customizable Alert Rules** | Medium | Let traders define: "Alert if sentiment drops >30 pts in <2h" or "Alert if social bullish but news bearish" | Rule builder UI + webhook/email integration |
| **Nowcasting Economic Activity** | Medium | RavenPack shows sentiment can predict CDS spreads; correlate QSR sentiment with macro indicators | Advanced: lag analysis of sentiment vs. actual earnings |
| **Social Influence Metrics** | Medium | Track which social voices drive price: high-follower Twitter accounts vs. StockTwits retail chatter | Weight by follower count, account age, historical accuracy |
| **Sentiment-Driven Backtesting** | High | Show: "A simple rule of 'go long when sentiment >+50 for 3 days' yields 12% CAGR" | Integrate historical sentiment data with OHLCV |
| **Competitor Intelligence** | Medium | Competitor's bad news often positive for your holding; auto-highlight inverse sentiment correlations | Pivot table: cross-brand sentiment correlation matrix |

---

## 3. Anti-Features (Avoid These)

Commonly requested features that create more problems than value.

| Anti-Feature | Why It Fails | Better Alternative |
|--------------|-------------|-------------------|
| **Raw Tweet/Reddit Volume Only** | High noise, no signal. Retail chatter doesn't predict price; crowded retail trades are often inversely correlated. | Use RavenPack + LSEG (curated, vetted sources) weighted by relevance score |
| **Binary Sentiment (Bullish/Bearish)** | Loses nuance. Neutral sentiment != no opinion; it often precedes whipsaw. Use granular scale (41-bin RavenPack preferred). | Adopt 41-bin or at minimum 5-7 tier system (very bearish, bearish, neutral, bullish, very bullish) |
| **Sentiment-Only Trade Signals** | ~5% of sentiment changes have causal relationship to price. Overfitting risk. | Sentiment as *confirmation*, not primary signal. Require 2+ signals to align (alt-data + sentiment + macro) |
| **Alert Fatigue (>5 alerts/day)** | Traders ignore alerts after day 1. Kill signal efficacy. | Strict alert filtering: high-confidence rules only, weekly review of false-positive rate |
| **No Latency Disclosures** | Bloomberg Terminal data arrives <100ms; if your LSEG data is 5-minute delayed, don't claim "real-time." | Explicitly state update frequency per source (LSEG: 15s, RavenPack: 1h, StockTwits: 5m) |
| **Sarcasm Detection Assumed** | NLP struggles with "GREAT, MCD is up 0.5% to $95. Still overvalued." Sentiment models miss sarcasm. | Provide live feed drill-down so traders verify context manually; flag high-sarcasm sources with lower confidence |
| **No Model Audit Trail** | Traders want to know: which sources drove sentiment shift? GDPR/audit requires transparency. | Store source-level contributions to aggregate sentiment; show waterfall breakdown |
| **Unlimited Historical Data** | Sentiment models drift over time. 3-year-old RavenPack sentiment may not predict 2026 price. | Explicitly limit historical lookback (suggest 6-12 months max); flag if model retraining is stale |
| **Visual Overload** | Too many gauges, heatmaps, sparklines on one screen = decision paralysis. | Guided hierarchy: lead with brand sentiment, then offer drill-down for power users |
| **Email Alerts for Every Move** | Notification fatigue. Traders mute alerts. | Batch alerts (hourly digest) or threshold-based (only alert if change >threshold for 5+ minutes) |

---

## 4. Feature Dependencies Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                      CORE DATA INGESTION                         │
├─────────────────────────────────────────────────────────────────┤
│  • LSEG News Feed (via fetch_consensus.py)                      │
│  • RavenPack Sentiment via WRDS (via Python API)                │
│  • Twitter/Reddit/StockTwits Social Scraper (new)               │
│  • Market OHLCV (existing: fetch_market_data.py)                │
└─────────────────┬───────────────────────────────────────────────┘
                  │
        ┌─────────▼──────────┐
        │  Sentiment Fusion   │
        │  Engine (New Class) │
        └─────────┬───────────┘
                  │
     ┌────────────┴────────────┐
     │                         │
┌────▼──────────────┐   ┌──────▼───────────────┐
│ Brand Aggregation │   │ Temporal Bucketing   │
│ (by ticker)       │   │ (hourly, daily, 1m) │
└────┬──────────────┘   └──────┬───────────────┘
     │                         │
     └────────────┬────────────┘
                  │
     ┌────────────▼──────────────┐
     │  Sentiment + Alt-Data      │
     │  Fusion (link to           │
     │  predictor.py output)      │
     └────────────┬───────────────┘
                  │
          ┌───────┴──────────┐
          │                  │
   ┌──────▼─────────┐  ┌─────▼──────────┐
   │ Alert Engine   │  │ Dashboard UI   │
   │ (rule builder) │  │ (Streamlit)    │
   └──────┬─────────┘  └─────┬──────────┘
          │                  │
   ┌──────▼─────────┐  ┌─────▼──────────┐
   │Email + SMS     │  │ Live Feed      │
   │Webhooks        │  │ Drill-Down     │
   └────────────────┘  └────────────────┘

DEPENDENCY CRITICAL PATH:
Data Ingestion → Sentiment Fusion → Aggregation → Dashboard
                                 ↓
                         Alert Rules + Backtesting
```

**Critical Dependencies:**
1. **LSEG News Ingestion** must succeed before sentiment aggregation (no fallback)
2. **RavenPack WRDS API** access required; plan 1h+ delayed batch load as fallback
3. **Social Data Scraper** optional at MVP; can launch in v2.1 (not critical path)
4. **Alt-Data Fusion** (alt-data + sentiment) requires predictor.py output; ensure time-alignment
5. **Alert System** has hard dependency on aggregated sentiment schema

---

## 5. MVP Definition for v2.0

**Goal:** Add sentiment *layer* to existing dashboard without refactoring core predictor logic.

### MVP Requirements (Must-Have)

1. **LSEG News Sentiment Widget**
   - Fetch latest news via existing `fetch_consensus.py`
   - Display 5-10 recent headlines with source, timestamp
   - Overlay simple sentiment badge (Positive/Neutral/Negative)
   - No sentiment scoring yet; use LSEG native SmartEstimate sentiment if available

2. **Daily Sentiment Aggregation by Brand**
   - Ingest 1x/day: RavenPack via WRDS (batch schedule, 1-2h delay acceptable)
   - Aggregate across all QSR brands (SBUX, MCD, CMG, WEN, etc.)
   - Store in CSV: `data/sentiment_daily.csv` with columns:
     ```
     date, brand, news_sentiment, social_sentiment, avg_sentiment, volume, sources_count
     ```

3. **Sentiment Dashboard Panel** (Streamlit)
   - Single-page widget showing:
     - **Current Brand Sentiment** (Gauge: -100 to +100)
     - **24h Sentiment Trend** (sparkline)
     - **Recent Headlines** (2-3 bullet points with source)
   - Toggle view: Current brand vs. QSR cohort
   - No interactivity required yet

4. **Basic Sentiment Alert**
   - Email alert if daily sentiment drops >40 points vs. prior day
   - Subject: `SBUX Sentiment Alert: -50 → -90 in 24h`
   - Body: Top 2 negative headlines driving drop
   - Frequency: 1x/day max (prevent fatigue)

5. **Data Quality Dashboard**
   - Table: Data freshness per source
     - LSEG: Last update timestamp
     - RavenPack: Last batch load
     - Social: Placeholder "Not yet available"
   - Warn if data stale >24h

### MVP Exclusions (v2.1)

- [ ] Real-time social data (Twitter, Reddit, StockTwits) — design scaffolding only
- [ ] Sentiment divergence alerts (requires 2+ sources mature first)
- [ ] Sentiment + alt-data fusion visualization
- [ ] Backtesting framework (MVP tracks sentiment only)
- [ ] Customizable alert rules UI (hardcoded thresholds OK for MVP)

### Success Criteria for MVP

- [ ] Dashboard loads sentiment data for all 4 QSR brands
- [ ] LSEG news appears within 30 minutes of publication
- [ ] RavenPack data updates 1x/day (batch)
- [ ] Email alerts trigger with <10% false positive rate (test on 1 month historical)
- [ ] Dashboard runs on existing Streamlit app with <2s load time
- [ ] No data pipeline breaks (fallback to demo data if ingestion fails)

---

## 6. Feature Prioritization Matrix

**Axes:** Impact (Y) vs. Effort (X) | **Priority:** (Impact / Effort) Score

```
HIGH IMPACT
     ▲
     │
100  │  ① Sentiment Fusion        ⓫ Sentiment +
     │     Engine                   Alt-Data
     │     (Medium Effort)           (High Effort)
     │
 80  │  ② News Feed Widget       ⓬ Sentiment
     │     (Low Effort)             Backtesting
     │                              (High Effort)
 60  │  ③ Daily Aggregation      ⓭ Divergence
     │  ④ Email Alerts            Alerts
     │     (Low Effort)             (High Effort)
     │
 40  │  ⑤ Data Quality Dashboard ⓮ Customizable
     │     (Low Effort)             Rules
     │                              (Medium Effort)
 20  │
     │  ⑥ Mobile UI              ⑦ Source Filtering
     │     (High Effort)            (Low Effort)
     │
 0   └──────────────────────────────────────────► LOW IMPACT
     0    LOW EFFORT                HIGH EFFORT  100
```

### Prioritized Backlog (ROI Score)

| Rank | Feature | Impact | Effort | ROI | Timeline | Owner |
|------|---------|--------|--------|-----|----------|-------|
| 1 | News Feed Widget (LSEG) | 90 | 20 | 4.5 | Week 1 | [Design] |
| 2 | Sentiment Fusion Engine | 85 | 40 | 2.1 | Weeks 2-3 | [Backend] |
| 3 | Daily Sentiment Aggregation | 80 | 30 | 2.7 | Week 2 | [Data] |
| 4 | Email Alert System | 75 | 25 | 3.0 | Week 3 | [DevOps] |
| 5 | Data Quality Dashboard | 50 | 15 | 3.3 | Week 4 | [Data] |
| 6 | Source Filtering UI | 60 | 20 | 3.0 | Week 4 | [Design] |
| 7 | Sentiment + Alt-Data Fusion | 85 | 50 | 1.7 | Weeks 5-6 | [Quant] |
| 8 | Competitor Sentiment Tracking | 65 | 30 | 2.2 | Week 5 | [Data] |
| 9 | Sentiment Divergence Alerts | 80 | 60 | 1.3 | Weeks 6-7 | [Quant] |
| 10 | AI-Summarized Context | 70 | 70 | 1.0 | Weeks 7-8 | [ML] |
| 11 | Sentiment Backtesting | 75 | 80 | 0.9 | Weeks 8-9 | [Quant] |
| 12 | Customizable Alert Rules | 60 | 50 | 1.2 | Weeks 9-10 | [Backend] |

---

## 7. Industry Benchmarks

### Bloomberg Terminal (Premium Tier)
- **Sentiment Update Latency:** <100ms (proprietary newswires)
- **Granularity:** 41+ sentiment bins
- **Coverage:** 7+ news sources, real-time weighting
- **Alert Limit:** Unlimited custom rules
- **Cost:** $24k-30k/year per terminal

### Refinitiv Eikon (Professional)
- **Sentiment Update:** Real-time for news, 1-5min for analytics
- **Granularity:** Binary or scored (depends on product tier)
- **Coverage:** 40,000+ sources (MRN service)
- **Alert Limit:** 50-100 custom rules
- **Cost:** $15k-20k/year

### RavenPack (Data Feed)
- **Sentiment Update:** 1-2h batch (via WRDS), real-time direct API
- **Granularity:** 41-bin sentiment (industry-leading)
- **Coverage:** 40,000+ sources across 13 languages
- **Backtesting:** Yes, with historical sentiment scores
- **Cost:** $5k-15k/month depending on coverage

### StockTwits (Retail Sentiment)
- **Update:** Real-time
- **Granularity:** 0-100 bullish/bearish score
- **Coverage:** Retail traders only; community-generated
- **Bias:** Highly biased toward retail long bias; poor for short signals

### Our v2.0 Positioning
- **Target:** Institutional quant + retail hybrid (not pure professional)
- **Update Latency Goal:** 5-15min (batch + incremental from LSEG)
- **Granularity:** RavenPack 41-bin for news; numeric for social
- **Coverage:** 3 tiers (LSEG professional, RavenPack alternative, social retail)
- **Cost Baseline:** $5k-10k/month (RavenPack + LSEG SmartEst already budgeted)

---

## 8. Key Findings & Recommendations

### From Research

1. **Sentiment alone is not predictive (~5% causality).**
   - *Recommendation:* Position sentiment as confirmation layer, not primary signal.
   - Fuse with alt-data (traffic, spend) to increase signal-to-noise.

2. **Crowded sentiment is often inverse-correlated with returns.**
   - *Recommendation:* Add "crowding indicator" that flips alert direction when 70%+ of cohort is bullish.

3. **Sarcasm & context matter; NLP fails on nuance.**
   - *Recommendation:* Always provide drill-down to source headlines; let traders verify context manually.

4. **Alert fatigue kills efficacy within 24h.**
   - *Recommendation:* Max 3-5 alerts/day; batch non-urgent alerts into hourly digest.

5. **Real-time vs. batch latency expectations differ by user.**
   - *Recommendation:* Be explicit: label LSEG as "15-20min", RavenPack as "1-2h batch", social as "5-10min".

6. **Sentiment divergence (price up, sentiment down) is tradeable.**
   - *Recommendation:* Make this a tier-1 feature for v2.1+ after MVP proves sentiment tracking works.

### Implementation Risks

| Risk | Mitigation |
|------|-----------|
| **LSEG API downtime blocks sentiment ingestion** | Fallback to cached headlines; alert support team within 30min if API unreachable >1h |
| **RavenPack WRDS batch delays >4h** | Automatic rollback to prior day's sentiment; don't interpolate |
| **Social scraper (v2.1+) gets rate-limited** | Use third-party aggregator (Brandwatch, Sprinklr) instead of rolling custom |
| **False alerts cause alert fatigue** | Implement weekly false-positive audit; auto-adjust thresholds if >10% FP rate |
| **Model drift (2026 sentiment != 2024 sentiment)** | Tag sentiment scores with model version; retrain monthly with recent data |

---

## 9. Unresolved Questions

1. **Will we use RavenPack directly or via WRDS Python API?**
   - Direct: Faster, real-time capable; requires contract with RavenPack
   - WRDS: Delay (1-2h batch); but already have WRDS access
   - *Recommend:* Start WRDS for MVP, upgrade to direct API in v2.1 if latency becomes blocker

2. **Should social sentiment be weighted equally to LSEG/RavenPack?**
   - Retail social has lower signal quality but different information set
   - *Recommend:* No. Use 70% news (LSEG+RavenPack), 30% social in MVP; adjust post-backtesting

3. **Which QSR brands to track first?**
   - Recommend: SBUX, MCD, CMG (largest, most liquid, most analyst coverage)
   - Add WEN, YUM, DIN in v2.1 after v1 scales

4. **How to handle intraday sentiment spikes vs. daily aggregation?**
   - Dashboard needs both (drill-down for intraday, charts for daily)
   - *Recommend:* Store hourly sentiment in database, display daily on main view

5. **Should we offer sentiment-only backtest or require multi-signal confirmation?**
   - Single-signal backtests can show 15%+ CAGR (look-ahead bias)
   - Multi-signal backtests more honest (~5-8% CAGR, more realistic)
   - *Recommend:* Show both but flag single-signal as "high overfitting risk"

6. **Email alert recipient list: traders only or risk management too?**
   - Risk: May create conflicting trading signals if different teams see different alerts
   - *Recommend:* Single distribution list; use dashboard tags to customize what each user sees

7. **How to version sentiment models as they evolve?**
   - LSEG, RavenPack update models; old scores may not be comparable to new
   - *Recommend:* Tag each sentiment score with ingestion date + source version; warn on version mismatches

---

## Sources

- [Bloomberg Terminal 2026 AI News Summaries](https://www.bloomberg.com/company/press/investors-harness-bloombergs-expanded-ai-tools-to-discover-and-summarize-news/)
- [Refinitiv News Sentiment Analysis with Eikon Data APIs](https://developers.lseg.com/en/article-catalog/article/introduction-news-sentiment-analysis-eikon-data-apis-python-example)
- [Refinitiv MarketPsych ESG Analytics](https://www.refinitiv.com/perspectives/future-of-investing-trading/news-sentiment-analysis-with-eikon-data-apis/)
- [RavenPack News Analytics & Sentiment Scoring](https://www.ravenpack.com/products/edge/data/news-analytics)
- [Mining StockTwits Retail Sentiment for Trading](https://medium.com/swlh/mining-stocktwits-retail-sentiments-for-momentum-trading-4594a91833b4)
- [Financial Sentiment Analysis: Common Pitfalls](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)
- [Sentiment Analysis Trading Guide 2026](https://acy.com/en/market-news/education/sentiment-analysis-trading-strategy-guide-l-s-03062025-141159)
- [Trading Alert Best Practices](https://www.ig.com/en/trading-platforms/trading-alerts)
- [Alert Fatigue in Trading Systems](https://knowledge.dataiku.com/latest/solutions/financial-services/solution-news-sentiment-stock-alert-system.html)
