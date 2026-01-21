# Phase 3: Predictor Integration - Context

**Gathered:** 2026-01-21
**Status:** Ready for planning

<vision>
## How This Should Work

Hiring data becomes a weighted signal in the revenue predictor, blending with existing spend and traffic signals. The key insight is that hiring trends are a **leading indicator of expansion vs. contraction** — companies hire before they grow and cut before revenue drops.

The predictor should use:
- **LinkUp Ticker Analytics** for time-series trends (monthly job posting volume, velocity)
- **Job Records classification** for category signals (% Store Ops vs Corporate vs Tech mix)

Both feed into the model as additional features alongside spend and traffic.

</vision>

<essential>
## What Must Be Nailed

- **Expansion/contraction signal** — Hiring acceleration signals growth investment; deceleration signals cost-cutting. This is a leading revenue indicator that spend/traffic may not catch.
- **Weighted blend** — Hiring gets a weight in the model alongside spend + traffic. All signals contribute to the final revenue prediction.
- **Graceful fallback** — Model works with just spend + traffic if hiring data is missing. Hiring is an optional enhancement, not a hard requirement.

</essential>

<specifics>
## Specific Ideas

**Data Strategy (decided):**
- Use LinkUp Ticker Analytics via Dewey for monthly trends (has proper timestamps)
- Use existing job records classification for category mix signals
- Don't rely on raw job record dates (they're NULL in the source)

**Integration Approach:**
- Add hiring features as optional columns in the predictor
- If `hiring_velocity` or `category_mix` columns are present, include them
- If missing, proceed with spend + traffic only

</specifics>

<notes>
## Additional Context

**Data gap discovered during Phase 2:**
The GCS parquet files have no posting dates (CREATED column is NULL). This was resolved by deciding to use Ticker Analytics for time-series and job records for classification only.

**Existing infrastructure:**
- `fetch_hiring.py` already supports Ticker Analytics fetching
- `predictor.py` handles feature loading — need to add hiring features
- Model should handle missing data gracefully (brands without hiring data)

</notes>

---

*Phase: 03-predictor-integration*
*Context gathered: 2026-01-21*
