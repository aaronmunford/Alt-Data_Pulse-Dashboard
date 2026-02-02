"""Kalshi NYC temperature market monitor.

Uses Kalshi public market data and Open-Meteo ensemble forecasts to estimate
probabilities for NYC high/low temperature markets with 95% confidence bands.

Example:
  python ingest/kalshi_weather_monitor.py --date 2026-02-02 --out data/kalshi_weather/nyc_temp_2026-02-02.json
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import datetime as dt
import json
import math
import re
from typing import Dict, List, Tuple

import requests

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
ENSEMBLE_BASE = "https://ensemble-api.open-meteo.com/v1/ensemble"

NYC_LAT = 40.7831
NYC_LON = -73.9712
NYC_TZ = "America/New_York"

HIGH_SERIES = "KXHIGHNY"  # highest temperature in NYC
LOW_SERIES = "KXLOWTNYC"  # lowest temperature in NYC


@dc.dataclass
class Market:
    ticker: str
    subtitle: str
    yes_bid: float | None
    yes_ask: float | None
    last_price: float | None


def fetch_markets(series_ticker: str) -> List[Market]:
    resp = requests.get(
        f"{KALSHI_BASE}/markets",
        params={"series_ticker": series_ticker, "status": "open", "limit": 100},
        timeout=20,
    )
    resp.raise_for_status()
    markets = []
    for m in resp.json().get("markets", []):
        markets.append(
            Market(
                ticker=m.get("ticker"),
                subtitle=m.get("subtitle", ""),
                yes_bid=m.get("yes_bid"),
                yes_ask=m.get("yes_ask"),
                last_price=m.get("last_price"),
            )
        )
    return markets


def fetch_ensemble(date: str) -> Dict[str, List[float]]:
    params = {
        "latitude": NYC_LAT,
        "longitude": NYC_LON,
        "daily": "temperature_2m_max,temperature_2m_min",
        "temperature_unit": "fahrenheit",
        "forecast_days": 2,
        "timezone": NYC_TZ,
    }
    resp = requests.get(ENSEMBLE_BASE, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json().get("daily", {})

    # find index for the requested date
    dates = data.get("time", [])
    if date not in dates:
        raise ValueError(f"Date {date} not in ensemble forecast range: {dates}")
    idx = dates.index(date)

    def collect(prefix: str) -> List[float]:
        members = []
        for k, v in data.items():
            if k.startswith(prefix + "_member"):
                members.append(v[idx])
        if not members:
            # fallback to deterministic if ensemble missing
            if prefix in data:
                members = [data[prefix][idx]]
        return members

    return {
        "high": collect("temperature_2m_max"),
        "low": collect("temperature_2m_min"),
    }


def parse_range(subtitle: str) -> Tuple[float | None, float | None]:
    """Parse Kalshi subtitle into (low, high) bounds.

    Examples:
      "37° or above" -> (37, None)
      "28° or below" -> (None, 28)
      "35° to 36°" -> (35, 36)
    """
    s = subtitle.replace("°", "").strip().lower()
    if "or above" in s:
        num = float(re.findall(r"-?\d+\.?\d*", s)[0])
        return num, None
    if "or below" in s:
        num = float(re.findall(r"-?\d+\.?\d*", s)[0])
        return None, num
    if "to" in s:
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", s)]
        if len(nums) >= 2:
            return nums[0], nums[1]
    return None, None


def prob_from_samples(samples: List[float], low: float | None, high: float | None) -> float:
    if not samples:
        return float("nan")
    count = 0
    for x in samples:
        if low is not None and x < low:
            continue
        if high is not None and x > high:
            continue
        count += 1
    return count / len(samples)


def wilson_interval(p: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def implied_mid(m: Market) -> float | None:
    if m.yes_bid is None and m.yes_ask is None:
        return None
    if m.yes_bid is None:
        return m.yes_ask / 100
    if m.yes_ask is None:
        return m.yes_bid / 100
    return (m.yes_bid + m.yes_ask) / 200


def recommend_trade(model_p: float, mid: float | None, threshold: float = 0.05) -> str:
    if mid is None:
        return "NO_LIQUIDITY"
    edge = model_p - mid
    if edge > threshold:
        return f"BUY_YES (edge {edge:.2f})"
    if edge < -threshold:
        return f"BUY_NO (edge {edge:.2f})"
    return f"HOLD (edge {edge:.2f})"


def next_update_time(now: dt.datetime) -> dt.datetime:
    """Heuristic: next major model update (GFS: 00/06/12/18 UTC)."""
    update_hours = [0, 6, 12, 18]
    now_utc = now.astimezone(dt.timezone.utc)
    for h in update_hours:
        candidate = now_utc.replace(hour=h, minute=0, second=0, microsecond=0)
        if candidate > now_utc:
            return candidate.astimezone(now.tzinfo)
    # next day 00 UTC
    candidate = (now_utc + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return candidate.astimezone(now.tzinfo)


def build_report(date: str) -> Dict:
    ensembles = fetch_ensemble(date)

    def summarize(samples: List[float]) -> Dict:
        samples_sorted = sorted(samples)
        n = len(samples_sorted)
        q2_5 = samples_sorted[int(0.025 * (n - 1))] if n else None
        q97_5 = samples_sorted[int(0.975 * (n - 1))] if n else None
        return {
            "n": n,
            "mean": sum(samples_sorted) / n if n else None,
            "p2_5": q2_5,
            "p97_5": q97_5,
        }

    report = {
        "date": date,
        "generated_at": dt.datetime.now().isoformat(),
        "forecast": {
            "high": summarize(ensembles["high"]),
            "low": summarize(ensembles["low"]),
        },
        "markets": {
            "high": [],
            "low": [],
        },
        "next_model_update_local": next_update_time(dt.datetime.now()).isoformat(),
        "notes": "Probabilities derived from Open-Meteo ensemble members; confidence uses Wilson interval on ensemble sample proportion.",
    }

    next_update = report["next_model_update_local"]

    for series, key in [(HIGH_SERIES, "high"), (LOW_SERIES, "low")]:
        markets = fetch_markets(series)
        samples = ensembles[key]
        for m in markets:
            low, high = parse_range(m.subtitle)
            p = prob_from_samples(samples, low, high)
            lo, hi = wilson_interval(p, len(samples))
            mid = implied_mid(m)
            rec = recommend_trade(p, mid)
            timing = "NOW" if rec.startswith("BUY") else f"WAIT_UNTIL {next_update}"
            report["markets"][key].append(
                {
                    "ticker": m.ticker,
                    "subtitle": m.subtitle,
                    "model_prob": round(p, 4),
                    "ci_95": [round(lo, 4), round(hi, 4)],
                    "implied_mid": None if mid is None else round(mid, 4),
                    "recommendation": rec,
                    "best_time_to_trade": timing,
                }
            )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=False, help="YYYY-MM-DD, default today NY")
    parser.add_argument("--out", required=False, help="write json report")
    args = parser.parse_args()

    today = dt.datetime.now().astimezone().date().isoformat()
    date = args.date or today
    report = build_report(date)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
