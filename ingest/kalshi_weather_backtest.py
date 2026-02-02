"""Backtest a simple climatology-based model for Kalshi NYC temperature markets.

Builds empirical distributions from historical Open-Meteo archive data
and evaluates probability calibration against realized outcomes.

Example:
  python ingest/kalshi_weather_backtest.py --start 2023-01-01 --end 2026-01-31 --years 5 --window 7
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import requests

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
ARCHIVE_BASE = "https://archive-api.open-meteo.com/v1/archive"

NYC_LAT = 40.7831
NYC_LON = -73.9712
NYC_TZ = "America/New_York"

HIGH_SERIES = "KXHIGHNY"
LOW_SERIES = "KXLOWTNYC"


def parse_range(subtitle: str) -> Tuple[float | None, float | None]:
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


def parse_ticker_date(ticker: str) -> dt.date | None:
    # Example: KXHIGHNY-26FEB02-T36
    m = re.search(r"-(\d{2}[A-Z]{3}\d{2})-", ticker)
    if not m:
        return None
    token = m.group(1)
    try:
        return dt.datetime.strptime(token, "%y%b%d").date()
    except Exception:
        return None


def fetch_all_markets(series_ticker: str, start: dt.date | None = None, max_pages: int = 50) -> List[Dict]:
    markets = []
    cursor = None
    consecutive_old = 0
    pages = 0
    while True:
        params = {"series_ticker": series_ticker, "status": "settled", "limit": 100}
        if cursor:
            params["cursor"] = cursor
        resp = requests.get(f"{KALSHI_BASE}/markets", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        batch = data.get("markets", [])
        for m in batch:
            d = parse_ticker_date(m.get("ticker", ""))
            if start and d and d < start:
                consecutive_old += 1
            else:
                consecutive_old = 0
            markets.append(m)
        cursor = data.get("cursor")
        pages += 1
        if not cursor:
            break
        if start and consecutive_old >= 200:
            break
        if pages >= max_pages:
            break
    return markets


def fetch_archive(start: str, end: str) -> Dict[dt.date, Dict[str, float]]:
    resp = requests.get(
        ARCHIVE_BASE,
        params={
            "latitude": NYC_LAT,
            "longitude": NYC_LON,
            "daily": "temperature_2m_max,temperature_2m_min",
            "temperature_unit": "fahrenheit",
            "start_date": start,
            "end_date": end,
            "timezone": NYC_TZ,
        },
        timeout=30,
    )
    resp.raise_for_status()
    daily = resp.json().get("daily", {})
    out: Dict[dt.date, Dict[str, float]] = {}
    for i, d in enumerate(daily.get("time", [])):
        date = dt.date.fromisoformat(d)
        out[date] = {
            "high": daily.get("temperature_2m_max", [])[i],
            "low": daily.get("temperature_2m_min", [])[i],
        }
    return out


def build_climatology_samples(
    history: Dict[dt.date, Dict[str, float]],
    target: dt.date,
    years: int,
    window: int,
    key: str,
) -> List[float]:
    samples = []
    for y in range(1, years + 1):
        for delta in range(-window, window + 1):
            d = target - dt.timedelta(days=365 * y) + dt.timedelta(days=delta)
            if d in history:
                samples.append(history[d][key])
    return samples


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


def brier(p: float, outcome: int) -> float:
    return (p - outcome) ** 2


def backtest(start: dt.date, end: dt.date, years: int, window: int, max_pages: int) -> Dict:
    # Pull history including lookback
    hist_start = (start - dt.timedelta(days=365 * years + window + 3)).isoformat()
    hist_end = end.isoformat()
    history = fetch_archive(hist_start, hist_end)

    markets_high = fetch_all_markets(HIGH_SERIES, start, max_pages=max_pages)
    markets_low = fetch_all_markets(LOW_SERIES, start, max_pages=max_pages)

    by_date = defaultdict(lambda: {"high": [], "low": []})
    for m in markets_high:
        d = parse_ticker_date(m.get("ticker", ""))
        if d:
            by_date[d]["high"].append(m)
    for m in markets_low:
        d = parse_ticker_date(m.get("ticker", ""))
        if d:
            by_date[d]["low"].append(m)

    results = []
    day = start
    while day <= end:
        if day not in history:
            day += dt.timedelta(days=1)
            continue
        day_result = {"date": day.isoformat(), "high": [], "low": []}
        for key in ["high", "low"]:
            actual = history[day][key]
            samples = build_climatology_samples(history, day, years, window, key)
            for m in by_date[day][key]:
                low, high = parse_range(m.get("subtitle", ""))
                p = prob_from_samples(samples, low, high)
                outcome = 1
                if low is not None and actual < low:
                    outcome = 0
                if high is not None and actual > high:
                    outcome = 0
                day_result[key].append(
                    {
                        "ticker": m.get("ticker"),
                        "subtitle": m.get("subtitle"),
                        "p_model": round(p, 4),
                        "actual": actual,
                        "outcome": outcome,
                        "brier": round(brier(p, outcome), 4),
                        "sample_n": len(samples),
                    }
                )
        results.append(day_result)
        day += dt.timedelta(days=1)

    # aggregate metrics
    def agg(key: str):
        scores = [row["brier"] for day in results for row in day[key]]
        return {
            "n_markets": len(scores),
            "brier_mean": round(sum(scores) / len(scores), 4) if scores else None,
        }

    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "years": years,
        "window_days": window,
        "summary": {"high": agg("high"), "low": agg("low")},
        "days": results,
        "notes": "Model uses climatology from Open-Meteo archive (no historical forecasts).",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--max-pages", type=int, default=50)
    parser.add_argument("--out", required=False)
    args = parser.parse_args()

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    report = backtest(start, end, args.years, args.window, args.max_pages)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
