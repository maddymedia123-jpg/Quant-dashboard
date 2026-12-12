"""Public Polymarket odds, filtered to crypto and macro markets."""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone

import httpx

from core.data import blocklist
from core.data.types import PredictionSnapshot

log = logging.getLogger(__name__)

URL = "https://gamma-api.polymarket.com/markets"
HEADERS = {"User-Agent": "trap-intel-dashboard/1.0"}
MAX_MARKETS = 300
BANDS = ("clean", "watch", "fragile")
ASSETS = (("BTC", ("bitcoin", "btc")), ("ETH", ("ethereum", "ether")), ("SOL", ("solana",)))
MACRO_WORDS = ("fed", "interest rate", "rate hike", "rate cut", "bps", "fomc", "cpi", "inflation",
               "recession", "unemployment", "jobs report", "payroll", "gdp", "treasury", "tariff")
ATTRIBUTION = "Data from Polymarket's public Gamma API. Execution quality is not rated."


def _ms(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        d = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return int((d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp() * 1000)
    except (TypeError, ValueError):
        return None


def _float(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def parse_markets(payload: dict, macro: bool = False) -> PredictionSnapshot:
    if not isinstance(payload, dict):
        return PredictionSnapshot.unavailable("polymarket", f"unexpected payload {type(payload).__name__}")
    rows = payload.get("markets")
    if not isinstance(rows, list):
        return PredictionSnapshot.unavailable("polymarket", "no markets array in the response")

    markets: list[dict] = []
    for row in rows[:MAX_MARKETS]:
        if not isinstance(row, dict):
            continue
        question = str(row.get("question") or "").strip()
        prices = row.get("prices") or []
        yes = _float(prices[0]) if isinstance(prices, list) and prices else None
        if not question or yes is None or not 0.0 <= yes <= 1.0:
            continue                        # a market without a usable probability is not a market
        execution = row.get("execution") if isinstance(row.get("execution"), dict) else {}
        band = str(execution.get("band") or "").lower()
        low = question.lower()
        if macro and not any(w in low + " " for w in MACRO_WORDS):
            continue
        markets.append({
            "id": str(row.get("id") or ""), "question": question,
            "probability": yes,
            "outcome": (row.get("outcomes") or ["Yes"])[0] if isinstance(row.get("outcomes"), list) else "Yes",
            "volume_24h": _float(row.get("volume_24h")), "liquidity": _float(row.get("liquidity")),
            "end_ms": _ms(row.get("end_date")), "days_left": _float(row.get("days_left")),
            "uncertainty": _float(row.get("uncertainty")),
            # unknown bands are reported as unknown rather than quietly promoted to tradeable
            "band": band if band in BANDS else "unknown",
            "band_label": str(execution.get("label") or "").strip(),
            "band_score": _float(execution.get("score")),
            "flags": [str(f) for f in (execution.get("flags") or []) if f],
            "band_reason": str(execution.get("reason") or "").strip(),
            "url": str(row.get("polymarket_url") or row.get("voxodds_url") or ""),
            "assets": ["MACRO"] if macro else [code for code, words in ASSETS if any(w in low for w in words)],
        })
    if not markets:
        return PredictionSnapshot.unavailable(
            "polymarket", f"no usable {'macro' if macro else 'crypto'} markets in the response")

    markets.sort(key=lambda m: -(m["volume_24h"] or 0.0))
    return PredictionSnapshot(source="polymarket", markets=markets,
                              attribution=str(payload.get("attribution") or "").strip(),
                              retrieved_ms=_ms(payload.get("retrieved_at")))


def merge(crypto: PredictionSnapshot, macro: PredictionSnapshot) -> PredictionSnapshot:
    """Crypto and macro markets in one snapshot. Either half failing is a degraded feed that names it."""
    if not crypto.available and not macro.available:
        return PredictionSnapshot.unavailable("polymarket", f"crypto: {crypto.error}; macro: {macro.error}")
    base = crypto if crypto.available else macro
    markets = (crypto.markets if crypto.available else []) + (macro.markets if macro.available else [])
    errors = [f"{n}: {s.error}" for n, s in (("crypto", crypto), ("macro", macro)) if not s.available]
    return base.model_copy(update={"source": "polymarket",
                                   "markets": sorted(markets, key=lambda m: -(m["volume_24h"] or 0.0)),
                                   "error": "; ".join(errors) or None})


def _gamma_array(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return []
        return decoded if isinstance(decoded, list) else []
    return []


def parse_gamma_markets(payload) -> PredictionSnapshot:
    """Parse Gamma markets without implying that execution quality was measured."""
    rows = payload if isinstance(payload, list) else (
        payload.get("markets") if isinstance(payload, dict) else None)
    if not isinstance(rows, list):
        return PredictionSnapshot.unavailable("polymarket", "no markets array in the response")
    markets = []
    for row in rows[:MAX_MARKETS]:
        if not isinstance(row, dict):
            continue
        question = str(row.get("question") or "").strip()
        if not question:
            continue
        low = question.lower()
        assets = [code for code, words in ASSETS if any(word in low for word in words)]
        macro = any(word in low for word in MACRO_WORDS)
        if not assets and not macro:
            continue
        outcomes = _gamma_array(row.get("outcomes"))
        prices = _gamma_array(row.get("outcomePrices"))
        yes_index = next((index for index, value in enumerate(outcomes)
                          if str(value).strip().lower() == "yes"), 0)
        probability = _float(prices[yes_index]) if yes_index < len(prices) else None
        if probability is None or not 0.0 <= probability <= 1.0:
            continue
        if macro:
            assets.append("MACRO")
        slug = str(row.get("slug") or "").strip()
        markets.append({
            "id": str(row.get("id") or ""),
            "question": question,
            "probability": probability,
            "outcome": str(outcomes[yes_index]) if yes_index < len(outcomes) else "Yes",
            "volume_24h": _float(row.get("volume24hr", row.get("volume24h", row.get("volume")))),
            "liquidity": _float(row.get("liquidity")),
            "end_ms": _ms(row.get("endDate") or row.get("end_date")),
            "days_left": None,
            "uncertainty": None,
            "band": "unknown",
            "band_label": "",
            "band_score": None,
            "flags": [],
            "band_reason": "Execution quality is not rated by the public feed.",
            "url": f"https://polymarket.com/event/{slug}" if slug else "",
            "assets": assets,
        })
    if not markets:
        return PredictionSnapshot.unavailable(
            "polymarket", "no usable crypto or macro markets in the response")
    markets.sort(key=lambda market: -(market["volume_24h"] or 0.0))
    return PredictionSnapshot(source="polymarket", markets=markets,
                              attribution=ATTRIBUTION)


async def fetch_predictions(client: httpx.AsyncClient) -> PredictionSnapshot:
    source = "polymarket"
    if blocklist.blocked(source):
        return PredictionSnapshot.unavailable(source, blocklist.skipped(source))
    try:
        response = await client.get(
            URL,
            params={"active": "true", "closed": "false", "limit": MAX_MARKETS,
                    "order": "volume24hr", "ascending": "false"},
            headers=HEADERS,
        )
        response.raise_for_status()
        return parse_gamma_markets(response.json())
    except Exception as error:  # noqa: BLE001 - external provider boundary
        status = blocklist.status_code(error)
        reason = f"HTTP {status}" if status is not None else type(error).__name__
        if not blocklist.note_failure(source, error):
            log.warning("prediction markets unavailable (%s)", reason)
        return PredictionSnapshot.unavailable(source, reason)
