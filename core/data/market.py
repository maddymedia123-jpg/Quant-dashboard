"""Fetch providers concurrently; a failing provider never takes the page down.

Price (the BTC perp, spot as fallback) is fast (25 s cache); context feeds are slow (120 s cache) because several are IP-rate-limited."""
from __future__ import annotations

import asyncio
import os

import httpx

from core.data.binance_futures import compose_futures, fetch_futures
from core.data.calendar import fetch_calendar
from core.data.cot import fetch_cot
from core.data.dominance import fetch_dominance
from core.data.exchange_flows import fetch_exchange_flows
from core.data.fx import fetch_fx
from core.data.taker_flow import fetch_taker_flow
from core.data.coinlobster import fetch_coinlobster
from core.data.deribit_options import fetch_options
from core.data.hyperliquid import fetch_hyperliquid
from core.data.hyperperps import fetch_hyperperps
from core.data.macro import fetch_macro
from core.data.metals import fetch_gold
from core.data.news import fetch_news
from core.data.prediction import fetch_predictions
from core.data.kraken_futures import fetch_kraken_futures
from core.data.sentiment import fetch_sentiment
from core.data.spot import fetch_spot_chain as fetch_spot
from core.data.stablecoins import fetch_stablecoins
from core.data.types import (
    DominanceSnapshot,
    ExchangeFlowSnapshot,
    FxSnapshot,
    CalendarSnapshot, COTSnapshot, FuturesSnapshot, TakerFlowSnapshot, HyperliquidSnapshot, LiquidationLevelsSnapshot, LiquidationsSnapshot, MacroSnapshot, MarketSnapshot,
    MetalsSnapshot,
    NewsSnapshot, OptionsSnapshot, PredictionSnapshot, SentimentSnapshot, SpotSnapshot, StablecoinSnapshot,
    WhalesSnapshot,
)

HEADERS = {"User-Agent": "trap-intel-dashboard/1.0"}
TIMEOUT = httpx.Timeout(12.0, connect=6.0)


def _offline() -> bool:
    return os.environ.get("TI_OFFLINE_FIXTURES") == "1"


async def _guard(coro, fallback_cls, source: str):
    try:
        return await coro
    except Exception as e:  # noqa: BLE001 - last line of defence
        return fallback_cls.unavailable(source, str(e))


async def _guard_cl(coro):
    try:
        return await coro
    except Exception as e:  # noqa: BLE001
        return LiquidationsSnapshot.unavailable("coinlobster", str(e)), WhalesSnapshot.unavailable("coinlobster", str(e))


async def _with_client(fn):
    async with httpx.AsyncClient(timeout=TIMEOUT, headers=HEADERS) as client:
        return await fn(client)


async def fetch_spot_only(client: httpx.AsyncClient | None = None) -> SpotSnapshot:
    if client is None:
        return await _with_client(fetch_spot_only)
    return await _guard(fetch_spot(client), SpotSnapshot, "gate,kraken,gemini")


async def fetch_context(client: httpx.AsyncClient | None = None) -> dict:
    if client is None:
        return await _with_client(fetch_context)
    (fut, opt, sent, hl, ll, cl, stables, cal, news, metals, preds, macro, cot, flow, exflows,
     dom, fx) = await asyncio.gather(
        _guard(fetch_futures(client), FuturesSnapshot, "binance,bybit"),
        _guard(fetch_options(client), OptionsSnapshot, "deribit"),
        _guard(fetch_sentiment(client), SentimentSnapshot, "alternative.me"),
        _guard(fetch_hyperliquid(client), HyperliquidSnapshot, "hyperliquid"),
        _guard(fetch_hyperperps(client), LiquidationLevelsSnapshot, "hyperperps"),
        _guard_cl(fetch_coinlobster(client)),
        _guard(fetch_stablecoins(client), StablecoinSnapshot, "defillama"),
        _guard(fetch_calendar(client), CalendarSnapshot, "forexfactory"),
        _guard(fetch_news(client), NewsSnapshot, "rss"),
        _guard(fetch_gold(client), MetalsSnapshot, "goldprice.dev"),
        _guard(fetch_predictions(client), PredictionSnapshot, "polymarket"),
        _guard(fetch_macro(client), MacroSnapshot, "fred"),
        _guard(fetch_cot(client), COTSnapshot, "cftc"),
        _guard(fetch_taker_flow(client), TakerFlowSnapshot, "gate.io"),
        _guard(fetch_exchange_flows(client), ExchangeFlowSnapshot, "coinmetrics"),
        _guard(fetch_dominance(client), DominanceSnapshot, "coingecko"),
        _guard(fetch_fx(client), FxSnapshot, "frankfurter"),
    )
    liqs, whales = cl
    if not fut.available:
        # 1) Binance-relayed composite (CoinLobster per-exchange funding/OI + Hyperliquid mark)
        composed = compose_futures(whales, hl, fut.error or "")
        if composed.available:
            fut = composed
        else:
            # 2) Kraken Futures: US-safe, Kraken's own funding + OI (small venue, no long/short)
            kf = await _guard(fetch_kraken_futures(client), FuturesSnapshot, "kraken-futures")
            if kf.available:
                fut = kf
    return {"futures": fut, "options": opt, "sentiment": sent, "hyperliquid": hl, "liq_levels": ll,
            "liquidations": liqs, "whales": whales, "stablecoins": stables, "calendar": cal,
            "news": news, "metals": metals, "predictions": preds, "macro": macro, "cot": cot, "taker_flow": flow,
            "exchange_flows": exflows, "dominance": dom, "fx": fx}


async def fetch_all(client: httpx.AsyncClient | None = None) -> MarketSnapshot:
    if client is None:
        return await _with_client(fetch_all)
    spot, ctx = await asyncio.gather(fetch_spot_only(client), fetch_context(client))
    return assemble(spot, ctx)


def assemble(spot: SpotSnapshot, ctx: dict) -> MarketSnapshot:
    return MarketSnapshot(spot=spot, **ctx)


def load_spot() -> SpotSnapshot:
    if _offline():
        from core.data.offline import fixture_spot
        return fixture_spot()
    return asyncio.run(fetch_spot_only())


def load_context() -> dict:
    if _offline():
        from core.data.offline import fixture_context
        return fixture_context()
    return asyncio.run(fetch_context())


def load_market() -> MarketSnapshot:
    """Synchronous entry point (scripts/tests). TI_OFFLINE_FIXTURES=1 serves recorded fixtures."""
    return assemble(load_spot(), load_context())
