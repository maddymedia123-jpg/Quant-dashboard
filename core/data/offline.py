"""Offline MarketSnapshot built from the recorded test fixtures.

Enabled with the environment variable TI_OFFLINE_FIXTURES=1. Intended for local
development and UI checks when the network is unavailable; every source is labelled
"fixture" so it can never be mistaken for live data."""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone

from core.data.binance_futures import parse_binance
from core.data.calendar import parse_calendar
from core.data.coinlobster import parse_liquidations, parse_whales
from core.data.cot import parse_cot
from core.data.exchange_flows import parse_flows
from core.data.taker_flow import build as build_taker_flow
from core.data.deribit_options import parse_book_summary
from core.data.hyperliquid import parse_meta
from core.data.hyperperps import parse_heatmap
from core.data.kraken_spot import parse_ohlc, parse_ticker
from core.data.dominance import parse_global
from core.data.fx import build as build_fx, dxy_series, parse_rates
from core.data.macro import IDS as MACRO_IDS, build as build_macro
from core.data.metals import parse_gold
from core.data.news import merge, parse_aggregator, parse_feed
from core.data.prediction import ATTRIBUTION, merge as merge_predictions, parse_markets
from core.data.sentiment import parse_fng
from core.data.stablecoins import parse_stablecoins
from core.data.types import MarketSnapshot, NewsSnapshot, SpotSnapshot

FX = pathlib.Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def _load(name: str):
    return json.loads((FX / name).read_text(encoding="utf-8"))


def _load_text(name: str) -> str:
    return (FX / name).read_text(encoding="utf-8")


def _mark(snapshot):
    snapshot.source = "fixture"
    return snapshot


def fixture_spot() -> SpotSnapshot:
    frames = {}
    for tf, name in (("15m", "kraken_ohlc_15m.json"), ("1h", "kraken_ohlc_1h.json")):
        if (FX / name).exists():
            frames[tf] = parse_ohlc(_load(name))
    # higher timeframes are not recorded from Kraken; reuse the 1h frame so every category renders
    for tf in ("4h", "12h", "1d", "3d", "0.5w", "1w", "2w", "1M", "3M"):
        frames.setdefault(tf, frames["1h"])
    return SpotSnapshot(source="fixture", last=parse_ticker(_load("kraken_ticker.json")), frames=frames)


def _fixture_taker_flow():
    raw = _load("gate_contract_stats_btc.json")
    return build_taker_flow({tf: raw[tf] for tf in ("15m", "1h", "4h", "1d")},
                            float(raw["contract"]["quanto_multiplier"]))


def fixture_context() -> dict:
    liqs = _mark(parse_liquidations(_load("coinlobster_liquidations.json")))
    whales = _mark(parse_whales(_load("coinlobster_whales.json"), _load("coinlobster_radar.json")))
    fixture_predictions = merge_predictions(
        parse_markets(_load("voxodds_crypto.json")),
        parse_markets(_load("voxodds_economics.json"), macro=True),
    )
    fixture_predictions = fixture_predictions.model_copy(update={
        "attribution": ATTRIBUTION,
        "markets": [
            {**market, "band": "unknown", "band_label": "", "band_score": None,
             "flags": [], "band_reason": "Execution quality is not rated by the public feed."}
            for market in fixture_predictions.markets
        ],
    })
    return {
        "futures": _mark(parse_binance(_load("binance_funding.json"), _load("binance_oi.json"), _load("binance_oi_hist.json"),
                                       _load("binance_ls.json"), _load("binance_taker.json"))),
        "options": _mark(parse_book_summary(_load("deribit_book_summary.json"))),
        "sentiment": _mark(parse_fng(_load("fng.json"))),
        "hyperliquid": _mark(parse_meta(_load("hyperliquid_meta.json"))),
        "liq_levels": _mark(parse_heatmap(_load("hyperperps_heatmap_btc.json"))),
        "liquidations": liqs,
        "whales": whales,
        "stablecoins": _mark(parse_stablecoins(_load("defillama_stablecoins.json"))),
        "calendar": _mark(parse_calendar(_load("ff_calendar_thisweek.json"))),
        "news": _mark(_fixture_news()),
        "metals": _mark(parse_gold(_load("goldprice_xau.json"))),
        "predictions": _mark(fixture_predictions),
        "macro": _mark(_fixture_macro()),
        "cot": _mark(parse_cot(_load("cftc_cot_btc_cme.json"),
                               int(datetime(2026, 10, 10, tzinfo=timezone.utc).timestamp() * 1000))),
        "taker_flow": _mark(_fixture_taker_flow()),
        "exchange_flows": _mark(parse_flows(_load("coinmetrics_exchange_flows.json"))),
        "dominance": _mark(parse_global(_load("coingecko_global.json"))),
        "fx": _mark(_fixture_fx()),
    }


# the ECB window was recorded on 4 November 2026; judged against that day, as the macro window is
RECORDED_FX_MS = int(datetime(2026, 11, 4, tzinfo=timezone.utc).timestamp() * 1000)


def _fixture_fx():
    rates = parse_rates(_load("frankfurter_usd_majors.json"))
    return build_fx(rates["JPY"], RECORDED_FX_MS, dxy_rows=dxy_series(rates))


def _fixture_news() -> NewsSnapshot:
    """All three recorded sources, merged exactly as the live path merges them - publisher feeds first,
    so a story carried by both keeps the direct copy."""
    feeds = [parse_feed("CoinDesk", _load_text("coindesk_rss.xml")),
             parse_feed("Cointelegraph", _load_text("cointelegraph_rss.xml")),
             parse_aggregator(_load("cryptocv_breaking.json"))]
    return NewsSnapshot(source="fixture", headlines=merge(feeds))


def _fixture_macro():
    """The recorded FRED windows, judged against the day they were recorded rather than today, so the
    offline view does not flag every series stale just because time has passed since the recording."""
    texts = {sid: _load_text(f"fred_{sid}.csv") for sid in MACRO_IDS}
    # written as a date, not an epoch integer: the integer first typed here decoded to 2025-10-09,
    # a year early, and every series came out 363 days in the future
    recorded_ms = int(datetime(2026, 10, 9, tzinfo=timezone.utc).timestamp() * 1000)
    return build_macro(texts, recorded_ms)


def fixture_market() -> MarketSnapshot:
    return MarketSnapshot(spot=fixture_spot(), **fixture_context())
