"""Hosts that refuse this machine are left alone for a while.

The worker runs from a Google region in the US. Binance answers 451 there and Bybit 403, and the
cryptocurrency.cv aggregator answers 403 to it too; none of that changes from one minute to the next, yet
each pass asked all three again - three failed round trips and three warnings a minute, the same lines
filling the journal for days. A refusal (403 or 451) parks the source for six hours; rate limits and
temporary service outages (429 or 503) get a shorter cooldown. The state lives in this process, so the
worker and a page each learn it for themselves and forget it on restart."""
from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)

BLOCK_MS = 6 * 3_600_000
REFUSAL_CODES = (403, 451)
COOLDOWN_MS = 15 * 60_000
COOLDOWN_CODES = (429, 503)
_until: dict[str, int] = {}
_reason: dict[str, str] = {}


def _now() -> int:
    return int(time.time() * 1000)


def status_code(e: BaseException) -> int | None:
    resp = getattr(e, "response", None)
    code = getattr(resp, "status_code", None)
    return int(code) if code is not None else None


def blocked(name: str, now_ms: int | None = None) -> bool:
    until = _until.get(name)
    if until is None:
        return False
    if (now_ms if now_ms is not None else _now()) >= until:
        del _until[name]
        _reason.pop(name, None)
        return False
    return True


def note_failure(name: str, e: BaseException, now_ms: int | None = None) -> bool:
    """Park a refusing source or cool down a rate-limited/unavailable one."""
    code = status_code(e)
    if code in REFUSAL_CODES:
        duration, reason = BLOCK_MS, "refused this host earlier"
    elif code in COOLDOWN_CODES:
        duration, reason = COOLDOWN_MS, f"cooldown after HTTP {code}"
    else:
        return False
    now = now_ms if now_ms is not None else _now()
    _until[name] = now + duration
    _reason[name] = reason
    log.warning("%s unavailable (HTTP %s): not asked again for %d minutes",
                name, code, duration // 60_000)
    return True


def skipped(name: str) -> str:
    return f"{name}: skipped ({_reason.get(name, 'temporarily unavailable earlier')})"


def reset() -> None:
    _until.clear()
    _reason.clear()
