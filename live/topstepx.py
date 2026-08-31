"""Minimal TopstepX (ProjectX Gateway) REST client.

Only the endpoints this bot needs, kept small enough to audit by eye. The API
is documented at https://gateway.docs.projectx.com/ and served from
https://api.topstepx.com.

The client never logs the API key, and re-authenticates once on a 401 because
session tokens expire after 24 hours.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any

import requests

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.topstepx.com"


class OrderType(IntEnum):
    LIMIT = 1
    MARKET = 2
    STOP = 4
    TRAILING_STOP = 5
    JOIN_BID = 6
    JOIN_ASK = 7


class OrderSide(IntEnum):
    BUY = 0     # "Bid"
    SELL = 1    # "Ask"


class BarUnit(IntEnum):
    SECOND = 1
    MINUTE = 2
    HOUR = 3
    DAY = 4
    WEEK = 5
    MONTH = 6


class TopstepXError(RuntimeError):
    """An API call failed, or returned success=false."""


@dataclass
class TopstepXConfig:
    username: str
    api_key: str = field(repr=False)          # never printed
    base_url: str = DEFAULT_BASE_URL
    timeout: float = 15.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        if not self.username or not self.api_key:
            raise ValueError("username and api_key are both required")


class TopstepXClient:
    def __init__(self, cfg: TopstepXConfig, session: requests.Session | None = None):
        self.cfg = cfg
        self._s = session or requests.Session()
        self._token: str | None = None
        self._token_at: float = 0.0

    # -- plumbing ---------------------------------------------------------
    def _post(self, path: str, body: dict, *, auth: bool = True,
              _retry_auth: bool = True) -> dict:
        url = f"{self.cfg.base_url}{path}"
        headers = {"Content-Type": "application/json", "Accept": "text/plain"}
        if auth:
            headers["Authorization"] = f"Bearer {self.token()}"

        last_exc: Exception | None = None
        for attempt in range(self.cfg.max_retries):
            try:
                r = self._s.post(url, headers=headers, data=json.dumps(body),
                                 timeout=self.cfg.timeout)
            except requests.RequestException as exc:      # network hiccup
                last_exc = exc
                time.sleep(min(2 ** attempt, 8))
                continue

            if r.status_code == 401 and auth and _retry_auth:
                log.warning("session token rejected; re-authenticating")
                self._token = None
                return self._post(path, body, auth=auth, _retry_auth=False)
            if r.status_code >= 500:
                last_exc = TopstepXError(f"{path} -> HTTP {r.status_code}")
                time.sleep(min(2 ** attempt, 8))
                continue
            if r.status_code != 200:
                raise TopstepXError(f"{path} -> HTTP {r.status_code}: {r.text[:300]}")

            try:
                data = r.json()
            except ValueError as exc:
                raise TopstepXError(f"{path} -> non-JSON response") from exc
            if isinstance(data, dict) and data.get("success") is False:
                raise TopstepXError(
                    f"{path} -> errorCode={data.get('errorCode')} "
                    f"{data.get('errorMessage')}")
            return data

        raise TopstepXError(f"{path} failed after {self.cfg.max_retries} attempts") from last_exc

    # -- auth -------------------------------------------------------------
    def token(self) -> str:
        # Tokens last 24h; refresh a little early rather than risk a rejection
        # in the middle of the one trade we take each day.
        if self._token and (time.time() - self._token_at) < 20 * 3600:
            return self._token
        data = self._post("/api/Auth/loginKey",
                          {"userName": self.cfg.username, "apiKey": self.cfg.api_key},
                          auth=False)
        tok = data.get("token")
        if not tok:
            raise TopstepXError("authentication returned no token")
        self._token, self._token_at = tok, time.time()
        log.info("authenticated as %s", self.cfg.username)
        return tok

    # -- reference data ---------------------------------------------------
    def accounts(self, only_active: bool = True) -> list[dict]:
        return self._post("/api/Account/search",
                          {"onlyActiveAccounts": only_active}).get("accounts", [])

    def contracts(self, live: bool = False) -> list[dict]:
        return self._post("/api/Contract/available", {"live": live}).get("contracts", [])

    def search_contract(self, text: str, live: bool = False) -> list[dict]:
        return self._post("/api/Contract/search",
                          {"searchText": text, "live": live}).get("contracts", [])

    def find_contract_id(self, symbol_root: str, live: bool = False) -> str:
        """Resolve e.g. 'MNQ' to the front-month contract id.

        Raises rather than guessing: trading the wrong contract is worse than
        not trading.
        """
        matches = [c for c in self.search_contract(symbol_root, live=live)
                   if str(c.get("name", "")).upper().startswith(symbol_root.upper())
                   or str(c.get("id", "")).upper().find(f".{symbol_root.upper()}.") >= 0]
        if not matches:
            raise TopstepXError(f"no contract matched {symbol_root!r}")
        if len(matches) > 1:
            actives = [c for c in matches if c.get("activeContract")]
            if len(actives) == 1:
                return str(actives[0]["id"])
            names = ", ".join(str(c.get("id")) for c in matches[:8])
            raise TopstepXError(
                f"{symbol_root!r} is ambiguous ({names}); set contract_id explicitly")
        return str(matches[0]["id"])

    # -- market data ------------------------------------------------------
    def bars(self, contract_id: str, start: datetime, end: datetime,
             unit: BarUnit = BarUnit.MINUTE, unit_number: int = 5,
             limit: int = 20_000, live: bool = False,
             include_partial: bool = False) -> list[dict]:
        """Historical bars, oldest first. The API caps a request at 20,000."""
        data = self._post("/api/History/retrieveBars", {
            "contractId": contract_id,
            "live": live,
            "startTime": _iso(start),
            "endTime": _iso(end),
            "unit": int(unit),
            "unitNumber": int(unit_number),
            "limit": int(limit),
            "includePartialBar": include_partial,
        })
        bars = data.get("bars", []) or []
        bars.sort(key=lambda b: b["t"])
        return bars

    # -- orders and positions ---------------------------------------------
    def place_order(self, account_id: int, contract_id: str, side: OrderSide,
                    size: int, order_type: OrderType = OrderType.MARKET,
                    limit_price: float | None = None,
                    stop_price: float | None = None,
                    stop_loss_ticks: int | None = None,
                    take_profit_ticks: int | None = None,
                    custom_tag: str | None = None) -> dict:
        """Place an order, optionally with a server-side protective stop.

        ``stop_loss_ticks`` is a DISTANCE in ticks from the fill, not a price.
        Attaching it here is what keeps the position protected if this process
        dies -- the stop lives on Topstep's side, not in this loop.
        """
        body: dict[str, Any] = {
            "accountId": int(account_id),
            "contractId": contract_id,
            "type": int(order_type),
            "side": int(side),
            "size": int(size),
            "limitPrice": limit_price,
            "stopPrice": stop_price,
            "trailPrice": None,
            "customTag": custom_tag,
        }
        if stop_loss_ticks is not None:
            if stop_loss_ticks <= 0:
                raise ValueError("stop_loss_ticks must be positive")
            body["stopLossBracket"] = {"ticks": int(stop_loss_ticks),
                                       "type": int(OrderType.STOP)}
        if take_profit_ticks is not None:
            body["takeProfitBracket"] = {"ticks": int(take_profit_ticks),
                                         "type": int(OrderType.LIMIT)}
        return self._post("/api/Order/place", body)

    def open_orders(self, account_id: int) -> list[dict]:
        return self._post("/api/Order/searchOpen",
                          {"accountId": int(account_id)}).get("orders", [])

    def cancel_order(self, account_id: int, order_id: int) -> dict:
        return self._post("/api/Order/cancel",
                          {"accountId": int(account_id), "orderId": int(order_id)})

    def open_positions(self, account_id: int) -> list[dict]:
        return self._post("/api/Position/searchOpen",
                          {"accountId": int(account_id)}).get("positions", [])

    def close_position(self, account_id: int, contract_id: str) -> dict:
        return self._post("/api/Position/closeContract",
                          {"accountId": int(account_id), "contractId": contract_id})


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
