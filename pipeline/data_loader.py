"""Phase 1.1 - data collection layer.

----------------
1. Resolve the *dynamic rolling 6-month* evaluation window (optionally overridden
   with ``--start`` / ``--end``) and snap it to real trading days.
2. Download daily OHLCV for TSLA/AAPL from Yahoo Finance with a 50-trading-day
   warm-up buffer so RSI-14 / SMA-20 / SMA-50 have no NaNs at ``eval_start``.
3. Download quarterly income statements + balance sheets and convert them into a
   daily, forward-filled fundamental series. Values become usable *only* after
   ``period_end + REPORT_LAG_DAYS`` (conservative disclosure lag) so the model
   never sees a ratio before it was public.
4. Download 6 months of company headlines from Finnhub (history), NewsAPI and the
   yfinance news feed, with deterministic synthetic headlines as an offline
   fallback so the pipeline always runs.
5. Freeze every artifact in ``data/cache/`` (+ a per-window snapshot) with a
   manifest of file hashes, so research runs are reproducible.

Run as a module::

    python -m pipeline.data_loader
    python -m pipeline.data_loader --tickers AAPL TSLA --refresh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import numbers
import random
import shutil
import sys
import time as _time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import requests

try:  # yfinance is imported lazily-friendly but required for prices
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore[assignment]

if __package__ in (None, ""):  # support `python pipeline/data_loader.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import config
else:
    from pipeline import config

LOG = logging.getLogger("pipeline.data_loader")

HISTORY_RETRIES = 3
REQUEST_TIMEOUT = 20
MAX_WARMUP_CALENDAR_DAYS = 120  # extra calendar days fetched before eval_start


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def configure_logging(level: str | int | None = None) -> None:
    """Configure root logging once, with a compact, readable format."""
    resolved = level or os_log_level()
    logging.basicConfig(
        level=resolved,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def os_log_level() -> str:
    import os

    return os.getenv("LOG_LEVEL", "INFO").upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def parse_date(value: str | date | datetime | None, default: date | None = None) -> date | None:
    if value is None or value == "":
        return default
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(str(value)).date()


def to_market_time(value: Any) -> pd.Timestamp:
    """Convert any timestamp representation to US/Eastern market time."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        stamp = pd.Timestamp(float(value), unit="s", tz="UTC")
    else:
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        else:
            stamp = stamp.tz_convert("UTC")
    return stamp.tz_convert(config.MARKET_TZ)


def to_utc_iso(value: Any) -> str:
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        stamp = pd.Timestamp(float(value), unit="s", tz="UTC")
    else:
        stamp = pd.Timestamp(value)
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.isoformat().replace("+00:00", "Z")


def _normalise_title(value: Any) -> str:
    return " ".join(str(value or "").split())


def _title_key(value: Any) -> str:
    return _normalise_title(value).lower()


def _cache_is_fresh(path: Path, ttl_hours: int = config.CACHE_TTL_HOURS) -> bool:
    if not path.exists():
        return False
    age_seconds = _time.time() - path.stat().st_mtime
    return age_seconds < ttl_hours * 3600


def _trading_days(index: Iterable[Any]) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(pd.to_datetime(list(index))).normalize().values)


def _snap_back(day: date, days: np.ndarray) -> date | None:
    position = int(np.searchsorted(days, np.datetime64(pd.Timestamp(day)), side="right")) - 1
    return None if position < 0 else pd.Timestamp(days[position]).date()


def _snap_forward(day: date, days: np.ndarray) -> date | None:
    position = int(np.searchsorted(days, np.datetime64(pd.Timestamp(day)), side="left"))
    return None if position >= len(days) else pd.Timestamp(days[position]).date()


# --------------------------------------------------------------------------- #
# Evaluation window
# --------------------------------------------------------------------------- #
@dataclass
class MarketWindow:
    ticker: str
    request_start: date
    request_end: date
    eval_start: date
    eval_end: date
    warmup_start: date | None
    warmup_trading_days: int
    evaluation_trading_days: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return {key: (value.isoformat() if isinstance(value, date) else value) for key, value in payload.items()}


# --------------------------------------------------------------------------- #
# Prices & technical indicators
# --------------------------------------------------------------------------- #
def fetch_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Download daily OHLCV from Yahoo Finance (``end`` is exclusive for yfinance)."""
    if yf is None:
        raise RuntimeError("yfinance is not installed - run `pip install -r requirements.txt`.")

    last_error: Exception | None = None
    for attempt in range(1, HISTORY_RETRIES + 1):
        try:
            raw = yf.Ticker(ticker).history(
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=False,
                raise_errors=False,
            )
            frame = _normalise_prices(raw, ticker)
            if frame.empty:
                raise ValueError(f"Yahoo Finance returned no rows for {ticker}.")
            return frame
        except Exception as exc:  # network hiccups, rate limits, malformed payloads
            last_error = exc
            LOG.warning("%s: price download attempt %d/%d failed (%s)", ticker, attempt, HISTORY_RETRIES, exc)
            if attempt < HISTORY_RETRIES:
                _time.sleep(2 * attempt)

    raise RuntimeError(f"Unable to download prices for {ticker}: {last_error}") from last_error


def _normalise_prices(raw: pd.DataFrame | None, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()

    frame = raw.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    if "Close" not in frame.columns:
        raise ValueError(f"{ticker}: price payload has no Close column ({list(frame.columns)}).")
    if "Adj Close" not in frame.columns:
        frame["Adj Close"] = frame["Close"]
    for optional in ("Open", "High", "Low"):
        if optional not in frame.columns:
            frame[optional] = frame["Close"]
    if "Volume" not in frame.columns:
        frame["Volume"] = 0.0

    index = pd.DatetimeIndex(pd.to_datetime(frame.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index.normalize()
    frame.index.name = "date"

    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.dropna(subset=["Close"])
    frame["Volume"] = pd.to_numeric(frame["Volume"], errors="coerce").fillna(0.0)
    keep = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    return frame[keep].astype(float)


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI (EMA with alpha = 1/period), identical to TradingView/TA-Lib."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        relative_strength = avg_gain / avg_loss
        rsi = 100.0 - (100.0 / (1.0 + relative_strength))

    rsi = rsi.mask(avg_loss == 0, 100.0)          # only gains
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)  # flat series
    return rsi.clip(0.0, 100.0)


def compute_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    """SMA-20 / SMA-50 / RSI-14 / SMA ratio, computed on adjusted close."""
    frame = prices.copy()
    close = frame["Adj Close"]
    frame["sma_20"] = close.rolling(20, min_periods=20).mean()
    frame["sma_50"] = close.rolling(50, min_periods=50).mean()
    frame["rsi_14"] = wilder_rsi(close, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["sma_ratio"] = frame["sma_20"] / frame["sma_50"]
    return frame


# --------------------------------------------------------------------------- #
# Fundamentals
# --------------------------------------------------------------------------- #
def _safe_statement(ticker_obj: Any, *attributes: str) -> pd.DataFrame | None:
    for attribute in attributes:
        try:
            frame = getattr(ticker_obj, attribute)
        except Exception as exc:  # yfinance raises on some delisted/odd tickers
            LOG.debug("statement %s unavailable: %s", attribute, exc)
            continue
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            return frame
    return None


def _pick_row(frame: pd.DataFrame | None, candidates: Sequence[str], column: Any) -> float:
    if frame is None or column not in frame.columns:
        return math.nan
    for name in candidates:
        if name not in frame.index:
            continue
        values = frame.loc[name]
        if isinstance(values, pd.Series):  # duplicated label
            values = values.dropna()
            if values.empty:
                continue
            value = values.iloc[0]
        else:
            value = values
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(numeric):
            return numeric
    return math.nan


def _sum_rows(frame: pd.DataFrame | None, candidates: Sequence[str], column: Any) -> float:
    total, found = 0.0, False
    for name in candidates:
        value = _pick_row(frame, [name], column)
        if not math.isnan(value):
            total += value
            found = True
    return total if found else math.nan


def _fetch_quarterly_stats(ticker: str) -> pd.DataFrame:
    """Build one row per fiscal quarter with the raw inputs we need."""
    ticker_obj = yf.Ticker(ticker)
    income = _safe_statement(ticker_obj, "quarterly_income_stmt", "quarterly_financials")
    balance = _safe_statement(ticker_obj, "quarterly_balance_sheet")

    if income is None and balance is None:
        LOG.warning("%s: no quarterly statements available from yfinance.", ticker)
        return pd.DataFrame()

    columns: list[Any] = []
    for frame in (income, balance):
        if isinstance(frame, pd.DataFrame):
            columns.extend([column for column in frame.columns if column not in columns])

    records: list[dict[str, Any]] = []
    for column in columns:
        period_end = pd.to_datetime(column, errors="coerce")
        if pd.isna(period_end):
            continue

        net_income = _pick_row(
            income,
            ["Net Income", "Net Income Common Stockholders", "Net Income Including Noncontrolling Interests"],
            column,
        )
        revenue = _pick_row(income, ["Total Revenue", "Operating Revenue"], column)
        eps = _pick_row(income, ["Diluted EPS", "Basic EPS"], column)
        equity = _pick_row(
            balance,
            ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"],
            column,
        )
        total_debt = _pick_row(balance, ["Total Debt"], column)
        if math.isnan(total_debt):
            total_debt = _sum_rows(
                balance,
                [
                    "Long Term Debt",
                    "Current Debt",
                    "Current Debt And Capital Lease Obligation",
                    "Long Term Debt And Capital Lease Obligation",
                ],
                column,
            )
        shares = _pick_row(
            balance,
            ["Ordinary Shares Number", "Share Issued", "Common Stock Shares Outstanding"],
            column,
        )

        records.append(
            {
                "period_end": pd.Timestamp(period_end).normalize(),
                "net_income": net_income,
                "revenue": revenue,
                "eps": eps,
                "equity": equity,
                "total_debt": total_debt,
                "shares": shares,
            }
        )

    if not records:
        return pd.DataFrame()

    quarters = pd.DataFrame(records).drop_duplicates(subset=["period_end"], keep="last")
    quarters = quarters.sort_values("period_end").set_index("period_end")
    return _derive_quarter_metrics(quarters)


def _ttm_or_annualised(series: pd.Series) -> pd.Series:
    """Trailing twelve months when 4 quarters exist, otherwise annualise one quarter."""
    ttm = series.rolling(4, min_periods=4).sum()
    return ttm.where(ttm.notna(), series * 4.0)


def _derive_quarter_metrics(quarters: pd.DataFrame) -> pd.DataFrame:
    frame = quarters.replace([np.inf, -np.inf], np.nan).copy()

    frame["ttm_net_income"] = _ttm_or_annualised(frame["net_income"])
    frame["ttm_revenue"] = _ttm_or_annualised(frame["revenue"])
    frame["ttm_eps"] = _ttm_or_annualised(frame["eps"])

    # A handful of tickers report no EPS line: fall back to TTM earnings / shares.
    missing_eps = frame["ttm_eps"].isna() & frame["ttm_net_income"].notna() & frame["shares"].notna()
    frame.loc[missing_eps, "ttm_eps"] = (
        frame.loc[missing_eps, "ttm_net_income"] / frame.loc[missing_eps, "shares"].replace(0, np.nan)
    )

    frame["roe"] = frame["ttm_net_income"] / frame["equity"].replace(0, np.nan)
    frame["debt_to_equity"] = frame["total_debt"] / frame["equity"].replace(0, np.nan)
    frame["profit_margin"] = frame["ttm_net_income"] / frame["ttm_revenue"].replace(0, np.nan)

    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame[
        [
            "net_income",
            "revenue",
            "eps",
            "equity",
            "total_debt",
            "shares",
            "ttm_net_income",
            "ttm_revenue",
            "ttm_eps",
            "roe",
            "debt_to_equity",
            "profit_margin",
        ]
    ].sort_index()


def _safe_info(ticker: str) -> dict[str, Any]:
    try:
        info = yf.Ticker(ticker).get_info()
        return info if isinstance(info, dict) else {}
    except Exception as exc:
        LOG.debug("%s: `.info` unavailable (%s)", ticker, exc)
        return {}


def load_quarterly_stats(ticker: str, refresh: bool = False) -> tuple[pd.DataFrame, str]:
    """Load derived quarterly stats from cache (fast) or network."""
    cache_path = config.CACHE_DIR / f"{ticker}_fundamentals_quarterly.csv"
    if not refresh and _cache_is_fresh(cache_path, ttl_hours=24):
        try:
            cached = pd.read_csv(cache_path, parse_dates=["period_end"]).set_index("period_end")
            if not cached.empty:
                return cached, "cache"
        except Exception as exc:
            LOG.warning("%s: could not read quarterly cache (%s); refetching.", ticker, exc)

    quarters = _fetch_quarterly_stats(ticker)
    if not quarters.empty:
        quarters.to_csv(cache_path, index_label="period_end")
    return quarters, "yfinance"


def build_fundamentals_daily(
    ticker: str,
    trading_index: pd.DatetimeIndex,
    close: pd.Series,
    refresh: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Forward-fill quarterly ratios onto trading days without look-ahead leakage."""
    trading_index = pd.DatetimeIndex(trading_index).normalize()
    columns = ["pe_ratio", "roe", "debt_to_equity", "profit_margin", "ttm_eps"]

    quarters, source = load_quarterly_stats(ticker, refresh=refresh)
    daily = pd.DataFrame(index=trading_index, columns=columns, dtype=float)

    if not quarters.empty:
        working = quarters.copy()
        working["known_from"] = working.index + pd.Timedelta(days=config.REPORT_LAG_DAYS)
        working = working.dropna(subset=["known_from"]).sort_values("known_from")
        working = working.drop_duplicates(subset=["known_from"], keep="last")

        staged = working.set_index("known_from")[["ttm_eps", "roe", "debt_to_equity", "profit_margin"]]
        union_index = trading_index.union(staged.index).sort_values()
        filled = staged.reindex(union_index).ffill().reindex(trading_index)
        daily[["ttm_eps", "roe", "debt_to_equity", "profit_margin"]] = filled

    # ---- graceful fallback: constants from `.info` (flagged as degraded) ------
    missing_columns = [column for column in columns if daily[column].isna().all()]
    if missing_columns:
        info = _safe_info(ticker)
        fallback = {
            "ttm_eps": info.get("trailingEps"),
            "roe": info.get("returnOnEquity"),
            "debt_to_equity": info.get("debtToEquity"),
            "profit_margin": info.get("profitMargins"),
        }
        used_fallback = False
        for column, value in fallback.items():
            if column not in missing_columns or value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if math.isnan(numeric):
                continue
            if column == "debt_to_equity" and numeric > 10:  # yfinance reports percent
                numeric /= 100.0
            daily[column] = numeric
            used_fallback = True
        if used_fallback:
            source = f"{source}+info-fallback"
            LOG.warning(
                "%s: fundamental columns %s missing from statements - using today's `.info` "
                "snapshot. Research metrics will be flagged as degraded.",
                ticker,
                missing_columns,
            )

    daily["pe_ratio"] = close.astype(float) / daily["ttm_eps"].replace(0, np.nan)
    daily["pe_ratio"] = daily["pe_ratio"].replace([np.inf, -np.inf], np.nan)
    return daily, source


# --------------------------------------------------------------------------- #
# News collection
# --------------------------------------------------------------------------- #
def _news_record(
    title: Any,
    published: Any,
    source: str,
    url: str = "",
    is_synthetic: bool = False,
) -> dict[str, Any] | None:
    text = _normalise_title(title)
    if not text or published is None:
        return None
    try:
        stamp = to_utc_iso(published)
    except Exception:
        return None
    return {
        "title": text,
        "published_utc": stamp,
        "source": source,
        "url": str(url or ""),
        "is_synthetic": bool(is_synthetic),
    }


_FINANCE_KEYWORDS = (
    "stock", "share", "investor", "earnings", "revenue", "profit", "sales", "analyst",
    "market", "quarterly", "guidance", "forecast", "valuation", "buyback", "dividend",
    "ipo", "antitrust", "regulat", "lawsuit", "tariff", "price target", "upgrade",
    "downgrade", "shipment", "supplier", "supply chain", "margin", "outlook",
    "nasdaq", "s&p", "wall street", "ceo", "cfo", "merger", "acquisition",
)


def _looks_financial(*texts: Any) -> bool:
    blob = " ".join(str(text or "").lower() for text in texts)
    return any(keyword in blob for keyword in _FINANCE_KEYWORDS)


def _finnhub_request(ticker: str, start: date, end: date) -> tuple[list[dict[str, Any]], bool]:
    """One Finnhub chunk. Returns ``(records, fatal)``; ``fatal`` stops the loop."""
    response = None
    for attempt in range(1, 4):
        try:
            response = requests.get(
                "https://finnhub.io/api/v1/company-news",
                params={
                    "symbol": ticker,
                    "from": start.isoformat(),
                    "to": end.isoformat(),
                    "token": config.FINNHUB_API_KEY,
                },
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": "stock-fusion-research/0.1"},
            )
            break
        except requests.RequestException as exc:
            # Never log str(exc): it embeds the request URL (and the API token).
            LOG.warning(
                "%s: Finnhub network error (%s) on %s..%s, attempt %d/3.",
                ticker,
                type(exc).__name__,
                start,
                end,
                attempt,
            )
            if attempt < 3:
                _time.sleep(2 * attempt)

    if response is None:
        LOG.warning("%s: skipping Finnhub chunk %s..%s after repeated network errors.", ticker, start, end)
        return [], False

    if response.status_code == 429:
        LOG.warning("%s: Finnhub rate limit hit at %s - keeping headlines fetched so far.", ticker, start)
        return [], True
    if response.status_code in (401, 403):
        LOG.warning("%s: Finnhub rejected the API key (HTTP %d).", ticker, response.status_code)
        return [], True
    if response.status_code != 200:
        LOG.warning("%s: Finnhub HTTP %d for %s..%s - skipping chunk.", ticker, response.status_code, start, end)
        return [], False

    try:
        payload = response.json()
    except ValueError:
        LOG.warning("%s: Finnhub returned non-JSON payload.", ticker)
        return [], False
    if not isinstance(payload, list):
        LOG.warning("%s: Finnhub returned an unexpected payload (%s).", ticker, type(payload).__name__)
        return [], False

    records: list[dict[str, Any]] = []
    for article in payload:
        if not isinstance(article, dict):
            continue
        record = _news_record(
            article.get("headline"),
            article.get("datetime"),
            f"Finnhub/{article.get('source') or 'unknown'}",
            article.get("url", ""),
        )
        if record:
            records.append(record)
    return records, False


def fetch_finnhub_news(ticker: str, start: date, end: date) -> list[dict[str, Any]]:
    """Historical company news via Finnhub, chunked to beat the 250-item cap.

    A single 6-month request for a mega-cap returns only the most recent ~250
    articles (a few days). Small date windows return full coverage, so we walk
    the window in ``FINNHUB_CHUNK_DAYS`` steps at <=60 requests/minute.
    """
    if not config.FINNHUB_API_KEY:
        LOG.info("%s: FINNHUB_API_KEY not set - skipping Finnhub.", ticker)
        return []

    records: list[dict[str, Any]] = []
    chunk_days = max(1, config.FINNHUB_CHUNK_DAYS)
    cursor = start
    requests_made = 0

    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=chunk_days - 1))
        chunk_records, fatal = _finnhub_request(ticker, cursor, chunk_end)
        requests_made += 1
        records.extend(chunk_records)
        if fatal:
            break
        cursor = chunk_end + timedelta(days=1)
        if cursor <= end:
            _time.sleep(config.FINNHUB_REQUEST_INTERVAL)

    LOG.info(
        "%s: Finnhub returned %d headlines across %d request(s) (%s -> %s).",
        ticker,
        len(records),
        requests_made,
        start,
        end,
    )
    return records


def _newsapi_request(
    ticker: str,
    company: str,
    start: date,
    end: date,
) -> tuple[list[dict[str, Any]], bool]:
    """One NewsAPI chunk, filtered for finance-relevant titles."""
    response = None
    for attempt in range(1, 4):
        try:
            response = requests.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": f'"{company}" OR {ticker}',
                    "searchIn": "title",
                    "from": start.isoformat(),
                    "to": end.isoformat(),
                    "language": "en",
                    "sortBy": "publishedAt",
                    "pageSize": 100,
                    "page": 1,
                    "apiKey": config.NEWS_API_KEY,
                },
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": "stock-fusion-research/0.1"},
            )
            break
        except requests.RequestException as exc:
            # Never log str(exc): it embeds the request URL (and the API key).
            LOG.warning(
                "%s: NewsAPI network error (%s) on %s..%s, attempt %d/3.",
                ticker,
                type(exc).__name__,
                start,
                end,
                attempt,
            )
            if attempt < 3:
                _time.sleep(2 * attempt)

    if response is None:
        LOG.warning("%s: skipping NewsAPI chunk %s..%s after repeated network errors.", ticker, start, end)
        return [], False

    if response.status_code == 429:
        LOG.warning("%s: NewsAPI rate limit hit - keeping headlines fetched so far.", ticker)
        return [], True
    if response.status_code in (401, 403):
        LOG.warning("%s: NewsAPI rejected the API key (HTTP %d).", ticker, response.status_code)
        return [], True
    if response.status_code != 200:
        LOG.warning("%s: NewsAPI HTTP %d for %s..%s - skipping chunk.", ticker, response.status_code, start, end)
        return [], False

    try:
        payload = response.json()
    except ValueError:
        return [], False
    articles = payload.get("articles") if isinstance(payload, dict) else None
    if not articles:
        return [], False

    records: list[dict[str, Any]] = []
    for article in articles:
        if not isinstance(article, dict):
            continue
        title = article.get("title")
        description = article.get("description")
        if not _looks_financial(title, description):
            continue
        source_name = (article.get("source") or {}).get("name", "NewsAPI")
        record = _news_record(
            title,
            article.get("publishedAt"),
            f"NewsAPI/{source_name}",
            article.get("url", ""),
        )
        if record:
            records.append(record)
    return records, False


def fetch_newsapi_news(ticker: str, start: date, end: date) -> list[dict[str, Any]]:
    """Recent headlines via NewsAPI, chunked across its 30-day free-tier window."""
    if not config.NEWS_API_KEY:
        LOG.info("%s: NEWS_API_KEY not set - skipping NewsAPI.", ticker)
        return []

    earliest_allowed = date.today() - timedelta(days=29)
    clamped_start = max(start, earliest_allowed)
    if clamped_start > end:
        LOG.info("%s: NewsAPI window is older than its 30-day limit - skipping.", ticker)
        return []

    company = config.COMPANY_NAMES.get(ticker, ticker)
    records: list[dict[str, Any]] = []
    chunk_days = max(1, config.NEWSAPI_CHUNK_DAYS)
    cursor = clamped_start
    requests_made = 0

    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=chunk_days - 1))
        chunk_records, fatal = _newsapi_request(ticker, company, cursor, chunk_end)
        requests_made += 1
        records.extend(chunk_records)
        if fatal:
            break
        cursor = chunk_end + timedelta(days=1)
        if cursor <= end:
            _time.sleep(0.25)

    LOG.info(
        "%s: NewsAPI returned %d finance-filtered headlines across %d request(s) (%s -> %s).",
        ticker,
        len(records),
        requests_made,
        clamped_start,
        end,
    )
    return records


def fetch_yfinance_news(ticker: str, start: date, end: date) -> list[dict[str, Any]]:
    """Best-effort real-time headlines from the Yahoo Finance feed."""
    try:
        raw_items = yf.Ticker(ticker).news or []
    except Exception as exc:
        LOG.debug("%s: yfinance news unavailable (%s).", ticker, exc)
        return []

    records: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        content = item.get("content") if isinstance(item.get("content"), dict) else {}
        title = content.get("title") or item.get("title")
        published = content.get("pubDate") or item.get("providerPublishTime")
        if published is None:
            continue
        provider = (content.get("provider") or {}).get("displayName") or item.get("publisher") or "Yahoo Finance"
        canonical = content.get("canonicalUrl") or {}
        url = canonical.get("url") if isinstance(canonical, dict) else item.get("link", "")

        record = _news_record(title, published, f"Yahoo/{provider}", url or "")
        if not record:
            continue
        published_date = to_market_time(record["published_utc"]).date()
        if start <= published_date <= end:
            records.append(record)

    LOG.info("%s: yfinance returned %d in-window headlines.", ticker, len(records))
    return records


_POSITIVE_TEMPLATES = [
    "{company} beats quarterly earnings expectations as demand accelerates",
    "Analysts raise {ticker} price target citing strong margin expansion",
    "{company} shares climb after record deliveries and upbeat guidance",
    "{ticker} announces buyback programme, boosting investor confidence",
    "{company} wins regulatory approval for its next-generation product",
    "Institutional investors increase stakes in {ticker} ahead of earnings",
]

_NEGATIVE_TEMPLATES = [
    "{company} misses revenue estimates as costs pressure margins",
    "{ticker} slides after cautious guidance and weak demand outlook",
    "Regulators open inquiry into {company} over compliance concerns",
    "Analysts cut {ticker} target on mounting competition and pricing pressure",
    "{company} recalls vehicles after safety investigation widens",
    "Supply-chain disruption threatens {company} production targets",
]

_NEUTRAL_TEMPLATES = [
    "{company} to report quarterly results next week",
    "{ticker} schedules annual shareholder meeting",
    "{company} appoints new board member",
    "What Wall Street is watching ahead of {ticker} earnings",
    "{company} confirms participation in industry conference",
    "{ticker} trading volume in line with 30-day average",
]


def synthesize_news(
    ticker: str,
    trading_days: Iterable[Any],
    prices: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Deterministic synthetic headline fallback (demo mode only).

    Seeded by ``ticker + date`` so repeated runs produce byte-identical output.
    Roughly 55% of items lean with that day's return so the sentiment model has
    something to learn from, but this data is explicitly **not** research-valid.
    """
    company = config.COMPANY_NAMES.get(ticker, ticker)
    records: list[dict[str, Any]] = []
    market_tz = config.MARKET_TZ

    for day in pd.DatetimeIndex(trading_days).normalize():
        rng = random.Random(f"{ticker}:{day.date().isoformat()}")
        count = rng.choices([0, 1, 2, 3], weights=[12, 48, 28, 12])[0]
        if count == 0:
            continue

        daily_return = 0.0
        if prices is not None and day in prices.index:
            try:
                position = prices.index.get_loc(day)
                if isinstance(position, (int, np.integer)) and position > 0:
                    previous = prices["Adj Close"].iloc[position - 1]
                    current = prices["Adj Close"].iloc[position]
                    if previous:
                        daily_return = float(current / previous - 1.0)
            except Exception:
                daily_return = 0.0

        for _ in range(count):
            aligned = rng.random() < 0.55 and abs(daily_return) > 0.002
            if aligned:
                tone = "positive" if daily_return > 0 else "negative"
                roll = rng.random()
                if roll < 0.75:
                    tone_final = tone
                else:
                    tone_final = rng.choice(["positive", "negative", "neutral"])
            else:
                tone_final = rng.choice(["positive", "negative", "neutral"])

            templates = {
                "positive": _POSITIVE_TEMPLATES,
                "negative": _NEGATIVE_TEMPLATES,
                "neutral": _NEUTRAL_TEMPLATES,
            }[tone_final]
            headline = rng.choice(templates).format(company=company, ticker=ticker)

            # 18% of items land after the 16:00 ET close to exercise the roll rule.
            after_close = rng.random() < 0.18
            hour = rng.randint(16, 19) if after_close else rng.randint(8, 15)
            minute = rng.randint(0, 59)
            local = pd.Timestamp(
                year=day.year, month=day.month, day=day.day, hour=hour, minute=minute, tz=market_tz
            )
            record = _news_record(
                headline,
                local.tz_convert("UTC"),
                "Synthetic/Demo",
                "",
                is_synthetic=True,
            )
            if record:
                records.append(record)

    LOG.warning(
        "%s: generated %d DETERMINISTIC SYNTHETIC headlines (demo mode - no news API keys).",
        ticker,
        len(records),
    )
    return records


def _dedupe_news(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    output: list[dict[str, Any]] = []
    for record in records:
        key = (_title_key(record.get("title")), str(record.get("published_utc", ""))[:10])
        if not key[0] or key in seen:
            continue
        seen.add(key)
        output.append(record)
    output.sort(key=lambda item: item.get("published_utc", ""))
    return output


def load_news(
    ticker: str,
    start: date,
    end: date,
    prices: pd.DataFrame | None = None,
    refresh: bool = False,
    offline: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch + cache headlines, returning a DataFrame and source statistics."""
    cache_path = config.CACHE_DIR / f"{ticker}_news_raw.json"
    cached_items: list[dict[str, Any]] = []
    cached_payload: dict[str, Any] = {}

    if cache_path.exists():
        try:
            cached_payload = read_json(cache_path)
            cached_items = cached_payload.get("items", []) if isinstance(cached_payload, dict) else []
        except Exception as exc:
            LOG.warning("%s: could not parse news cache (%s).", ticker, exc)

    if offline:
        if not cached_items:
            raise FileNotFoundError(f"{ticker}: --offline requested but {cache_path.name} is missing/empty.")
        frame = pd.DataFrame(cached_items)
        return _finalise_news_frame(frame, ticker), cached_payload.get("sources", {"cache": len(cached_items)})

    cached_window = cached_payload.get("window", {}) if isinstance(cached_payload, dict) else {}
    try:
        cached_start = parse_date(cached_window.get("start"))
        cached_end = parse_date(cached_window.get("end"))
    except Exception:
        cached_start = cached_end = None

    cache_covers_window = bool(cached_start and cached_end and cached_start <= start and cached_end >= end)
    if cache_covers_window and not refresh and _cache_is_fresh(cache_path):
        LOG.info("%s: using cached headlines (%d items).", ticker, len(cached_items))
        frame = pd.DataFrame(cached_items)
        return _finalise_news_frame(frame, ticker), cached_payload.get("sources", {"cache": len(cached_items)})

    finnhub_items = fetch_finnhub_news(ticker, start, end)
    newsapi_items = fetch_newsapi_news(ticker, start, end)
    yahoo_items = fetch_yfinance_news(ticker, start, end)

    keyed_real_count = len(finnhub_items) + len(newsapi_items)
    synthetic_items: list[dict[str, Any]] = []
    if keyed_real_count == 0:
        synthetic_items = synthesize_news(ticker, prices.index if prices is not None else [], prices)

    # Drop stale synthetic placeholders as soon as a real keyed source responds.
    carryover = [
        item
        for item in cached_items
        if not (keyed_real_count > 0 and item.get("is_synthetic"))
    ]
    merged = _dedupe_news([*carryover, *finnhub_items, *newsapi_items, *yahoo_items, *synthetic_items])
    merged = [item for item in merged if start <= to_market_time(item["published_utc"]).date() <= end]

    sources = {
        "finnhub": len(finnhub_items),
        "newsapi": len(newsapi_items),
        "yfinance": len(yahoo_items),
        "synthetic": len([item for item in merged if item.get("is_synthetic")]),
        "cached_previous": len(cached_items),
        "total_in_window": len(merged),
    }
    payload = {
        "ticker": ticker,
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "items": merged,
    }
    write_json(cache_path, payload)
    LOG.info(
        "%s: cached %d headlines (finnhub=%d, newsapi=%d, yahoo=%d, synthetic=%d).",
        ticker,
        len(merged),
        sources["finnhub"],
        sources["newsapi"],
        sources["yfinance"],
        sources["synthetic"],
    )
    return _finalise_news_frame(pd.DataFrame(merged), ticker), sources


def _finalise_news_frame(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    required = ["title", "published_utc", "source", "url", "is_synthetic"]
    if frame.empty:
        return pd.DataFrame(columns=["ticker", *required])
    for column in required:
        if column not in frame.columns:
            frame[column] = "" if column not in {"is_synthetic"} else False
    frame = frame[required].copy()
    frame.insert(0, "ticker", ticker)
    frame["published_utc"] = frame["published_utc"].astype(str)
    frame["is_synthetic"] = frame["is_synthetic"].fillna(False).astype(bool)
    frame["title"] = frame["title"].map(_normalise_title)
    return frame[frame["title"].astype(bool)].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_ticker(
    ticker: str,
    start: date | None = None,
    end: date | None = None,
    *,
    refresh: bool = False,
    offline: bool = False,
    include_news: bool = True,
    warmup_days: int = config.WARMUP_TRADING_DAYS,
) -> dict[str, Any]:
    """Collect + cache structured data (and optionally news) for one ticker."""
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("ticker must not be empty")

    request_end = parse_date(end, default=date.today())
    request_start = parse_date(start, default=request_end - timedelta(days=config.WINDOW_DAYS))
    assert request_end is not None and request_start is not None
    if request_start > request_end:
        raise ValueError(f"{ticker}: start ({request_start}) is after end ({request_end}).")

    market_path = config.CACHE_DIR / f"{ticker}_market.csv"
    fundamentals_path = config.CACHE_DIR / f"{ticker}_fundamentals_daily.csv"
    meta_path = config.CACHE_DIR / f"{ticker}_meta.json"
    news_path = config.CACHE_DIR / f"{ticker}_news_raw.json"
    fundamentals_source = "cache"

    if offline:
        if not market_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"{ticker}: --offline needs {market_path.name} and {meta_path.name} in data/cache/."
            )
        meta = read_json(meta_path)
        market = pd.read_csv(market_path, index_col=0, parse_dates=True)
        market.index = pd.DatetimeIndex(market.index).normalize()
        market["is_warmup"] = market["is_warmup"].astype(str).str.lower().isin(["true", "1", "1.0"])
        window = MarketWindow(
            ticker=ticker,
            request_start=parse_date(meta["window"]["request_start"]),  # type: ignore[arg-type]
            request_end=parse_date(meta["window"]["request_end"]),      # type: ignore[arg-type]
            eval_start=parse_date(meta["window"]["eval_start"]),        # type: ignore[arg-type]
            eval_end=parse_date(meta["window"]["eval_end"]),            # type: ignore[arg-type]
            warmup_start=parse_date(meta["window"]["warmup_start"]),
            warmup_trading_days=int(meta["window"]["warmup_trading_days"]),
            evaluation_trading_days=int(meta["window"]["evaluation_trading_days"]),
        )
        LOG.info("%s: loaded offline snapshot %s -> %s.", ticker, window.eval_start, window.eval_end)
    else:
        LOG.info("%s: resolving rolling window around %s.", ticker, request_end)
        raw = fetch_prices(
            ticker,
            request_start - timedelta(days=MAX_WARMUP_CALENDAR_DAYS),
            request_end + timedelta(days=7),
        )
        trading_days = _trading_days(raw.index)

        eval_end = _snap_back(request_end, trading_days)
        if eval_end is None:
            raise RuntimeError(f"{ticker}: no trading days available before {request_end}.")
        eval_start = _snap_forward(request_start, trading_days)
        if eval_start is None or eval_start > eval_end:
            raise RuntimeError(f"{ticker}: evaluation window {request_start}..{eval_end} contains no trading days.")

        pre_window = trading_days[trading_days < np.datetime64(pd.Timestamp(eval_start))]
        warmup_slice = pre_window[-warmup_days:] if len(pre_window) else pre_window
        warmup_start = pd.Timestamp(warmup_slice[0]).date() if len(warmup_slice) else eval_start

        keep_mask = (trading_days >= np.datetime64(pd.Timestamp(warmup_start))) & (
            trading_days <= np.datetime64(pd.Timestamp(eval_end))
        )
        selected_days = trading_days[keep_mask]

        market = compute_indicators(raw).loc[pd.DatetimeIndex(selected_days)].copy()
        market.index.name = "date"
        market["is_warmup"] = market.index < pd.Timestamp(eval_start)

        window = MarketWindow(
            ticker=ticker,
            request_start=request_start,
            request_end=request_end,
            eval_start=eval_start,
            eval_end=eval_end,
            warmup_start=warmup_start if len(warmup_slice) else None,
            warmup_trading_days=int(len(warmup_slice)),
            evaluation_trading_days=int(len(selected_days) - len(warmup_slice)),
        )

        if window.warmup_trading_days < min(warmup_days, config.WARMUP_TRADING_DAYS):
            LOG.warning(
                "%s: only %d warm-up trading days available (requested %d).",
                ticker,
                window.warmup_trading_days,
                warmup_days,
            )

        fundamentals, fundamentals_source = build_fundamentals_daily(
            ticker, market.index, market["Close"], refresh=refresh
        )
        market = market.join(fundamentals)
        market.to_csv(market_path, index_label="date")
        fundamentals.to_csv(fundamentals_path, index_label="date")

    if offline:
        fundamentals_source = read_json(meta_path).get("fundamentals_source", "cache")

    sources: dict[str, Any] = {"news": "skipped"}
    if include_news:
        news_start = window.warmup_start or window.eval_start
        news_frame, sources = load_news(
            ticker, news_start, window.eval_end, prices=market, refresh=refresh, offline=offline
        )
        LOG.info("%s: %d headlines ready for scoring.", ticker, len(news_frame))
    else:
        news_frame = pd.DataFrame()

    meta = {
        "ticker": ticker,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": window.to_dict(),
        "fundamentals_source": fundamentals_source,
        "rows": {
            "market": int(len(market)),
            "warmup": int(market["is_warmup"].sum()),
            "evaluation": int((~market["is_warmup"]).sum()),
            "news": int(len(news_frame)),
        },
        "news_sources": sources,
        "files": {},
    }
    for path in (market_path, fundamentals_path, news_path):
        if path.exists():
            meta["files"][path.name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    write_json(meta_path, meta)

    if not offline:
        _write_snapshot(ticker, window, [market_path, fundamentals_path, news_path, meta_path])

    return meta


def _write_snapshot(ticker: str, window: MarketWindow, paths: Sequence[Path]) -> Path:
    snapshot_dir = config.SNAPSHOT_DIR / f"{ticker}_{window.eval_start.isoformat()}_{window.eval_end.isoformat()}"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.exists():
            shutil.copy2(path, snapshot_dir / path.name)
    LOG.info("%s: snapshot frozen at %s", ticker, snapshot_dir)
    return snapshot_dir


def print_summary(meta: dict[str, Any]) -> None:
    window = meta["window"]
    rows = meta["rows"]
    news = meta.get("news_sources", {})
    print()
    print(f"{meta['ticker']}")
    print(f"  window      : {window['eval_start']} -> {window['eval_end']}  "
          f"(+{window['warmup_trading_days']} warm-up days)")
    print(f"  rows        : {rows['market']} total | {rows['warmup']} warm-up | {rows['evaluation']} evaluation")
    print(f"  fundamentals: {meta['fundamentals_source']}")
    if isinstance(news, dict) and "total_in_window" in news:
        print(f"  headlines   : {news['total_in_window']} "
              f"(finnhub={news.get('finnhub', 0)}, newsapi={news.get('newsapi', 0)}, "
              f"yahoo={news.get('yfinance', 0)}, synthetic={news.get('synthetic', 0)})")
    else:
        print(f"  headlines   : {news}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.data_loader",
        description="Phase 1.1 - download prices, fundamentals and headlines into data/cache/.",
    )
    parser.add_argument("--tickers", nargs="+", default=list(config.DEFAULT_TICKERS),
                        help="Tickers to collect (default: %(default)s).")
    parser.add_argument("--start", default=None, help="Optional window start, YYYY-MM-DD.")
    parser.add_argument("--end", default=None, help="Optional window end, YYYY-MM-DD.")
    parser.add_argument("--refresh", action="store_true", help="Ignore caches and re-download everything.")
    parser.add_argument("--offline", action="store_true", help="Use only existing data/cache/ files (no network).")
    parser.add_argument("--no-news", action="store_true", help="Skip news collection (prices + fundamentals only).")
    parser.add_argument("--log-level", default=None, help="DEBUG | INFO | WARNING (default: env LOG_LEVEL).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)

    start = parse_date(args.start)
    end = parse_date(args.end)
    failures = 0

    for ticker in args.tickers:
        try:
            meta = build_ticker(
                ticker,
                start,
                end,
                refresh=args.refresh,
                offline=args.offline,
                include_news=not args.no_news,
            )
            print_summary(meta)
        except Exception as exc:
            failures += 1
            LOG.error("%s: collection failed - %s", ticker.upper(), exc)
            if LOG.isEnabledFor(logging.DEBUG):
                LOG.exception("traceback")

    print()
    if failures:
        print(f"Finished with {failures} failure(s). Check the log above.")
        return 1
    print("All tickers collected successfully. Next: python -m pipeline.features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
