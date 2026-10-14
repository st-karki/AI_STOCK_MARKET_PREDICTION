"""Phase 1.1 - feature extraction & scoring layer.

* Aligns every headline to US/Eastern market time and enforces the strict
  **16:00 ET cut-off**: anything published after the close, on a weekend or on a
  holiday is rolled forward to the next trading day's sentiment bucket.
* Scores headlines with ``ProsusAI/finbert`` (batched, cached by text hash) and
  degrades gracefully to a deterministic lexicon scorer if torch/the model is
  unavailable.
* Builds daily sentiment features (``sentiment_raw``, ``sentiment_score`` 0-100,
  ``headline_volume``, ``sentiment_momentum_3d``), a composite 0-100
  Fundamental Health Score, and the next-day directional target used in Phase 1.2.
* Writes ``{ticker}_dataset.csv`` ready for ``pipeline/models.py``.

Run as a module::

    python -m pipeline.features
    python -m pipeline.features --tickers AAPL TSLA --limit-headlines 40
    python -m pipeline.features --no-finbert          # instant lexicon smoke test
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import re
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import config, data_loader
else:
    from pipeline import config, data_loader

LOG = logging.getLogger("pipeline.features")

SCORE_CACHE_COLUMNS = [
    "text_hash",
    "title",
    "label",
    "confidence",
    "p_positive",
    "p_negative",
    "p_neutral",
    "model",
]

LEXICON_MODEL_TAG = "lexicon-fallback"

# --------------------------------------------------------------------------- #
# Fundamental Health Score curves: (metric value, 0-100 sub-score)
# --------------------------------------------------------------------------- #
PE_CURVE = [(0.0, 70.0), (10.0, 100.0), (15.0, 95.0), (25.0, 70.0), (40.0, 35.0), (80.0, 5.0), (200.0, 0.0)]
ROE_CURVE = [(-0.2, 0.0), (0.0, 20.0), (0.10, 60.0), (0.20, 85.0), (0.40, 100.0), (1.0, 100.0)]
DEBT_CURVE = [(0.0, 100.0), (0.3, 95.0), (0.75, 75.0), (1.5, 40.0), (3.0, 5.0), (6.0, 0.0)]
MARGIN_CURVE = [(-0.2, 0.0), (0.0, 20.0), (0.10, 55.0), (0.25, 85.0), (0.50, 100.0)]
RSI_CURVE = [(0.0, 20.0), (30.0, 55.0), (50.0, 65.0), (70.0, 45.0), (100.0, 20.0)]
SMA_RATIO_CURVE = [(0.80, 20.0), (0.95, 45.0), (1.00, 55.0), (1.05, 75.0), (1.20, 95.0)]


# --------------------------------------------------------------------------- #
# Headline timestamp alignment (zero look-ahead)
# --------------------------------------------------------------------------- #
def assign_feature_dates(
    news: pd.DataFrame,
    trading_index: Iterable[Any],
    close_time=config.MARKET_CLOSE,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Map each headline to the trading day whose close it may inform.

    Rules
    -----
    * Convert UTC -> ``America/New_York``.
    * ``published_at >= 16:00 ET`` on trading day ``t`` -> bucket ``t+1``.
    * Weekend / holiday publications -> next trading day.
    * Headlines after the final trading day in the window are dropped (they can
      never inform a target inside the dataset).
    """
    if news.empty:
        empty = news.copy()
        empty["eligible_date"] = pd.Series(dtype="object")
        empty["feature_date"] = pd.Series(dtype="datetime64[ns]")
        return empty, {"total": 0, "rolled_after_close": 0, "rolled_non_trading": 0, "dropped": 0}

    days = np.asarray(pd.DatetimeIndex(pd.to_datetime(list(trading_index))).normalize().values)
    if len(days) == 0:
        raise ValueError("assign_feature_dates() requires at least one trading day.")

    frame = news.copy()
    buckets: list[Any] = []
    eligible_dates: list[date] = []
    after_close_count = 0
    non_trading_count = 0

    for published in frame["published_utc"]:
        local = data_loader.to_market_time(published)
        eligible = local.date()

        if local.time() >= close_time:
            eligible = eligible + timedelta(days=1)
            after_close_count += 1

        eligible_stamp = pd.Timestamp(eligible)
        if not bool((days == np.datetime64(eligible_stamp)).any()):
            non_trading_count += 1

        position = int(np.searchsorted(days, np.datetime64(eligible_stamp), side="left"))
        buckets.append(pd.Timestamp(days[position]) if position < len(days) else pd.NaT)
        eligible_dates.append(eligible)

    frame["eligible_date"] = eligible_dates
    frame["feature_date"] = buckets
    dropped = int(frame["feature_date"].isna().sum())
    frame = frame.dropna(subset=["feature_date"]).reset_index(drop=True)

    stats = {
        "total": int(len(frame)) + dropped,
        "rolled_after_close": after_close_count,
        "rolled_non_trading": non_trading_count,
        "dropped": dropped,
        "kept": int(len(frame)),
    }
    return frame, stats


# --------------------------------------------------------------------------- #
# FinBERT
# --------------------------------------------------------------------------- #
class FinBERTSentimentScorer:
    """Batched CPU inference for ``ProsusAI/finbert``."""

    def __init__(self, model_name: str | None = None, batch_size: int = 16, max_length: int = 64) -> None:
        import torch  # local import keeps the module importable without torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.model_name = model_name or config.FINBERT_MODEL
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(8, int(max_length))

        LOG.info("Loading FinBERT '%s' on CPU (first run downloads ~420 MB)...", self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.eval()

        label_map = {int(key): str(value).lower() for key, value in self.model.config.id2label.items()}
        indices: dict[str, int] = {}
        for index, label in label_map.items():
            if "pos" in label:
                indices["positive"] = index
            elif "neg" in label:
                indices["negative"] = index
            elif "neu" in label:
                indices["neutral"] = index
        # ProsusAI/finbert ships {0: positive, 1: negative, 2: neutral}
        if len(indices) != 3:
            LOG.warning("Unexpected FinBERT label map %s - assuming [positive, negative, neutral].", label_map)
            indices = {"positive": 0, "negative": 1, "neutral": 2}
        self._indices = indices
        LOG.info("FinBERT ready (%d labels: %s).", len(label_map), label_map)

    def score(self, texts: Sequence[str]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [str(text) if text is not None else "" for text in texts[start : start + self.batch_size]]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with self._torch.no_grad():
                logits = self.model(**encoded).logits
            probabilities = self._torch.softmax(logits, dim=-1).cpu().numpy()

            for text, distribution in zip(batch, probabilities):
                scores = {
                    "p_positive": float(distribution[self._indices["positive"]]),
                    "p_negative": float(distribution[self._indices["negative"]]),
                    "p_neutral": float(distribution[self._indices["neutral"]]),
                }
                label = max(scores, key=scores.get).replace("p_", "")
                rows.append(
                    {
                        "title": text,
                        "label": label,
                        "confidence": float(scores[f"p_{label}"]),
                        **scores,
                    }
                )
            LOG.info("Scored %d/%d headlines.", min(start + self.batch_size, len(texts)), len(texts))
        return pd.DataFrame(rows)


_POSITIVE_WORDS = {
    "beat", "beats", "record", "surge", "surges", "soar", "soars", "rally", "rallies", "upgrade",
    "upgraded", "growth", "profit", "profits", "strong", "stronger", "outperform", "buyback",
    "approval", "approved", "wins", "win", "boost", "boosts", "raises", "raised", "gain", "gains",
    "bullish", "expansion", "partnership", "breakthrough", "demand", "confidence", "optimistic",
}
_NEGATIVE_WORDS = {
    "miss", "misses", "missed", "plunge", "plunges", "slump", "slumps", "drop", "drops", "fall",
    "falls", "downgrade", "downgraded", "loss", "losses", "weak", "weaker", "underperform",
    "lawsuit", "probe", "inquiry", "recall", "recalls", "investigation", "cut", "cuts", "warns",
    "warning", "bearish", "decline", "declines", "layoffs", "delay", "delays", "risk", "concern",
    "pressure", "disruption", "shortage", "fraud", "fine",
}


def lexicon_score(texts: Sequence[str]) -> pd.DataFrame:
    """Deterministic fallback scorer so the pipeline runs without torch."""
    rows: list[dict[str, Any]] = []
    for text in texts:
        tokens = re.findall(r"[a-z']+", str(text).lower())
        positives = sum(1 for token in tokens if token in _POSITIVE_WORDS)
        negatives = sum(1 for token in tokens if token in _NEGATIVE_WORDS)
        total = positives + negatives
        polarity = (positives - negatives) / total if total else 0.0

        p_positive = max(0.0, polarity) * 0.9
        p_negative = max(0.0, -polarity) * 0.9
        p_neutral = 1.0 - p_positive - p_negative
        scores = {"positive": p_positive, "negative": p_negative, "neutral": p_neutral}
        label = max(scores, key=scores.get)
        rows.append(
            {
                "title": str(text),
                "label": label,
                "confidence": float(scores[label]),
                "p_positive": p_positive,
                "p_negative": p_negative,
                "p_neutral": p_neutral,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Score cache
# --------------------------------------------------------------------------- #
def text_hash(text: Any) -> str:
    normalised = " ".join(str(text or "").lower().split())
    return hashlib.sha1(normalised.encode("utf-8")).hexdigest()


def _score_cache_path(ticker: str) -> Path:
    return config.CACHE_DIR / f"{ticker}_finbert_scores.csv"


def _read_score_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=SCORE_CACHE_COLUMNS)
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        LOG.warning("Could not read FinBERT cache (%s); ignoring it.", exc)
        return pd.DataFrame(columns=SCORE_CACHE_COLUMNS)
    for column in SCORE_CACHE_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[SCORE_CACHE_COLUMNS]


def score_headlines(
    news: pd.DataFrame,
    ticker: str,
    *,
    refresh: bool = False,
    limit: int | None = None,
    use_finbert: bool = True,
    batch_size: int = 16,
) -> pd.DataFrame:
    """Score unique headlines, reusing the on-disk cache; returns news + probabilities."""
    if news.empty:
        frame = news.copy()
        for column in ("sentiment_score", "p_positive", "p_negative", "p_neutral", "label", "confidence"):
            frame[column] = pd.Series(dtype=float)
        return frame

    frame = news.copy()
    frame["text_hash"] = frame["title"].map(text_hash)
    if limit is not None and limit > 0:
        frame = frame.sort_values("published_utc").tail(int(limit)).reset_index(drop=True)
        LOG.info("%s: scoring only the %d most recent headlines (smoke-test mode).", ticker, len(frame))

    cache_path = _score_cache_path(ticker)
    cache = _read_score_cache(cache_path)
    model_tag = config.FINBERT_MODEL if use_finbert else LEXICON_MODEL_TAG

    if refresh:
        cache = cache[cache["model"] != model_tag]

    cached = cache[cache["model"] == model_tag]
    unique = frame[["text_hash", "title"]].drop_duplicates(subset=["text_hash"])
    todo = unique[~unique["text_hash"].isin(cached["text_hash"])]

    new_rows = pd.DataFrame(columns=SCORE_CACHE_COLUMNS)
    if not todo.empty:
        texts = todo["title"].tolist()
        scored: pd.DataFrame | None = None

        if use_finbert:
            try:
                scorer = FinBERTSentimentScorer(batch_size=batch_size)
                scored = scorer.score(texts)
                scored["model"] = config.FINBERT_MODEL
            except Exception as exc:  # missing wheels, offline HF hub, OOM ...
                LOG.error("FinBERT unavailable (%s). Falling back to the lexicon scorer.", exc)
                scored = None

        if scored is None:
            scored = lexicon_score(texts)
            scored["model"] = LEXICON_MODEL_TAG

        scored["text_hash"] = todo["text_hash"].to_numpy()
        new_rows = scored[SCORE_CACHE_COLUMNS]
        LOG.info("%s: scored %d new headlines with %s.", ticker, len(new_rows), new_rows["model"].iloc[0])

    combined = pd.concat([cache, new_rows], ignore_index=True)
    combined = combined.drop_duplicates(subset=["text_hash", "model"], keep="last")
    try:
        combined.to_csv(cache_path, index=False)
    except OSError as exc:
        LOG.warning("%s: could not write FinBERT cache (%s).", ticker, exc)

    # One row per headline: prefer FinBERT when available (unless the caller
    # explicitly asked for the lexicon fallback).
    available = combined.dropna(subset=["model"]).copy()
    if available.empty:
        for column in ("label", "confidence", "p_positive", "p_negative", "p_neutral"):
            frame[column] = np.nan
        frame["sentiment_score"] = np.nan
        return frame

    preferred = config.FINBERT_MODEL if use_finbert else LEXICON_MODEL_TAG
    available["_priority"] = (available["model"] == preferred).astype(int)
    available = (
        available.sort_values(["text_hash", "_priority"], kind="stable")
        .drop_duplicates(subset=["text_hash"], keep="last")
        .drop(columns=["_priority"])
    )

    merged = frame.merge(available, on="text_hash", how="left", suffixes=("", "_cache"))
    if "title_cache" in merged.columns:
        merged = merged.drop(columns=["title_cache"])
    merged["sentiment_score"] = merged["p_positive"] - merged["p_negative"]
    return merged


# --------------------------------------------------------------------------- #
# Daily sentiment aggregation
# --------------------------------------------------------------------------- #
_SOURCE_PRIORITY = {"Finnhub": 0, "NewsAPI": 1, "Yahoo": 2, "Synthetic": 3}


def _source_priority(source: Any) -> int:
    name = str(source or "").split("/")[0].strip()
    return _SOURCE_PRIORITY.get(name, 2)


def sample_headlines_for_scoring(news: pd.DataFrame, max_per_day: int | None) -> pd.DataFrame:
    """Deterministically cap FinBERT work per trading day.

    Syndicated mega-caps can produce 50+ articles/day; scoring 6 months of them
    on CPU is wasteful. Keep the highest-quality sources first (Finnhub before
    NewsAPI before Yahoo before synthetic) and at most ``max_per_day`` rows.
    ``headline_volume`` still uses the *full* count, so volume is not lost.
    """
    if news.empty or not max_per_day or int(max_per_day) <= 0:
        return news

    frame = news.copy()
    frame["_source_priority"] = frame["source"].map(_source_priority)
    frame = (
        frame.sort_values(
            ["feature_date", "_source_priority", "published_utc"],
            kind="stable",
        )
        .groupby("feature_date", group_keys=False)
        .head(int(max_per_day))
        .drop(columns=["_source_priority"])
    )
    return frame.reset_index(drop=True)


def aggregate_daily_sentiment(
    scored_news: pd.DataFrame,
    trading_index: Iterable[Any],
    volume_counts: pd.Series | None = None,
) -> pd.DataFrame:
    """Aggregate headline-level probabilities into one row per trading day.

    ``volume_counts`` optionally carries the *true* daily article count (before
    the FinBERT sampling cap); otherwise the scored-row count is used.
    """
    index = pd.DatetimeIndex(pd.to_datetime(list(trading_index))).normalize()
    output = pd.DataFrame(index=index)
    output.index.name = "date"

    if volume_counts is not None and len(volume_counts):
        counts = pd.to_numeric(volume_counts, errors="coerce")
        counts.index = pd.to_datetime(counts.index).normalize()
        output["headline_volume"] = counts.reindex(index).fillna(0.0)
    else:
        output["headline_volume"] = 0.0

    if scored_news.empty or "feature_date" not in scored_news.columns:
        output["sentiment_raw"] = 0.0
        output["sentiment_score"] = 50.0
        output["sentiment_momentum_3d"] = 0.0
        output["pos_share"] = 0.0
        output["neg_share"] = 0.0
        return output

    usable = scored_news.dropna(subset=["sentiment_score", "feature_date"]).copy()
    usable["feature_date"] = pd.to_datetime(usable["feature_date"]).dt.normalize()
    grouped = usable.groupby("feature_date")

    output["sentiment_raw"] = grouped["sentiment_score"].mean()
    if volume_counts is None:
        output["headline_volume"] = grouped.size().astype(float)
    output["pos_share"] = grouped["p_positive"].mean()
    output["neg_share"] = grouped["p_negative"].mean()

    output = output.reindex(index)
    output["headline_volume"] = output["headline_volume"].fillna(0.0)
    output["sentiment_raw"] = output["sentiment_raw"].fillna(0.0)   # no news == neutral
    output["pos_share"] = output["pos_share"].fillna(0.0)
    output["neg_share"] = output["neg_share"].fillna(0.0)

    output["sentiment_score"] = (output["sentiment_raw"] + 1.0) * 50.0
    output["sentiment_momentum_3d"] = output["sentiment_raw"].rolling(3, min_periods=1).mean()
    return output


# --------------------------------------------------------------------------- #
# Fundamental Health Score (0-100)
# --------------------------------------------------------------------------- #
def _curve_component(values: pd.Series | None, points: Sequence[tuple[float, float]]) -> pd.Series:
    if values is None:
        return pd.Series(dtype=float)
    numeric = pd.to_numeric(values, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    result = pd.Series(np.nan, index=numeric.index, dtype=float)
    mask = numeric.notna()
    if mask.any():
        xp = np.array([point[0] for point in points], dtype=float)
        fp = np.array([point[1] for point in points], dtype=float)
        result.loc[mask] = np.interp(numeric.loc[mask].to_numpy(dtype=float), xp, fp)
    return result


def _numeric_column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce")


def compute_fundamental_health_score(frame: pd.DataFrame) -> pd.Series:
    """Weighted composite of valuation, profitability, leverage and trend sub-scores."""
    pe = _numeric_column(frame, "pe_ratio")
    roe = _numeric_column(frame, "roe")
    debt = _numeric_column(frame, "debt_to_equity")
    margin = _numeric_column(frame, "profit_margin")
    rsi = _numeric_column(frame, "rsi_14")
    sma_ratio = _numeric_column(frame, "sma_ratio")

    pe_score = _curve_component(pe.where(pe > 0), PE_CURVE)
    pe_score = pe_score.mask(pe <= 0, 10.0)  # loss-making companies are penalised, not "cheap"

    roe_score = _curve_component(roe, ROE_CURVE)

    debt_score = _curve_component(debt, DEBT_CURVE)
    debt_score = debt_score.mask(debt < 0, 5.0)  # negative equity destroys the ratio

    margin_score = _curve_component(margin, MARGIN_CURVE)
    rsi_score = _curve_component(rsi, RSI_CURVE)
    sma_score = _curve_component(sma_ratio, SMA_RATIO_CURVE)

    components = {
        "pe_ratio": pe_score,
        "roe": roe_score,
        "debt_to_equity": debt_score,
        "profit_margin": margin_score,
        "rsi_14": rsi_score,
        "sma_ratio": sma_score,
    }

    weighted_sum = pd.Series(0.0, index=frame.index)
    weight_sum = pd.Series(0.0, index=frame.index)
    for name, weight in config.FUNDAMENTAL_SCORE_WEIGHTS.items():
        component = components[name] if name in components else None
        if component is None or component.empty:
            continue
        weighted_sum = weighted_sum.add(component.fillna(0.0) * weight, fill_value=0.0)
        weight_sum = weight_sum.add(component.notna().astype(float) * weight, fill_value=0.0)

    score = (weighted_sum / weight_sum.replace(0.0, np.nan)).clip(0.0, 100.0)
    return score.round(2)


# --------------------------------------------------------------------------- #
# Dataset assembly
# --------------------------------------------------------------------------- #
def load_market_frame(ticker: str, *, auto_build: bool = True, refresh: bool = False) -> pd.DataFrame:
    ticker = ticker.upper()
    path = config.CACHE_DIR / f"{ticker}_market.csv"

    needs_build = refresh or not path.exists() or not data_loader._cache_is_fresh(path)
    if needs_build and auto_build:
        LOG.info("%s: market cache missing/stale - running data_loader.", ticker)
        data_loader.build_ticker(ticker, refresh=refresh, include_news=True)
    if not path.exists():
        raise FileNotFoundError(
            f"{ticker}: {path.name} not found. Run `python -m pipeline.data_loader --tickers {ticker}` first."
        )

    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = pd.DatetimeIndex(frame.index).normalize()
    frame.index.name = "date"
    if "is_warmup" in frame.columns:
        frame["is_warmup"] = frame["is_warmup"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return frame


def load_scored_headlines(ticker: str) -> pd.DataFrame:
    """Read the last scoring pass (headline + label + probability + bucket date)."""
    path = config.CACHE_DIR / f"{ticker.upper()}_scored_headlines.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        LOG.warning("%s: cannot read %s (%s).", ticker, path.name, exc)
        return pd.DataFrame()
    if "feature_date" in frame.columns:
        frame["feature_date"] = pd.to_datetime(frame["feature_date"], errors="coerce")
    return frame


def load_news_frame(ticker: str) -> pd.DataFrame:
    ticker = ticker.upper()
    path = config.CACHE_DIR / f"{ticker}_news_raw.json"
    if not path.exists():
        return pd.DataFrame(columns=["ticker", "title", "published_utc", "source", "url", "is_synthetic"])
    try:
        payload = data_loader.read_json(path)
    except Exception as exc:
        LOG.warning("%s: cannot parse %s (%s).", ticker, path.name, exc)
        return pd.DataFrame(columns=["ticker", "title", "published_utc", "source", "url", "is_synthetic"])

    items = payload.get("items", []) if isinstance(payload, dict) else []
    if not items:
        return pd.DataFrame(columns=["ticker", "title", "published_utc", "source", "url", "is_synthetic"])
    return data_loader._finalise_news_frame(pd.DataFrame(items), ticker)


def build_dataset(
    ticker: str,
    *,
    refresh: bool = False,
    limit_headlines: int | None = None,
    use_finbert: bool = True,
    batch_size: int = 16,
    auto_build: bool = True,
    max_per_day: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge market, sentiment and fundamental streams into the modelling table."""
    ticker = ticker.upper()
    market = load_market_frame(ticker, auto_build=auto_build, refresh=refresh)
    news = load_news_frame(ticker)

    aligned_news, alignment_stats = assign_feature_dates(news, market.index) if not news.empty else (
        news.copy(),
        {"total": 0, "rolled_after_close": 0, "rolled_non_trading": 0, "dropped": 0, "kept": 0},
    )
    if max_per_day is None:
        max_per_day = config.MAX_HEADLINES_PER_DAY

    # True daily volume comes from every fetched headline (after de-duplication);
    # FinBERT only scores a deterministic sample per day.
    volume_counts = (
        aligned_news.groupby("feature_date").size()
        if not aligned_news.empty and "feature_date" in aligned_news.columns
        else None
    )
    scoring_news = sample_headlines_for_scoring(aligned_news, max_per_day)

    scored_news = score_headlines(
        scoring_news,
        ticker,
        refresh=refresh,
        limit=limit_headlines,
        use_finbert=use_finbert,
        batch_size=batch_size,
    )
    sentiment_daily = aggregate_daily_sentiment(scored_news, market.index, volume_counts=volume_counts)


    dataset = market.join(sentiment_daily, how="left")
    dataset["fundamental_score"] = compute_fundamental_health_score(dataset)

    dataset["next_return"] = dataset["Adj Close"].shift(-1) / dataset["Adj Close"] - 1.0
    target = (dataset["next_return"] > 0).astype(float)
    target[dataset["next_return"].isna()] = np.nan
    dataset["target_up"] = target.astype("Int64")
    dataset["forward_date"] = pd.Series(dataset.index, index=dataset.index).shift(-1)

    dataset.to_csv(config.CACHE_DIR / f"{ticker}_dataset.csv", index_label="date")
    sentiment_daily.to_csv(config.CACHE_DIR / f"{ticker}_sentiment_daily.csv", index_label="date")
    scored_news.to_csv(config.CACHE_DIR / f"{ticker}_scored_headlines.csv", index=False)

    evaluation = dataset[~dataset["is_warmup"]]
    labelled = evaluation.dropna(subset=["target_up"])
    up_count = int((labelled["target_up"] == 1).sum()) if len(labelled) else 0
    down_count = int((labelled["target_up"] == 0).sum()) if len(labelled) else 0
    evaluation_days_with_news = (
        int((volume_counts.reindex(evaluation.index).fillna(0.0) > 0).sum())
        if volume_counts is not None and len(volume_counts)
        else 0
    )

    scorer_name = config.FINBERT_MODEL if use_finbert else LEXICON_MODEL_TAG
    if not scored_news.empty and "model" in scored_news.columns:
        used_models = [str(value) for value in scored_news["model"].dropna().unique()]
        if used_models:
            scorer_name = used_models[0]

    evaluation_start = dataset.index[~dataset["is_warmup"]].min()
    evaluation_end = dataset.index.max()

    meta: dict[str, Any] = {
        "ticker": ticker,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scorer": scorer_name,
        "rows": {
            "total": int(len(dataset)),
            "warmup": int(dataset["is_warmup"].sum()),
            "evaluation": int(len(evaluation)),
            "labelled_evaluation": int(len(labelled)),
        },
        "label_balance": {
            "up": up_count,
            "down": down_count,
            "up_share": round(up_count / len(labelled), 4) if len(labelled) else None,
        },
        "news": {
            "raw": int(len(news)),
            "scored": int(scored_news["sentiment_score"].notna().sum()) if not scored_news.empty else 0,
            "scored_input": int(len(scoring_news)),
            "max_per_day": int(max_per_day or 0),
            "coverage_days": int((volume_counts > 0).sum()) if volume_counts is not None else 0,
            "evaluation_days": int((~dataset["is_warmup"]).sum()),
            "evaluation_days_with_news": evaluation_days_with_news,
            **alignment_stats,
        },
        "features": config.ALL_FEATURES,
        "window": {
            "eval_start": evaluation_start.date().isoformat() if pd.notna(evaluation_start) else None,
            "eval_end": evaluation_end.date().isoformat(),
            "warmup_start": dataset.index.min().date().isoformat(),
        },
    }
    data_loader.write_json(config.CACHE_DIR / f"{ticker}_features_meta.json", meta)

    if pd.notna(evaluation_start):
        snapshot_dir = config.SNAPSHOT_DIR / f"{ticker}_{evaluation_start.date()}_{evaluation_end.date()}"
        if snapshot_dir.exists():
            for filename in (f"{ticker}_dataset.csv", f"{ticker}_sentiment_daily.csv", f"{ticker}_features_meta.json"):
                source = config.CACHE_DIR / filename
                if source.exists():
                    shutil.copy2(source, snapshot_dir / filename)

    return dataset, meta


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def probability_to_signal(probability: float | None) -> str:
    """Map P(UP) to the actionable label used by the fusion engine."""
    if probability is None or (isinstance(probability, float) and math.isnan(probability)):
        return "HOLD"
    if probability >= config.SIGNAL_BUY_THRESHOLD:
        return "BUY"
    if probability <= config.SIGNAL_SELL_THRESHOLD:
        return "SELL"
    return "HOLD"


def print_summary(dataset: pd.DataFrame, meta: dict[str, Any], scored_news: pd.DataFrame | None = None) -> None:
    rows = meta["rows"]
    news = meta["news"]
    balance = meta["label_balance"]
    evaluation = dataset[~dataset["is_warmup"]]

    print()
    print(f"{meta['ticker']}")
    print(
        f"  dataset     : {rows['total']} rows | {rows['warmup']} warm-up | "
        f"{rows['evaluation']} evaluation | {rows['labelled_evaluation']} labelled"
    )
    if balance["up_share"] is not None:
        print(
            f"  target      : UP {balance['up']} / DOWN {balance['down']} "
            f"({balance['up_share'] * 100:.1f}% up days)"
        )
    print(
        f"  headlines   : {news['scored']} scored of {news['raw']} raw "
        f"| {news['rolled_after_close']} rolled past 16:00 ET "
        f"| {news['rolled_non_trading']} off-calendar | {news['dropped']} dropped"
    )
    if news.get("max_per_day"):
        print(
            f"  news coverage: {news['coverage_days']} days with news "
            f"({news.get('evaluation_days_with_news', 0)}/{news['evaluation_days']} evaluation days) "
            f"| FinBERT cap {news['max_per_day']}/day "
            f"({news['scored_input']} sampled for scoring)"
        )
    print(f"  scorer      : {meta['scorer']}")

    if not evaluation.empty:
        latest = evaluation.iloc[-1]
        print(
            f"  latest {latest.name.date()} : close {latest['Close']:.2f} "
            f"| sentiment {latest['sentiment_score']:.1f}/100 "
            f"| fundamental {latest['fundamental_score']:.1f}/100"
        )
        ratios = [
            ("pe", latest.get("pe_ratio"), "{:.2f}"),
            ("roe", latest.get("roe"), "{:.3f}"),
            ("d/e", latest.get("debt_to_equity"), "{:.2f}"),
            ("margin", latest.get("profit_margin"), "{:.3f}"),
            ("rsi", latest.get("rsi_14"), "{:.1f}"),
        ]
        rendered = []
        for label, value, fmt in ratios:
            rendered.append(f"{label} {fmt.format(value) if pd.notna(value) else 'n/a'}")
        print("  ratios      : " + " | ".join(rendered))

    if scored_news is not None and not scored_news.empty:
        print("  recent headlines:")
        recent = scored_news.dropna(subset=["sentiment_score"]).sort_values("published_utc").tail(5)
        for _, row in recent.iterrows():
            bucket = row["feature_date"].date() if pd.notna(row.get("feature_date")) else "n/a"
            print(
                f"    [{row['label']:>8} {row['confidence'] * 100:5.1f}%] "
                f"{str(row['title'])[:78]}  -> {bucket}"
            )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.features",
        description="Phase 1.1 - FinBERT sentiment + fundamental features -> data/cache/{ticker}_dataset.csv",
    )
    parser.add_argument("--tickers", nargs="+", default=list(config.DEFAULT_TICKERS),
                        help="Tickers to process (default: %(default)s).")
    parser.add_argument("--refresh", action="store_true", help="Ignore caches (metrics + FinBERT scores).")
    parser.add_argument("--limit-headlines", type=int, default=None,
                        help="Only score the N most recent headlines (fast smoke test).")
    parser.add_argument("--no-finbert", action="store_true", help="Use the lexicon scorer (no model download).")
    parser.add_argument("--batch-size", type=int, default=16, help="FinBERT inference batch size (default: 16).")
    parser.add_argument("--max-headlines-per-day", type=int, default=config.MAX_HEADLINES_PER_DAY,
                        help="Cap FinBERT scoring per trading day (0 = score everything; default: 8).")
    parser.add_argument("--no-auto-build", action="store_true",
                        help="Fail instead of running data_loader when the market cache is missing.")
    parser.add_argument("--start", default=None, help="Optional window start for an auto-build (YYYY-MM-DD).")
    parser.add_argument("--end", default=None, help="Optional window end for an auto-build (YYYY-MM-DD).")
    parser.add_argument("--log-level", default=None, help="DEBUG | INFO | WARNING.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_loader.configure_logging(args.log_level)

    failures = 0
    for ticker in args.tickers:
        ticker = ticker.upper()
        try:
            market_path = config.CACHE_DIR / f"{ticker}_market.csv"
            if args.no_auto_build and not market_path.exists():
                raise FileNotFoundError(
                    f"{ticker}: no market cache. Run `python -m pipeline.data_loader --tickers {ticker}`."
                )

            auto_build = not args.no_auto_build
            if auto_build and (args.refresh or args.start or args.end):
                LOG.info("%s: collecting fresh market data via data_loader...", ticker)
                data_loader.build_ticker(ticker, start=args.start, end=args.end, refresh=args.refresh)
                auto_build = False  # already refreshed above - avoid a second download

            dataset, meta = build_dataset(
                ticker,
                refresh=args.refresh,
                limit_headlines=args.limit_headlines,
                use_finbert=not args.no_finbert,
                batch_size=args.batch_size,
                auto_build=auto_build,
                max_per_day=args.max_headlines_per_day,
            )

            print_summary(dataset, meta, load_scored_headlines(ticker))
        except Exception as exc:
            failures += 1
            LOG.error("%s: feature build failed - %s", ticker, exc)
            if LOG.isEnabledFor(logging.DEBUG):
                LOG.exception("traceback")

    print()
    if failures:
        print(f"Finished with {failures} failure(s).")
        return 1
    print("Datasets ready in data/cache/. Next: pipeline/models.py (Phase 1.2).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
