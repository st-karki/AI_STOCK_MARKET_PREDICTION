"""Phase 2 - FastAPI backend serving the pre-computed research artifacts.

Endpoints
---------
* ``GET /api/analyze?ticker=AAPL[&refresh=true]``
    Current signal, probability breakdown, 0-100 scores, fundamentals table,
    6-month time series with walk-forward BUY/SELL markers, recent headlines.
* ``GET /api/evaluation?ticker=AAPL[&refresh=true]``
    Holdout metrics + confusion matrices for Models 1/2/3, 5-fold walk-forward
    CV, and the AI-vs-Buy&Hold backtest.
* ``GET /api/health``
    Liveness + which artifacts exist.
* ``GET /`` / ``/static/*``
    The zero-build dashboard (Phase 3).

Artifacts are loaded from ``models/{ticker}_artifacts.joblib`` (trained by
``pipeline.models``) into an in-memory cache keyed on file mtime with a TTL.
``refresh=true`` re-runs the whole data -> FinBERT -> training pipeline first.

Run::

    .\\.venv\\Scripts\\python.exe app.py
    # or
    .\\.venv\\Scripts\\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pipeline import config, data_loader, models

LOG = logging.getLogger("app")
data_loader.configure_logging()

app = FastAPI(
    title="AI-Powered Stock Market Analysis",
    description="Multi-modal fusion of FinBERT news sentiment and fundamental ratios (AAPL / TSLA).",
    version="0.2.0",
)

_TTL_SECONDS = max(60, config.CACHE_TTL_HOURS * 3600)
_ARTIFACT_CACHE: dict[str, dict[str, Any]] = {}
_ARTIFACT_LOADED_AT: dict[str, float] = {}
_DATASET_CACHE: dict[str, pd.DataFrame] = {}
_DATASET_MTIME: dict[str, float] = {}
_PIPELINE_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #
def supported_tickers() -> list[str]:
    return [ticker.upper() for ticker in config.DEFAULT_TICKERS]


def _normalise_ticker(ticker: str) -> str:
    cleaned = (ticker or "").strip().upper()
    if cleaned not in supported_tickers():
        raise HTTPException(
            status_code=404,
            detail=f"Unsupported ticker '{cleaned or ticker}'. Available: {', '.join(supported_tickers())}.",
        )
    return cleaned


def _artifact_path(ticker: str) -> Path:
    return config.MODELS_DIR / f"{ticker}_artifacts.joblib"


def _dataset_path(ticker: str) -> Path:
    return config.CACHE_DIR / f"{ticker}_dataset.csv"


def _run_pipeline(ticker: str, refresh: bool) -> None:
    """Serialize pipeline runs so two requests never train the same ticker twice."""
    with _PIPELINE_LOCK:
        try:
            models.run_ticker(ticker, refresh=refresh)
        except Exception as exc:  # surfaced as HTTP 500/503
            LOG.exception("%s: pipeline run failed.", ticker)
            raise HTTPException(
                status_code=500,
                detail=f"Pipeline run for {ticker} failed: {exc}",
            ) from exc


def load_artifact(ticker: str, refresh: bool = False) -> dict[str, Any]:
    path = _artifact_path(ticker)

    if refresh:
        LOG.info("%s: refresh=true - rebuilding data, features and models.", ticker)
        _run_pipeline(ticker, refresh=True)
        _ARTIFACT_CACHE.pop(ticker, None)
        _DATASET_CACHE.pop(ticker, None)

    if not path.exists():
        LOG.info("%s: artifact missing - training from existing cache.", ticker)
        _run_pipeline(ticker, refresh=False)

    if not path.exists():
        raise HTTPException(status_code=503, detail=f"No trained artifact for {ticker}.")

    mtime = path.stat().st_mtime
    cached = _ARTIFACT_CACHE.get(ticker)
    loaded_at = _ARTIFACT_LOADED_AT.get(ticker, 0.0)
    if (
        cached is not None
        and not refresh
        and cached.get("_mtime") == mtime
        and (time.time() - loaded_at) < _TTL_SECONDS
    ):
        return cached

    artifact = joblib.load(path)
    artifact["_mtime"] = mtime
    _ARTIFACT_CACHE[ticker] = artifact
    _ARTIFACT_LOADED_AT[ticker] = time.time()
    return artifact


def load_dataset(ticker: str) -> pd.DataFrame:
    path = _dataset_path(ticker)
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"Dataset for {ticker} is missing. Run with refresh=true.")

    mtime = path.stat().st_mtime
    cached = _DATASET_CACHE.get(ticker)
    if cached is not None and _DATASET_MTIME.get(ticker) == mtime:
        return cached

    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = pd.DatetimeIndex(frame.index).normalize()
    frame["is_warmup"] = frame["is_warmup"].astype(str).str.lower().isin(["true", "1", "1.0"])
    _DATASET_CACHE[ticker] = frame
    _DATASET_MTIME[ticker] = mtime
    return frame


# --------------------------------------------------------------------------- #
# Serialization helpers
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(numeric) or math.isinf(numeric) else numeric


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tickers": supported_tickers(),
        "artifacts": {ticker: _artifact_path(ticker).exists() for ticker in supported_tickers()},
        "cache_ttl_hours": config.CACHE_TTL_HOURS,
    }


@app.get("/api/analyze")
def analyze(
    ticker: str = Query(..., description="AAPL or TSLA"),
    refresh: bool = Query(False, description="Re-run the full data + FinBERT + training pipeline."),
) -> dict[str, Any]:
    symbol = _normalise_ticker(ticker)
    artifact = load_artifact(symbol, refresh=refresh)
    dataset = load_dataset(symbol)

    latest = artifact.get("latest", {})
    evaluation = dataset[~dataset["is_warmup"]]
    history = {
        row["date"]: row
        for row in artifact.get("cv", {}).get("history", [])
        if isinstance(row, dict) and "date" in row
    }

    current_date = latest.get("date")
    time_series: list[dict[str, Any]] = []
    for day, row in evaluation.iterrows():
        key = day.date().isoformat()
        projection = history.get(key, {})
        signal = projection.get("signal")
        p_fusion = projection.get("p_fusion")
        is_current = key == current_date
        if is_current:
            signal = latest.get("signal")
            p_fusion = latest.get("p_fusion")
        time_series.append(
            {
                "date": key,
                "close": _number(row.get("Close")),
                "sentiment_score": _number(row.get("sentiment_score")),
                "sentiment_raw": _number(row.get("sentiment_raw")),
                "headline_volume": _number(row.get("headline_volume")),
                "fundamental_score": _number(row.get("fundamental_score")),
                "p_fusion": _number(p_fusion),
                "signal": signal if signal in ("BUY", "SELL") else None,
                "is_current": is_current,
            }
        )

    scores = latest.get("scores", {})
    meta = _read_json(config.CACHE_DIR / f"{symbol}_meta.json")
    features_meta = _read_json(config.CACHE_DIR / f"{symbol}_features_meta.json")
    return {
        "ticker": symbol,
        "current_price": _number(latest.get("current_price")),
        "as_of": current_date,
        "last_updated": artifact.get("generated_at"),
        "window_start": artifact.get("window", {}).get("eval_start"),
        "window_end": artifact.get("window", {}).get("eval_end"),
        "final_signal": latest.get("signal", "HOLD"),
        "confidence": _number(latest.get("p_fusion")),
        "fusion": artifact.get("fusion", {}),
        "probabilities": {
            "p_sent": _number(latest.get("p_sent")),
            "p_fund": _number(latest.get("p_fund")),
            "p_fusion": _number(latest.get("p_fusion")),
        },
        "scores": {
            "sentiment_score": _number(scores.get("sentiment_score")),
            "fundamental_score": _number(scores.get("fundamental_score")),
            "raw_sentiment": _number(scores.get("raw_sentiment")),
            "weights": scores.get("weights", artifact.get("weights")),
        },
        "fundamentals_table": latest.get("fundamentals_table", {}),
        "data_sources": {
            "news": meta.get("news_sources", {}),
            "fundamentals": meta.get("fundamentals_source"),
            "scorer": features_meta.get("scorer"),
            "sampling": features_meta.get("news", {}),
        },
        "time_series": time_series,
        "recent_headlines": latest.get("recent_headlines", []),
    }


@app.get("/api/evaluation")
def evaluation(
    ticker: str = Query(..., description="AAPL or TSLA"),
    refresh: bool = Query(False, description="Re-run the full data + FinBERT + training pipeline."),
) -> dict[str, Any]:
    symbol = _normalise_ticker(ticker)
    artifact = load_artifact(symbol, refresh=refresh)

    holdout = artifact.get("holdout", {})
    cv_block = artifact.get("cv", {})
    model_cv = {key: cv_block.get(key, {}) for key in models.MODEL_KEYS}
    fusion_cv = model_cv.get("model_3_fusion", {})

    return {
        "ticker": symbol,
        "generated_at": artifact.get("generated_at"),
        "window": artifact.get("window", {}),
        "weights": artifact.get("weights", {}),
        "weight_source": artifact.get("weight_source"),
        "fusion_mode": artifact.get("fusion_mode"),
        "fusion": artifact.get("fusion", {}),
        "fusion_variants": artifact.get("fusion_variants", {}),
        "label_balance": artifact.get("label_balance", {}),
        "split": holdout.get("split", {}),
        "models": holdout.get("models", {}),
        "holdout": {
            "split": holdout.get("split", {}),
            "models": holdout.get("models", {}),
        },
        "cv": {
            "n_splits": cv_block.get("n_splits"),
            "folds_completed": cv_block.get("folds_completed"),
            "models": model_cv,
            "variants": {
                "weighted": cv_block.get("weighted", {}),
                "skill_gated": cv_block.get("skill_gated", {}),
            },
            "folds": cv_block.get("folds", []),
            # Convenience aliases for the Model 3 (fusion) stream.
            "cv_accuracy_mean": _number(fusion_cv.get("cv_accuracy_mean")),
            "cv_accuracy_std": _number(fusion_cv.get("cv_accuracy_std")),
            "cv_f1_mean": _number(fusion_cv.get("cv_f1_mean")),
            "cv_f1_std": _number(fusion_cv.get("cv_f1_std")),
        },
        "backtest": holdout.get("backtest", {}),
        "test_predictions": holdout.get("test_predictions", []),
        "feature_importance": holdout.get("feature_importance", {}),
        "features": artifact.get("features", {}),
    }


# --------------------------------------------------------------------------- #
# Static dashboard
# --------------------------------------------------------------------------- #
_STATIC_DIR = config.STATIC_DIR
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/")
def dashboard():
    index = _STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return JSONResponse(
        {
            "message": "API is running, but the dashboard (static/index.html) is not built yet.",
            "docs": "/docs",
            "analyze": "/api/analyze?ticker=AAPL",
            "evaluation": "/api/evaluation?ticker=AAPL",
        }
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    icon = _STATIC_DIR / "favicon.ico"
    if icon.exists():
        return FileResponse(icon)
    return JSONResponse(status_code=204, content={})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
