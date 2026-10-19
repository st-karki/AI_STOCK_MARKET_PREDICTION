"""Phase 1.2 - multi-modal fusion, walk-forward evaluation & backtest.

Trains and compares three models on the *exact same* dataset for each ticker:

* **Model 1 - Sentiment baseline:** FinBERT features + Random Forest.
* **Model 2 - Fundamental baseline:** quarterly ratios & technical indicators +
  Random Forest (following Huang et al., 2022).
* **Model 3 - Our approach:** weighted soft-voting fusion of the two
  probability streams.

Both baselines use identical Random Forest hyper-parameters
(``config.RF_PARAMS``) so the comparison isolates the value of multi-modal
fusion. Every scaler/imputer is fit strictly on training rows; the holdout is
chronological (70/30, ``shuffle=False``) and the robustness check uses
``TimeSeriesSplit(n_splits=5)``.

Outputs
-------
* ``models/{ticker}_artifacts.joblib`` - fitted pipelines (scalers included),
  metrics, confusion matrices, backtest curves and the live signal payload.
* ``models/{ticker}_metrics.json``     - JSON-only summary for quick inspection.

Run as a module::

    python -m pipeline.models
    python -m pipeline.models --tickers AAPL TSLA --tune-weights
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import config, data_loader, features
else:
    from pipeline import config, data_loader, features

LOG = logging.getLogger("pipeline.models")

MODEL_KEYS = ("model_1_sentiment", "model_2_fundamental", "model_3_fusion")


# --------------------------------------------------------------------------- #
# Model plumbing
# --------------------------------------------------------------------------- #
def make_pipeline() -> Pipeline:
    """Impute -> standardise -> Random Forest.

    The imputer and scaler live inside the pipeline so they are re-fit from
    scratch on every training split (holdout, each CV fold, final model).
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(**config.RF_PARAMS)),
        ]
    )


def positive_proba(pipeline: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """P(UP) regardless of how sklearn ordered the classes in a tiny fold."""
    probabilities = pipeline.predict_proba(frame)
    classes = list(pipeline.named_steps["rf"].classes_)
    if 1 in classes:
        return probabilities[:, classes.index(1)]
    return np.zeros(len(frame), dtype=float)


def fuse_probabilities(p_sent: np.ndarray, p_fund: np.ndarray, w_sent: float) -> np.ndarray:
    w_sent = float(min(1.0, max(0.0, w_sent)))
    return w_sent * np.asarray(p_sent, dtype=float) + (1.0 - w_sent) * np.asarray(p_fund, dtype=float)


def signals_from_probabilities(probabilities: np.ndarray) -> list[str]:
    return [features.probability_to_signal(float(value)) for value in probabilities]


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    try:
        auc = float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else math.nan
    except ValueError:
        auc = math.nan
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "auc": auc,
        "confusion_matrix": matrix.astype(int).tolist(),  # [[TN, FP], [FN, TP]]
        "support": int(len(y_true)),
        "predicted_up": int(predictions.sum()),
    }


def _feature_frame(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        LOG.warning("Missing feature columns %s - filling with NaN (imputed in-pipeline).", missing)
    data = pd.DataFrame(index=frame.index)
    for column in columns:
        if column in frame.columns:
            data[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            data[column] = np.nan
    return data.replace([np.inf, -np.inf], np.nan)


def _fit_pair(
    train: pd.DataFrame,
    y_train: np.ndarray,
    sent_features: Sequence[str] = config.SENTIMENT_FEATURES,
    fund_features: Sequence[str] = config.FUNDAMENTAL_FEATURES,
) -> tuple[Pipeline, Pipeline]:
    sentiment_model = make_pipeline()
    fundamental_model = make_pipeline()
    sentiment_model.fit(_feature_frame(train, sent_features), y_train)
    fundamental_model.fit(_feature_frame(train, fund_features), y_train)
    return sentiment_model, fundamental_model


def _predict_pair(
    sentiment_model: Pipeline,
    fundamental_model: Pipeline,
    frame: pd.DataFrame,
    sent_features: Sequence[str] = config.SENTIMENT_FEATURES,
    fund_features: Sequence[str] = config.FUNDAMENTAL_FEATURES,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        positive_proba(sentiment_model, _feature_frame(frame, sent_features)),
        positive_proba(fundamental_model, _feature_frame(frame, fund_features)),
    )


# --------------------------------------------------------------------------- #
# Fusion strategies
# --------------------------------------------------------------------------- #
@dataclass
class FusionConfig:
    """Frozen fusion recipe: weights + OOF skill diagnostics (no test leakage)."""

    mode: str
    w_sent: float
    w_fund: float
    oof_auc_sent: float | None = None
    oof_auc_fund: float | None = None
    oof_rows: int = 0
    skill_threshold: float | None = None
    decision: str = "fixed weighted soft-voting"

    def combine(self, p_sent: np.ndarray, p_fund: np.ndarray) -> np.ndarray:
        return fuse_probabilities(p_sent, p_fund, self.w_sent)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "w_sent": float(self.w_sent),
            "w_fund": float(self.w_fund),
            "oof_auc_sent": None if self.oof_auc_sent is None else float(self.oof_auc_sent),
            "oof_auc_fund": None if self.oof_auc_fund is None else float(self.oof_auc_fund),
            "oof_rows": int(self.oof_rows),
            "skill_threshold": None if self.skill_threshold is None else float(self.skill_threshold),
            "decision": self.decision,
        }


def fit_skill_gated_fusion(train: pd.DataFrame, n_splits: int = 4) -> FusionConfig:
    """Derive frozen fusion weights from walk-forward predictions *inside* train.

    A stream must clear ``config.FUSION_SKILL_AUC`` (default 0.55) out-of-fold
    before it may override the 50/50 prior: if exactly one stream clears, it is
    used alone; if both clear, weights follow each stream's edge; if neither
    clears, we keep 50/50 rather than chase noise. This both removes an
    anti-predictive stream and stops near-0.5 AUCs from flipping weights.
    """
    y = train["target_up"].astype(int).to_numpy()
    p_sent_oof: list[float] = []
    p_fund_oof: list[float] = []
    y_oof: list[int] = []

    splits = max(2, min(int(n_splits), max(2, len(train) // 15)))
    for train_index, valid_index in TimeSeriesSplit(n_splits=splits).split(train):
        if len(np.unique(y[train_index])) < 2 or len(valid_index) < 2:
            continue
        sentiment_model, fundamental_model = _fit_pair(train.iloc[train_index], y[train_index])
        p_sent, p_fund = _predict_pair(sentiment_model, fundamental_model, train.iloc[valid_index])
        p_sent_oof.extend(p_sent)
        p_fund_oof.extend(p_fund)
        y_oof.extend(y[valid_index].tolist())

    if len(y_oof) < config.FUSION_MIN_OOF_ROWS or len(np.unique(y_oof)) < 2:
        LOG.warning(
            "Only %d OOF rows (need >= %d) - keeping 0.5 / 0.5.",
            len(y_oof),
            config.FUSION_MIN_OOF_ROWS,
        )
        return FusionConfig(
            "weighted",
            0.5,
            0.5,
            oof_rows=len(y_oof),
            skill_threshold=config.FUSION_SKILL_AUC,
            decision="insufficient OOF data - keeping 50/50",
        )

    p_sent_array = np.asarray(p_sent_oof, dtype=float)
    p_fund_array = np.asarray(p_fund_oof, dtype=float)
    y_array = np.asarray(y_oof, dtype=int)
    auc_sent = float(roc_auc_score(y_array, p_sent_array))
    auc_fund = float(roc_auc_score(y_array, p_fund_array))

    threshold = float(config.FUSION_SKILL_AUC)
    sent_passes = auc_sent >= threshold
    fund_passes = auc_fund >= threshold

    if sent_passes and fund_passes:
        edge_sent = max(0.0, auc_sent - 0.5)
        edge_fund = max(0.0, auc_fund - 0.5)
        total = edge_sent + edge_fund
        w_sent, w_fund = edge_sent / total, edge_fund / total
        decision = "both clear the skill gate - weighting by edge"
    elif sent_passes:
        w_sent, w_fund = 1.0, 0.0
        decision = "sentiment only (fundamental below skill gate)"
    elif fund_passes:
        w_sent, w_fund = 0.0, 1.0
        decision = "fundamental only (sentiment below skill gate)"
    else:
        w_sent, w_fund = 0.5, 0.5
        decision = "neither clears the skill gate - keeping 50/50"

    LOG.info(
        "OOF skill: sent AUC %.3f | fund AUC %.3f (n=%d, gate %.2f) -> "
        "w_sent=%.2f w_fund=%.2f [%s].",
        auc_sent,
        auc_fund,
        len(y_array),
        threshold,
        w_sent,
        w_fund,
        decision,
    )
    return FusionConfig(
        mode="skill_gated",
        w_sent=float(w_sent),
        w_fund=float(w_fund),
        oof_auc_sent=auc_sent,
        oof_auc_fund=auc_fund,
        oof_rows=int(len(y_array)),
        skill_threshold=threshold,
        decision=decision,
    )


def build_fusion(mode: str, train: pd.DataFrame, w_sent: float) -> FusionConfig:
    normalised = (mode or "weighted").strip().lower()
    if normalised in ("skill_gated", "gated", "skill-gated"):
        return fit_skill_gated_fusion(train)
    return FusionConfig(
        mode="weighted",
        w_sent=float(w_sent),
        w_fund=float(round(1.0 - w_sent, 4)),
        decision="fixed weighted soft-voting",
    )


# --------------------------------------------------------------------------- #
# Fusion weight tuning (validation only, then frozen)
# --------------------------------------------------------------------------- #
def tune_fusion_weight(train: pd.DataFrame, validation_fraction: float = 0.30) -> tuple[float, float]:
    """Pick the sentiment weight on the tail of the *training* split only."""
    n = len(train)
    cut = max(5, int(round(n * (1.0 - validation_fraction))))
    if cut >= n or n - cut < 20:
        LOG.warning(
            "Only %d rows available for weight validation (need >= 20) - keeping 0.5 / 0.5.",
            max(0, n - cut),
        )
        return 0.5, math.nan

    fit_part, validation = train.iloc[:cut], train.iloc[cut:]
    y_fit = fit_part["target_up"].astype(int).to_numpy()
    y_validation = validation["target_up"].astype(int).to_numpy()
    if len(np.unique(y_fit)) < 2:
        return 0.5, math.nan

    sentiment_model, fundamental_model = _fit_pair(fit_part, y_fit)
    p_sent, p_fund = _predict_pair(sentiment_model, fundamental_model, validation)

    # Keep both modalities materially represented: w_sent in [0.1, 0.9].
    best_weight, best_accuracy = 0.5, -1.0
    for weight in np.round(np.arange(0.10, 0.9001, 0.05), 2):
        fused = fuse_probabilities(p_sent, p_fund, float(weight))
        accuracy = accuracy_score(y_validation, (fused >= 0.5).astype(int))
        if accuracy > best_accuracy + 1e-12 or (
            abs(accuracy - best_accuracy) <= 1e-12 and abs(weight - 0.5) < abs(best_weight - 0.5)
        ):
            best_accuracy, best_weight = float(accuracy), float(weight)

    LOG.info(
        "Fusion weight tuned on %d validation rows: w_sent=%.2f (val accuracy %.3f).",
        len(validation),
        best_weight,
        best_accuracy,
    )
    return best_weight, best_accuracy


# --------------------------------------------------------------------------- #
# Holdout + backtest
# --------------------------------------------------------------------------- #
def run_holdout(
    frame: pd.DataFrame,
    w_sent: float,
    test_size: float = config.TEST_SIZE,
    fusion_mode: str = "weighted",
) -> dict[str, Any]:
    n = len(frame)
    split = int(round(n * (1.0 - test_size)))
    if split < 20 or n - split < 5:
        raise ValueError(f"Not enough labelled rows for a 70/30 holdout (n={n}).")

    train, test = frame.iloc[:split], frame.iloc[split:]
    y_train = train["target_up"].astype(int).to_numpy()
    y_test = test["target_up"].astype(int).to_numpy()

    sentiment_model, fundamental_model = _fit_pair(train, y_train)
    p_sent, p_fund = _predict_pair(sentiment_model, fundamental_model, test)

    # Both fusion variants are scored on exactly the same test rows so the
    # comparison is apples-to-apples. Only ``fusion_config`` drives Model 3.
    weighted = FusionConfig(
        mode="weighted",
        w_sent=float(w_sent),
        w_fund=float(round(1.0 - w_sent, 4)),
        decision="fixed weighted soft-voting",
    )
    gated = fit_skill_gated_fusion(train)
    p_weighted = weighted.combine(p_sent, p_fund)
    p_gated = gated.combine(p_sent, p_fund)
    fusion_config = gated if (fusion_mode or "").lower() in ("skill_gated", "gated", "skill-gated") else weighted
    p_fusion = fusion_config.combine(p_sent, p_fund)

    metrics = {
        "model_1_sentiment": classification_metrics(y_test, p_sent),
        "model_2_fundamental": classification_metrics(y_test, p_fund),
        "model_3_fusion": classification_metrics(y_test, p_fusion),
    }
    fusion_variants = {
        "weighted": {"weights": weighted.to_dict(), **classification_metrics(y_test, p_weighted)},
        "skill_gated": {"weights": gated.to_dict(), **classification_metrics(y_test, p_gated)},
    }

    signals = signals_from_probabilities(p_fusion)
    backtest = build_backtest(test, p_fusion, signals)

    predictions = []
    for position, date in enumerate(test.index):
        predictions.append(
            {
                "date": date.date().isoformat(),
                "close": float(test["Close"].iloc[position]),
                "next_return": float(test["next_return"].iloc[position]),
                "p_sent": float(p_sent[position]),
                "p_fund": float(p_fund[position]),
                "p_fusion": float(p_fusion[position]),
                "p_weighted": float(p_weighted[position]),
                "p_skill_gated": float(p_gated[position]),
                "signal": signals[position],
                "target_up": int(y_test[position]),
            }
        )

    return {
        "split": {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_start": train.index.min().date().isoformat(),
            "train_end": train.index.max().date().isoformat(),
            "test_start": test.index.min().date().isoformat(),
            "test_end": test.index.max().date().isoformat(),
            "test_size": float(test_size),
        },
        "fusion": fusion_config.to_dict(),
        "fusion_variants": fusion_variants,
        "models": metrics,
        "test_predictions": predictions,
        "backtest": backtest,
        "feature_importance": {
            "model_1_sentiment": feature_importance(sentiment_model, config.SENTIMENT_FEATURES),
            "model_2_fundamental": feature_importance(fundamental_model, config.FUNDAMENTAL_FEATURES),
        },
        "fitted": {"sentiment": sentiment_model, "fundamental": fundamental_model},
    }


def build_backtest(test: pd.DataFrame, p_fusion: np.ndarray, signals: list[str]) -> dict[str, Any]:
    """Long/flat strategy: +1 on BUY, cash on HOLD/SELL, evaluated at t -> t+1."""
    returns = test["next_return"].to_numpy(dtype=float)
    positions = np.array([1.0 if signal == "BUY" else 0.0 for signal in signals])
    strategy_returns = positions * returns

    ai_curve = np.concatenate(([0.0], np.cumprod(1.0 + strategy_returns) - 1.0))
    buy_hold_curve = np.concatenate(([0.0], np.cumprod(1.0 + returns) - 1.0))

    curve_dates = [test.index[0].date().isoformat()]
    if "forward_date" in test.columns:
        curve_dates.extend(pd.to_datetime(test["forward_date"]).dt.date.astype(str).tolist())
    else:  # pragma: no cover - forward_date is written by features.build_dataset
        curve_dates.extend((test.index[1:].tolist() + [test.index[-1]]))

    previous = np.concatenate(([0.0], positions[:-1]))
    entries = int(np.sum((positions == 1.0) & (previous == 0.0)))

    return {
        "dates": curve_dates,
        "ai_equity": [float(value) for value in ai_curve],
        "buy_hold_equity": [float(value) for value in buy_hold_curve],
        "daily_returns": [float(value) for value in strategy_returns],
        "signals": signals,
        "summary": {
            "ai_cumulative_return": float(ai_curve[-1]),
            "buy_hold_cumulative_return": float(buy_hold_curve[-1]),
            "ai_total_return_pct": float(ai_curve[-1] * 100.0),
            "buy_hold_total_return_pct": float(buy_hold_curve[-1] * 100.0),
            "trades": entries,
            "days_in_market": int(positions.sum()),
            "exposure": float(positions.mean()) if len(positions) else 0.0,
        },
    }


def feature_importance(pipeline: Pipeline, names: Sequence[str]) -> dict[str, float]:
    values = pipeline.named_steps["rf"].feature_importances_
    length = min(len(values), len(names))
    pairs = zip(list(names)[:length], (float(value) for value in values[:length]))
    return dict(sorted(pairs, key=lambda item: item[1], reverse=True))


# --------------------------------------------------------------------------- #
# Walk-forward cross-validation
# --------------------------------------------------------------------------- #
def run_walk_forward_cv(
    frame: pd.DataFrame,
    w_sent: float,
    n_splits: int = config.CV_SPLITS,
    fusion_mode: str = "weighted",
) -> dict[str, Any]:
    n = len(frame)
    splits = max(2, min(int(n_splits), n // 12))
    splitter = TimeSeriesSplit(n_splits=splits)
    comparison_keys = ("weighted", "skill_gated")
    collected: dict[str, dict[str, list[float]]] = {
        key: {"accuracy": [], "f1_score": []} for key in MODEL_KEYS
    }
    for key in comparison_keys:
        collected[key] = {"accuracy": [], "f1_score": []}
    folds: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    for fold, (train_index, test_index) in enumerate(splitter.split(frame), start=1):
        train, test = frame.iloc[train_index], frame.iloc[test_index]
        y_train = train["target_up"].astype(int).to_numpy()
        y_test = test["target_up"].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2 or len(y_test) < 2:
            LOG.warning("CV fold %d skipped (single-class or too-small split).", fold)
            continue

        sentiment_model, fundamental_model = _fit_pair(train, y_train)
        p_sent, p_fund = _predict_pair(sentiment_model, fundamental_model, test)

        weighted = FusionConfig(
            mode="weighted",
            w_sent=float(w_sent),
            w_fund=float(round(1.0 - w_sent, 4)),
            decision="fixed weighted soft-voting",
        )
        gated = fit_skill_gated_fusion(train)
        p_weighted = weighted.combine(p_sent, p_fund)
        p_gated = gated.combine(p_sent, p_fund)
        fusion_config = gated if (fusion_mode or "").lower() in ("skill_gated", "gated", "skill-gated") else weighted
        p_fusion = fusion_config.combine(p_sent, p_fund)

        fold_metrics = {
            "model_1_sentiment": classification_metrics(y_test, p_sent),
            "model_2_fundamental": classification_metrics(y_test, p_fund),
            "model_3_fusion": classification_metrics(y_test, p_fusion),
            "weighted": classification_metrics(y_test, p_weighted),
            "skill_gated": classification_metrics(y_test, p_gated),
        }
        for key, values in fold_metrics.items():
            collected[key]["accuracy"].append(values["accuracy"])
            collected[key]["f1_score"].append(values["f1_score"])

        fold_signals = signals_from_probabilities(p_fusion)
        for position, day in enumerate(test.index):
            history.append(
                {
                    "date": day.date().isoformat(),
                    "close": float(test["Close"].iloc[position]),
                    "p_sent": float(p_sent[position]),
                    "p_fund": float(p_fund[position]),
                    "p_fusion": float(p_fusion[position]),
                    "signal": fold_signals[position],
                }
            )

        folds.append(
            {
                "fold": fold,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "test_start": test.index.min().date().isoformat(),
                "test_end": test.index.max().date().isoformat(),
                "fusion": fusion_config.to_dict(),
                "metrics": fold_metrics,
            }
        )

    summary: dict[str, Any] = {"n_splits": splits, "folds_completed": len(folds), "folds": folds}
    summary["history"] = sorted(history, key=lambda row: row["date"])
    for key in (*MODEL_KEYS, *comparison_keys):
        for metric in ("accuracy", "f1_score"):
            values = collected[key][metric]
            summary[key] = summary.get(key, {})
            summary[key][f"cv_{metric}_mean"] = float(np.mean(values)) if values else math.nan
            summary[key][f"cv_{metric}_std"] = float(np.std(values)) if values else math.nan
            summary[key][f"cv_{metric}_folds"] = [float(value) for value in values]
            if metric == "f1_score":
                summary[key]["cv_f1_mean"] = summary[key]["cv_f1_score_mean"]
                summary[key]["cv_f1_std"] = summary[key]["cv_f1_score_std"]
    return summary


# --------------------------------------------------------------------------- #
# Live signal + persistence
# --------------------------------------------------------------------------- #
def build_latest(
    dataset: pd.DataFrame,
    sentiment_model: Pipeline,
    fundamental_model: Pipeline,
    fusion: FusionConfig,
    ticker: str,
) -> dict[str, Any]:
    evaluation = dataset[~dataset["is_warmup"]]
    latest = evaluation.iloc[-1]
    latest_frame = latest.to_frame().T

    p_sent = float(positive_proba(sentiment_model, _feature_frame(latest_frame, config.SENTIMENT_FEATURES))[0])
    p_fund = float(positive_proba(fundamental_model, _feature_frame(latest_frame, config.FUNDAMENTAL_FEATURES))[0])
    p_fusion = float(fusion.combine(np.array([p_sent]), np.array([p_fund]))[0])
    signal = features.probability_to_signal(p_fusion)

    def value(column: str) -> float | None:
        if column not in latest or pd.isna(latest.get(column)):
            return None
        return float(latest[column])

    recent_headlines: list[dict[str, Any]] = []
    scored_path = config.CACHE_DIR / f"{ticker}_scored_headlines.csv"
    if scored_path.exists():
        try:
            scored = pd.read_csv(scored_path)
            scored = scored.dropna(subset=["sentiment_score"]).sort_values("published_utc").tail(10)
            for _, row in scored.iloc[::-1].iterrows():
                recent_headlines.append(
                    {
                        "title": str(row.get("title", "")),
                        "label": str(row.get("label", "")),
                        "confidence": float(row.get("confidence", 0.0)),
                        "published_utc": str(row.get("published_utc", "")),
                        "source": str(row.get("source", "")),
                    }
                )
        except Exception as exc:
            LOG.warning("%s: could not load scored headlines (%s).", ticker, exc)

    return {
        "date": latest.name.date().isoformat(),
        "current_price": value("Close"),
        "p_sent": p_sent,
        "p_fund": p_fund,
        "p_fusion": p_fusion,
        "signal": signal,
        "confidence": p_fusion,
        "fusion": fusion.to_dict(),
        "scores": {
            "sentiment_score": value("sentiment_score"),
            "fundamental_score": value("fundamental_score"),
            "raw_sentiment": value("sentiment_raw"),
            "weights": {"w_sent": fusion.w_sent, "w_fund": fusion.w_fund},
        },
        "fundamentals_table": {
            "pe_ratio": value("pe_ratio"),
            "roe": value("roe"),
            "debt_to_equity": value("debt_to_equity"),
            "profit_margin": value("profit_margin"),
            "rsi_14": value("rsi_14"),
            "sma_20": value("sma_20"),
            "sma_50": value("sma_50"),
        },
        "recent_headlines": recent_headlines,
    }


def evaluate_ticker(
    dataset: pd.DataFrame,
    ticker: str,
    *,
    w_sent: float = config.DEFAULT_SENTIMENT_WEIGHT,
    tune_weights: bool = False,
    test_size: float = config.TEST_SIZE,
    cv_splits: int = config.CV_SPLITS,
    fusion_mode: str = "weighted",
) -> dict[str, Any]:
    ticker = ticker.upper()
    evaluation = dataset[~dataset["is_warmup"]].copy()
    evaluation = evaluation.dropna(subset=["target_up"])
    if len(evaluation) < 40:
        raise ValueError(f"{ticker}: only {len(evaluation)} labelled rows - need at least 40.")

    normalised_mode = (fusion_mode or "weighted").strip().lower()
    if normalised_mode in ("skill_gated", "gated", "skill-gated"):
        normalised_mode = "skill_gated"
    else:
        normalised_mode = "weighted"

    weight_source = "default (0.5 / 0.5)"
    if tune_weights and normalised_mode == "weighted":
        # Tune only inside the chronological training split - never on the
        # holdout rows that produce the reported test metrics.
        split = int(round(len(evaluation) * (1.0 - test_size)))
        tuned, _ = tune_fusion_weight(evaluation.iloc[:split])
        w_sent = tuned
        weight_source = "validation-tuned on the training tail"
    elif tune_weights:
        LOG.info("%s: --tune-weights ignored because fusion mode is skill_gated.", ticker)

    LOG.info(
        "%s: %d labelled rows | fusion=%s | base w_sent=%.2f (%s).",
        ticker,
        len(evaluation),
        normalised_mode,
        w_sent,
        weight_source,
    )

    holdout = run_holdout(evaluation, w_sent, test_size=test_size, fusion_mode=normalised_mode)
    cv = run_walk_forward_cv(evaluation, w_sent, n_splits=cv_splits, fusion_mode=normalised_mode)

    # Deployed models use every labelled row so the *latest* feature row (which
    # has no ground-truth label yet) can produce the current signal. Fusion
    # parameters are learned from OOF predictions inside the labelled set.
    y_all = evaluation["target_up"].astype(int).to_numpy()
    sentiment_model, fundamental_model = _fit_pair(evaluation, y_all)
    deployed_fusion = build_fusion(normalised_mode, evaluation, w_sent)
    latest = build_latest(dataset, sentiment_model, fundamental_model, deployed_fusion, ticker)

    window_start = dataset.index.min()
    window_end = dataset.index.max()
    full_evaluation = dataset[~dataset["is_warmup"]]
    eval_start = full_evaluation.index.min()
    eval_end = full_evaluation.index.max()

    return {
        "ticker": ticker,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fusion_mode": normalised_mode,
        "fusion": deployed_fusion.to_dict(),
        "fusion_variants": {
            "holdout": holdout.get("fusion_variants", {}),
            "cv": {
                "weighted": cv.get("weighted", {}),
                "skill_gated": cv.get("skill_gated", {}),
            },
        },
        "weights": {"w_sent": float(deployed_fusion.w_sent), "w_fund": float(deployed_fusion.w_fund)},
        "weight_source": (
            "skill-gated on out-of-fold training predictions"
            if normalised_mode == "skill_gated"
            else weight_source
        ),
        "models": {"sentiment": sentiment_model, "fundamental": fundamental_model},
        "features": {
            "sentiment": list(config.SENTIMENT_FEATURES),
            "fundamental": list(config.FUNDAMENTAL_FEATURES),
        },
        "window": {
            "warmup_start": window_start.date().isoformat(),
            "eval_start": eval_start.date().isoformat(),
            "eval_end": eval_end.date().isoformat(),
            "rows_total": int(len(dataset)),
            "rows_labelled": int(len(evaluation)),
        },
        "holdout": {key: value for key, value in holdout.items() if key != "fitted"},
        "cv": cv,
        "latest": latest,
        "label_balance": {
            "up": int((y_all == 1).sum()),
            "down": int((y_all == 0).sum()),
            "up_share": float((y_all == 1).mean()),
        },
    }


# --------------------------------------------------------------------------- #
# JSON helpers & reporting
# --------------------------------------------------------------------------- #
def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _fmt(value: Any, spec: str = "{:.1f}", fallback: str = "n/a") -> str:
    if value is None:
        return fallback
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return fallback
    if math.isnan(numeric):
        return fallback
    return spec.format(numeric)


def print_report(artifact: dict[str, Any]) -> None:
    ticker = artifact["ticker"]
    holdout = artifact["holdout"]
    cv = artifact["cv"]
    latest = artifact["latest"]
    backtest = holdout["backtest"]

    print()
    print(f"{ticker} | holdout {holdout['split']['train_rows']} train / {holdout['split']['test_rows']} test "
          f"({holdout['split']['test_start']} -> {holdout['split']['test_end']})")
    print(f"  {'model':<22}{'acc':>7}{'prec':>7}{'rec':>7}{'f1':>7}   confusion [TN FP; FN TP]")
    labels = {
        "model_1_sentiment": "Model 1 Sentiment",
        "model_2_fundamental": "Model 2 Fundamental",
        "model_3_fusion": "Model 3 Fusion",
    }
    for key in MODEL_KEYS:
        metrics = holdout["models"][key]
        matrix = metrics["confusion_matrix"]
        print(
            f"  {labels[key]:<22}{metrics['accuracy']:7.3f}{metrics['precision']:7.3f}"
            f"{metrics['recall']:7.3f}{metrics['f1_score']:7.3f}   "
            f"[[{matrix[0][0]} {matrix[0][1]}]; [{matrix[1][0]} {matrix[1][1]}]]"
        )

    fusion = artifact.get("fusion", {})
    variants = artifact.get("fusion_variants", {}).get("holdout", {})
    print(
        f"  fusion: {fusion.get('mode', 'weighted')} "
        f"w_sent={_fmt(fusion.get('w_sent'), '{:.2f}')} "
        f"w_fund={_fmt(fusion.get('w_fund'), '{:.2f}')} | "
        f"OOF AUC sent {_fmt(fusion.get('oof_auc_sent'), '{:.3f}')} / "
        f"fund {_fmt(fusion.get('oof_auc_fund'), '{:.3f}')} | "
        f"{fusion.get('decision', '')}"
    )
    if "weighted" in variants and "skill_gated" in variants:
        w = variants["weighted"]
        g = variants["skill_gated"]
        print(
            f"  variants: weighted {w['accuracy']:.3f} acc / {w['f1_score']:.3f} f1 "
            f"(AUC {_fmt(w.get('auc'), '{:.3f}')}) | "
            f"skill-gated {g['accuracy']:.3f} acc / {g['f1_score']:.3f} f1 "
            f"(AUC {_fmt(g.get('auc'), '{:.3f}')})"
        )

    cv_fusion = cv["model_3_fusion"]
    cv_sent = cv["model_1_sentiment"]
    cv_fund = cv["model_2_fundamental"]
    print(
        f"  CV {cv['folds_completed']}-fold: "
        f"sent acc {cv_sent['cv_accuracy_mean']:.3f}+/-{cv_sent['cv_accuracy_std']:.3f} | "
        f"fund acc {cv_fund['cv_accuracy_mean']:.3f}+/-{cv_fund['cv_accuracy_std']:.3f} | "
        f"fusion acc {cv_fusion['cv_accuracy_mean']:.3f}+/-{cv_fusion['cv_accuracy_std']:.3f}, "
        f"f1 {cv_fusion['cv_f1_score_mean']:.3f}+/-{cv_fusion['cv_f1_score_std']:.3f}"
    )
    if "weighted" in cv and "skill_gated" in cv:
        print(
            f"  CV variants: weighted {cv['weighted']['cv_accuracy_mean']:.3f} acc, "
            f"skill-gated {cv['skill_gated']['cv_accuracy_mean']:.3f} acc"
        )

    summary = backtest["summary"]
    print(
        f"  backtest: AI {summary['ai_total_return_pct']:+.2f}% vs Buy&Hold "
        f"{summary['buy_hold_total_return_pct']:+.2f}% | trades {summary['trades']} | "
        f"exposure {summary['exposure'] * 100:.0f}%"
    )
    print(
        f"  latest: {latest['date']} close {_fmt(latest['current_price'], '{:.2f}')} | "
        f"P_sent {latest['p_sent']:.3f} P_fund {latest['p_fund']:.3f} "
        f"P_fusion {latest['p_fusion']:.3f} -> {latest['signal']}"
    )
    print(
        f"  scores: sentiment {_fmt(latest['scores']['sentiment_score'])}/100 | "
        f"fundamental {_fmt(latest['scores']['fundamental_score'])}/100 | "
        f"weights {artifact['weights']['w_sent']:.2f}/{artifact['weights']['w_fund']:.2f}"
    )
    top = list(holdout["feature_importance"]["model_2_fundamental"].items())[:3]
    if top:
        print("  top fundamental features: " + ", ".join(f"{name} {value:.3f}" for name, value in top))
    print(f"  artifacts: models/{ticker}_artifacts.joblib")


# --------------------------------------------------------------------------- #
# Orchestration / CLI
# --------------------------------------------------------------------------- #
def run_ticker(
    ticker: str,
    *,
    refresh: bool = False,
    w_sent: float = config.DEFAULT_SENTIMENT_WEIGHT,
    tune_weights: bool = False,
    test_size: float = config.TEST_SIZE,
    cv_splits: int = config.CV_SPLITS,
    fusion_mode: str = "weighted",
) -> dict[str, Any]:
    ticker = ticker.upper()
    dataset_path = config.CACHE_DIR / f"{ticker}_dataset.csv"
    if refresh or not dataset_path.exists():
        LOG.info("%s: building features before training.", ticker)
        dataset, _ = features.build_dataset(ticker, refresh=refresh)
    else:
        dataset = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
        dataset.index = pd.DatetimeIndex(dataset.index).normalize()
        dataset["is_warmup"] = dataset["is_warmup"].astype(str).str.lower().isin(["true", "1", "1.0"])

    artifact = evaluate_ticker(
        dataset,
        ticker,
        w_sent=w_sent,
        tune_weights=tune_weights,
        test_size=test_size,
        cv_splits=cv_splits,
        fusion_mode=fusion_mode,
    )

    artifact_path = config.MODELS_DIR / f"{ticker}_artifacts.joblib"
    joblib.dump(artifact, artifact_path)
    metrics_path = config.MODELS_DIR / f"{ticker}_metrics.json"
    metrics_only = {key: value for key, value in artifact.items() if key != "models"}
    data_loader.write_json(metrics_path, _jsonable(metrics_only))

    print_report(artifact)
    return artifact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.models",
        description="Phase 1.2 - train/evaluate the 3 models and save joblib artifacts.",
    )
    parser.add_argument("--tickers", nargs="+", default=list(config.DEFAULT_TICKERS),
                        help="Tickers to train (default: %(default)s).")
    parser.add_argument("--refresh", action="store_true", help="Rebuild the feature dataset before training.")
    parser.add_argument("--sent-weight", type=float, default=config.DEFAULT_SENTIMENT_WEIGHT,
                        help="Frozen soft-voting weight for the sentiment model (default: 0.5).")
    parser.add_argument("--tune-weights", action="store_true",
                        help="Tune the weighted-fusion weight on the training tail (never on the test split).")
    parser.add_argument("--fusion-mode", choices=["weighted", "skill_gated"], default=config.FUSION_MODE,
                        help="Model 3 fusion: fixed weighted soft-voting or OOF skill-gated weights (default: %(default)s).")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE,
                        help="Chronological holdout fraction (default: 0.30).")
    parser.add_argument("--cv-splits", type=int, default=config.CV_SPLITS,
                        help="TimeSeriesSplit folds (default: 5).")
    parser.add_argument("--log-level", default=None, help="DEBUG | INFO | WARNING.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_loader.configure_logging(args.log_level)

    failures = 0
    for ticker in args.tickers:
        try:
            run_ticker(
                ticker,
                refresh=args.refresh,
                w_sent=args.sent_weight,
                tune_weights=args.tune_weights,
                test_size=args.test_size,
                cv_splits=args.cv_splits,
                fusion_mode=args.fusion_mode,
            )
        except Exception as exc:
            failures += 1
            LOG.error("%s: training failed - %s", ticker.upper(), exc)
            if LOG.isEnabledFor(logging.DEBUG):
                LOG.exception("traceback")

    print()
    if failures:
        print(f"Finished with {failures} failure(s).")
        return 1
    print("Model artifacts ready in models/. Next: FastAPI backend (Phase 2).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
