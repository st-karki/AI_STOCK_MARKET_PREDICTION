"""Central configuration, paths and shared constants for the pipeline.

Everything tunable lives here so ``data_loader.py``, ``features.py`` and the
upcoming ``models.py`` / FastAPI layer stay in sync.
"""

from __future__ import annotations

import os
from datetime import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = PROJECT_ROOT / "pipeline"
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
SNAPSHOT_DIR = CACHE_DIR / "snapshots"
MODELS_DIR = PROJECT_ROOT / "models"
STATIC_DIR = PROJECT_ROOT / "static"

for _directory in (DATA_DIR, CACHE_DIR, SNAPSHOT_DIR, MODELS_DIR, STATIC_DIR):
    try:
        _directory.mkdir(parents=True, exist_ok=True)
    except OSError:  # pragma: no cover - read-only environments
        pass


# --------------------------------------------------------------------------- #
# .env loading (soft dependency: works even before `python-dotenv` is installed)
# --------------------------------------------------------------------------- #
def _load_env(path: Path) -> None:
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(path, override=False)
        return
    except ImportError:
        pass

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_env(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
# Universe & evaluation window
# --------------------------------------------------------------------------- #
DEFAULT_TICKERS: tuple[str, ...] = tuple(
    ticker.strip().upper()
    for ticker in os.getenv("TICKERS", "AAPL,TSLA").split(",")
    if ticker.strip()
)

COMPANY_NAMES: dict[str, str] = {
    "AAPL": "Apple",
    "TSLA": "Tesla",
}

WINDOW_DAYS = 180               # rolling 6-month evaluation window (calendar days)
WARMUP_TRADING_DAYS = 50        # extra trading days before `start` for SMA-50
MARKET_TZ = "America/New_York"
MARKET_CLOSE = time(16, 0)      # 16:00 ET -> news rolls to the next trading day

# Fiscal quarter end + N days is the first day its numbers may be used.
REPORT_LAG_DAYS = _env_int("REPORT_LAG_DAYS", 45)
CACHE_TTL_HOURS = _env_int("CACHE_TTL_HOURS", 12)

# News APIs cap responses (Finnhub ~250 items/request, NewsAPI 100/page), so a
# single 6-month request silently returns only the last few days for mega-caps.
# Fetching in small date windows restores coverage across the whole window.
FINNHUB_CHUNK_DAYS = _env_int("FINNHUB_CHUNK_DAYS", 3)
NEWSAPI_CHUNK_DAYS = _env_int("NEWSAPI_CHUNK_DAYS", 2)
FINNHUB_REQUEST_INTERVAL = 1.05  # stay under the 60 requests/minute free tier

# FinBERT on CPU is the bottleneck: score a deterministic sample per trading
# day instead of every syndicated duplicate. True daily volume is preserved.
MAX_HEADLINES_PER_DAY = _env_int("MAX_HEADLINES_PER_DAY", 8)

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "").strip()
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "").strip()
FINBERT_MODEL = os.getenv("FINBERT_MODEL", "ProsusAI/finbert").strip() or "ProsusAI/finbert"


# --------------------------------------------------------------------------- #
# Feature schemas (kept identical across baselines for a fair comparison)
# --------------------------------------------------------------------------- #
SENTIMENT_FEATURES = ["sentiment_raw", "sentiment_momentum_3d", "headline_volume"]
FUNDAMENTAL_FEATURES = ["pe_ratio", "roe", "debt_to_equity", "profit_margin", "rsi_14", "sma_ratio"]
ALL_FEATURES = SENTIMENT_FEATURES + FUNDAMENTAL_FEATURES

TARGET_COLUMN = "target_up"

# Soft-voting -> actionable signal thresholds (Phase 1.2 uses these too).
SIGNAL_BUY_THRESHOLD = 0.55
SIGNAL_SELL_THRESHOLD = 0.45
DEFAULT_SENTIMENT_WEIGHT = 0.5
DEFAULT_FUNDAMENTAL_WEIGHT = 0.5

# Identical Random Forest hyper-parameters for Model 1 / Model 2 (baseline fairness).
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 4,
    "min_samples_leaf": 3,
    "random_state": 42,
    "n_jobs": -1,
}
TEST_SIZE = 0.30
CV_SPLITS = 5

# Model 3 fusion: "weighted" = frozen 50/50 average, "skill_gated" = weights
# derived from out-of-fold AUC inside the training split (bad streams -> 0).
FUSION_MODE = os.getenv("FUSION_MODE", "skill_gated").strip().lower()
if FUSION_MODE not in ("weighted", "skill_gated"):
    FUSION_MODE = "skill_gated"

# A stream must clear this OOF AUC before it may override the 50/50 prior.
try:
    FUSION_SKILL_AUC = float(os.getenv("FUSION_SKILL_AUC", "0.55"))
except ValueError:
    FUSION_SKILL_AUC = 0.55

# Below this many out-of-fold rows, keep 50/50 instead of trusting the gate.
FUSION_MIN_OOF_ROWS = _env_int("FUSION_MIN_OOF_ROWS", 40)

# Composite 0-100 Fundamental Health Score weights (must sum to 1.0).
FUNDAMENTAL_SCORE_WEIGHTS = {
    "pe_ratio": 0.20,
    "roe": 0.20,
    "debt_to_equity": 0.15,
    "profit_margin": 0.20,
    "rsi_14": 0.10,
    "sma_ratio": 0.15,
}
