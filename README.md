A project for comparing next-day stock direction models that use financial news sentiment, company fundamentals, or both. The project currently includes prepared data and model artifacts for Apple (AAPL) and Tesla (TSLA).

## Data coverage

The included datasets and saved model artifacts end on **October 28, 2026**. The evaluation window is May 1 through October 28, 2026, with earlier market data retained for indicator warm-up. The project is set up to run from these saved files; avoid the `--refresh` option or API `refresh=true` if you want to keep using this cutoff.

## What it does

- Collects daily price and volume history, quarterly fundamentals, and company news.
- Scores news headlines with `ProsusAI/finbert` and aligns after-hours and non-trading-day headlines to the next trading day.
- Builds three next-day direction models: sentiment-only, fundamentals-only, and a probability-fusion model.
- Reports chronological holdout metrics, walk-forward cross-validation, confusion matrices, and a strategy-versus-buy-and-hold backtest.
- Serves an interactive dashboard and JSON API with FastAPI.

The project is for educational research. Its model signals and backtests are not investment advice or a guarantee of future performance.

## Requirements

- Windows on ARM64
- Python 3.13 ARM64
- Internet access for installing packages and, on the first FinBERT run, downloading the model

The requirements file includes the PyTorch CPU wheel index needed for native Python 3.13 ARM64 wheels.

## Setup

Open PowerShell in the project folder and create a virtual environment:

```powershell
py -3.13-arm64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the `py` launcher does not recognize the ARM64 installation, use the full path to your Python 3.13 executable to create the environment instead.

Finnhub and NewsAPI keys are optional. Copy `.env.example` to `.env` and add keys if you want to collect news from those services. Prepared data and model artifacts are already included, so keys are not needed to launch the dashboard.

## Run the dashboard

Start the app using the saved artifacts:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser. Stop the server with **Ctrl+C**.

The app uses `models/AAPL_artifacts.joblib`, `models/TSLA_artifacts.joblib`, and their matching datasets in `data/cache/`. No collection or model training is needed for the normal dashboard run.

## API

| Endpoint | Description |
| --- | --- |
| `/api/health` | Server status and available model artifacts |
| `/api/analyze?ticker=AAPL` | Signal, scores, fundamentals, time series, and recent headlines |
| `/api/analyze?ticker=TSLA` | Tesla analysis payload |
| `/api/evaluation?ticker=AAPL` | Holdout, cross-validation, confusion matrix, and backtest results |
| `/api/evaluation?ticker=TSLA` | Tesla evaluation results |

Analysis and evaluation endpoints also accept `refresh=true` to rebuild the pipeline. That option can retrieve newer data and change the saved files, so leave it off to preserve the October 28 cutoff.

## Rebuild or retrain from saved data

To train models from the existing feature datasets without refreshing market data, run:

```powershell
.\.venv\Scripts\python.exe -m pipeline.models --tickers AAPL TSLA
```

This rewrites the model artifacts and metrics under `models/`. To rebuild features from cached input files, use:

```powershell
.\.venv\Scripts\python.exe -m pipeline.features --tickers AAPL TSLA --no-auto-build
```

The feature command reuses cached market and news files. Do not pass `--refresh` when keeping the current dataset cutoff matters.

## Project structure

```text
.
├── app.py                         # FastAPI application and API routes
├── data/
│   └── cache/                     # Prepared data, scores, and frozen snapshots
├── models/                        # Trained model artifacts and evaluation metrics
├── pipeline/
│   ├── config.py                  # Shared paths and settings
│   ├── data_loader.py             # Prices, fundamentals, and news collection
│   ├── features.py                # FinBERT scoring and feature construction
│   └── models.py                  # Training, evaluation, and backtesting
├── scripts/
│   └── score_healine.py           # Headline scoring utility
├── static/
│   ├── app.css                    # Dashboard styling
│   ├── app.js                     # Dashboard behavior
│   └── index.html                 # Dashboard page
├── .env.example                   # Optional API keys and settings
└── requirements.txt              # Python dependencies
```

## Data and model notes

- Supported tickers: `AAPL` and `TSLA`.
- News sources: Finnhub and NewsAPI when configured, with Yahoo Finance and cached fallback handling in the data pipeline.
- Headline timestamps use US Eastern time; items published after 4:00 p.m. or on non-trading days are assigned to a later trading day.
- Model evaluation uses chronological splits and walk-forward validation to respect time order.
- The current data files and frozen snapshots are stored under `data/cache/`; model artifacts and metric summaries are stored under `models/`.
