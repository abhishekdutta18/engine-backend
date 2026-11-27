# Tasks: Heavy Math, Statistical & TimesFM Engine (`engine-backend`)

- [x] Clone `abhishekdutta18/engine-backend` and inspect existing `app/main.py` and `run.py`
- [x] Create `app/config.py`, `app/schemas.py`, `app/storage.py`, `requirements.txt`, and `requirements-timesfm.txt`
- [x] Implement Upstox V3 REST & WebSocket feed (`app/data/upstox_feed.py`) + causal data ingestion & stationary feature pipeline (`app/data/market_feed.py`, `app/data/features.py`)
- [x] Implement stationarity & drift gates (`app/models/stationarity.py`)
- [x] Implement BayesianRidge, GARCH/EWMA volatility, TimesFM adapter, and precision-weighted ensemble (`app/models/`)
- [x] Implement Ledoit-Wolf + SLSQP portfolio optimizer (`app/portfolio/optimizer.py`)
- [x] Implement causal walk-forward backtester (`app/backtest/walk_forward.py`)
- [x] Wire FastAPI endpoints (`/`, `/feed`, `/train`, `/predict`, `/optimize`, `/backtest`, `/health`) in `app/main.py`
- [x] Add unit & integration tests in `tests/` and verify all checks pass

## Authorized Test Modifications: [tests/test_api_endpoints.py: User explicitly requested removing the X-API-Key auth facility from all endpoints and UI]
