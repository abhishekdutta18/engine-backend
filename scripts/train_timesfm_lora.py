"""CLI script to ingest OHLCV data (Upstox V3 / yfinance) and LoRA fine-tune TimesFM 2.5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings
from app.data.market_feed import MarketFeedRouter
from app.models.timesfm_finetune import FineTuneConfig, finetune_timesfm_lora
from app.storage import StorageManager

DEFAULT_SYMBOLS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "^NSEI",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune TimesFM 2.5 on equity log-returns")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--lookback-days", type=int, default=1095)
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--horizon-len", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    settings = load_settings()
    storage = StorageManager(settings.db_path)
    router = MarketFeedRouter(upstox_token=settings.upstox_access_token)

    series_list = []
    for sym in args.symbols:
        df, src = router.fetch_daily(sym, lookback_days=args.lookback_days)
        if not df.empty:
            storage.upsert_bars(sym, df, source=src)
            series_list.append(df)
            print(f"Ingested {len(df)} bars for {sym} via {src}")
        else:
            print(f"Skipped {sym}: no bars returned")

    if not series_list:
        raise SystemExit("No market data fetched; aborting fine-tuning")

    cfg = FineTuneConfig(
        context_len=args.context_len,
        horizon_len=args.horizon_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        cpu_threads=settings.cpu_threads,
        output_dir=settings.db_path.parent / "timesfm_lora_adapter",
    )
    result = finetune_timesfm_lora(series_list, cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
