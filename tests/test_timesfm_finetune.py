"""Tests for causal TimesFM LoRA windowing."""

from __future__ import annotations

from app.models.timesfm_finetune import build_causal_return_windows
from tests.conftest import make_synthetic_ohlcv


def test_build_causal_return_windows_splits_chronologically() -> None:
    df = make_synthetic_ohlcv(n=400, seed=101)
    tr_x, tr_y, va_x, va_y = build_causal_return_windows(
        [df], context_len=128, horizon_len=8, stride=4, val_fraction=0.2
    )
    assert tr_x.ndim == 2 and tr_x.shape[1] == 128
    assert tr_y.ndim == 2 and tr_y.shape[1] == 8
    assert len(tr_x) > 0 and len(va_x) > 0
    assert va_y.shape[1] == 8
