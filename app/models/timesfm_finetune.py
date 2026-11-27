"""Causal LoRA fine-tuning for Google TimesFM 2.5 (200M) on equity log-returns."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class FineTuneConfig:
    """Configuration for TimesFM 2.5 LoRA fine-tuning."""

    model_id: str = "google/timesfm-2.5-200m-transformers"
    context_len: int = 256
    horizon_len: int = 16
    stride: int = 5
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lr: float = 1e-4
    batch_size: int = 8
    epochs: int = 3
    cpu_threads: int = 4
    output_dir: Path = Path("data/timesfm_lora_adapter")


def build_causal_return_windows(
    series_list: list[pd.DataFrame],
    context_len: int = 256,
    horizon_len: int = 16,
    stride: int = 5,
    val_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly chronological train/val sliding windows of log-returns."""
    train_x, train_y = [], []
    val_x, val_y = [], []
    min_len = context_len + horizon_len + 2

    for df in series_list:
        if df.empty or len(df) < min_len:
            continue
        log_rets = np.log(df["close"].astype(float)).diff().dropna().to_numpy(dtype=np.float32)
        if len(log_rets) < context_len + horizon_len:
            continue

        split_idx = int(len(log_rets) * (1.0 - val_fraction))
        train_arr = log_rets[:split_idx]
        val_arr = log_rets[max(0, split_idx - context_len) :]

        for i in range(context_len, len(train_arr) - horizon_len + 1, stride):
            train_x.append(train_arr[i - context_len : i])
            train_y.append(train_arr[i : i + horizon_len])

        for i in range(context_len, len(val_arr) - horizon_len + 1, stride):
            val_x.append(val_arr[i - context_len : i])
            val_y.append(val_arr[i : i + horizon_len])

    if not train_x:
        raise ValueError("No valid training windows could be constructed from supplied series")

    return (
        np.asarray(train_x, dtype=np.float32),
        np.asarray(train_y, dtype=np.float32),
        np.asarray(val_x, dtype=np.float32) if val_x else np.empty((0, context_len), dtype=np.float32),
        np.asarray(val_y, dtype=np.float32) if val_y else np.empty((0, horizon_len), dtype=np.float32),
    )


def finetune_timesfm_lora(series_list: list[pd.DataFrame], cfg: FineTuneConfig | None = None) -> dict[str, Any]:
    """Fine-tune TimesFM 2.5 with LoRA adapters on causal log-return windows."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import TimesFm2_5ModelForPrediction

    cfg = cfg or FineTuneConfig()
    torch.set_num_threads(cfg.cpu_threads)

    train_x, train_y, val_x, val_y = build_causal_return_windows(
        series_list,
        context_len=cfg.context_len,
        horizon_len=cfg.horizon_len,
        stride=cfg.stride,
    )

    base_model = TimesFm2_5ModelForPrediction.from_pretrained(cfg.model_id, torch_dtype=torch.float32)
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules="all-linear",
        lora_dropout=cfg.lora_dropout,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    n_train = len(train_x)
    history: list[dict[str, float]] = []

    for epoch in range(cfg.epochs):
        model.train()
        perm = np.random.permutation(n_train)
        epoch_losses: list[float] = []

        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            past = torch.from_numpy(train_x[idx]).to(device)
            future = torch.from_numpy(train_y[idx]).to(device)

            optimizer.zero_grad()
            out = model(
                past_values=list(past),
                future_values=future,
                forecast_context_len=cfg.context_len,
                truncate_negative=False,
            )
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        val_loss = float("nan")
        if len(val_x) > 0:
            model.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for start in range(0, len(val_x), cfg.batch_size):
                    past = torch.from_numpy(val_x[start : start + cfg.batch_size]).to(device)
                    future = torch.from_numpy(val_y[start : start + cfg.batch_size]).to(device)
                    out = model(
                past_values=list(past),
                future_values=future,
                forecast_context_len=cfg.context_len,
                truncate_negative=False,
            )
                    val_losses.append(float(out.loss.item()))
            val_loss = float(np.mean(val_losses))

        history.append(
            {"epoch": epoch + 1, "train_loss": float(np.mean(epoch_losses)), "val_loss": val_loss}
        )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(cfg.output_dir))
    return {
        "status": "finetuned",
        "adapter_dir": str(cfg.output_dir),
        "n_train_windows": int(n_train),
        "n_val_windows": int(len(val_x)),
        "device": str(device),
        "history": history,
    }
