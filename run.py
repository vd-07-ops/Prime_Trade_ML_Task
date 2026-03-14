"""
MLOps Batch Job – Trading Signal Pipeline
Computes a rolling-mean binary signal on OHLCV close prices.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLOps signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV (OHLCV)")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for log file")
    return parser.parse_args()




def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger




def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping at the top level")

    required = {"seed", "window", "version"}
    missing = required - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    if not isinstance(cfg["seed"], int):
        raise TypeError(f"'seed' must be an integer, got {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError("'version' must be a non-empty string")

    logger.info("Config loaded and validated | seed=%s window=%s version=%s",
                cfg["seed"], cfg["window"], cfg["version"])
    return cfg




def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    original_len = len(df)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    dropped = original_len - len(df)
    if dropped:
        logger.warning("Dropped %d rows with non-numeric 'close' values", dropped)

    if df.empty:
        raise ValueError("No valid rows remain after cleaning 'close' column")

    logger.info("Dataset loaded | rows=%d columns=%s", len(df), list(df.columns))
    return df



def compute_signal(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Computing rolling mean | window=%d", window)
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    valid_mask = df["rolling_mean"].notna()
    excluded = (~valid_mask).sum()
    logger.debug("Rows excluded from signal (warm-up period): %d", excluded)

    df["signal"] = np.nan
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)

    logger.info("Signal generation complete | valid_rows=%d excluded_warmup=%d",
                valid_mask.sum(), excluded)
    return df




def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to %s", output_path)


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_file)

    logger.info("=== MLOps Pipeline START ===")
    logger.info("Input: %s | Config: %s | Output: %s | Log: %s",
                args.input, args.config, args.output, args.log_file)

    start_time = time.perf_counter()

    version = "unknown"
    metrics: dict = {"version": version, "status": "error", "error_message": "Pipeline did not complete"}

    try:
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        metrics["version"] = version

        np.random.seed(cfg["seed"])
        logger.debug("NumPy random seed set to %d", cfg["seed"])

        df = load_dataset(args.input, logger)

        df = compute_signal(df, cfg["window"], logger)

        valid_signals = df["signal"].dropna()
        rows_processed = len(valid_signals)
        signal_rate = float(round(valid_signals.mean(), 4))

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)

        metrics = {
            "version":        cfg["version"],
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     elapsed_ms,
            "seed":           cfg["seed"],
            "status":         "success",
        }

        logger.info(
            "Metrics summary | rows_processed=%d signal_rate=%.4f latency_ms=%d",
            rows_processed, signal_rate, elapsed_ms
        )
        write_metrics(args.output, metrics, logger)

        print(json.dumps(metrics, indent=2))
        logger.info("=== MLOps Pipeline END | status=success ===")
        return 0

    except Exception as exc:  
        logger.exception("Pipeline failed: %s", exc)
        metrics.update({
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
        })
        for key in ("rows_processed", "metric", "value", "latency_ms", "seed"):
            metrics.pop(key, None)
        write_metrics(args.output, metrics, logger)
        print(json.dumps(metrics, indent=2))
        logger.info("=== MLOps Pipeline END | status=error ===")
        return 1


if __name__ == "__main__":
    sys.exit(main())
