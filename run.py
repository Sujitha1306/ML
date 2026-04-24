#!/usr/bin/env python3
"""MLOps batch pipeline: rolling-mean signal generation with structured logging and metrics."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure structured logging to both file and stderr.

    Args:
        log_file: Path to the output log file.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def write_metrics(output_path: str, metrics: dict) -> None:
    """Write metrics dictionary to JSON file.

    Args:
        output_path: Destination path for the JSON file.
        metrics: Dictionary of metric key-value pairs.
    """
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)


def write_error_metrics(output_path: str, version: str, error_message: str) -> None:
    """Write error-state metrics JSON and exit non-zero.

    Args:
        output_path: Destination path for the JSON file.
        version: Pipeline version string.
        error_message: Human-readable error description.
    """
    metrics = {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }
    write_metrics(output_path, metrics)


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate the YAML configuration file.

    Args:
        config_path: Path to the YAML config file.
        logger: Logger instance.

    Returns:
        Validated configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required fields are missing or config is invalid.
    """
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if config is None or not isinstance(config, dict):
        raise ValueError(f"Invalid config structure in {config_path}: expected a YAML mapping")

    required_fields = ["seed", "window", "version"]
    missing = [field for field in required_fields if field not in config]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")

    logger.info(
        "Config loaded — seed=%s, window=%s, version=%s",
        config["seed"],
        config["window"],
        config["version"],
    )
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate the input CSV dataset.

    Args:
        input_path: Path to the CSV data file.
        logger: Logger instance.

    Returns:
        Validated pandas DataFrame.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If the file is empty, unreadable, or missing required columns.
    """
    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as exc:
        raise ValueError(f"Invalid/unreadable CSV file '{input_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset is empty: {input_path}")

    if "close" not in df.columns:
        raise ValueError(
            f"Missing 'close' column in dataset. Available columns: {list(df.columns)}"
        )

    logger.info(
        "Dataset loaded — %d rows, columns: %s",
        len(df),
        list(df.columns),
    )
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """Compute the rolling mean of the 'close' column.

    Args:
        df: Input DataFrame with a 'close' column.
        window: Rolling window size.
        logger: Logger instance.

    Returns:
        Series of rolling mean values (with NaN for the first window-1 rows).
    """
    rolling_mean = df["close"].rolling(window=window).mean()
    nan_count = rolling_mean.isna().sum()
    logger.info(
        "Rolling mean computed — window=%d, NaN rows excluded=%d",
        window,
        nan_count,
    )
    return rolling_mean


def generate_signals(
    close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger
) -> pd.Series:
    """Generate binary signals: 1 if close > rolling_mean, else 0.

    Only valid (non-NaN rolling mean) rows are included.

    Args:
        close: Series of close prices.
        rolling_mean: Series of rolling mean values.
        logger: Logger instance.

    Returns:
        Series of binary signal values (NaN rows excluded).
    """
    valid_mask = rolling_mean.notna()
    signals = (close[valid_mask] > rolling_mean[valid_mask]).astype(int)
    signal_rate = round(signals.mean(), 4)
    logger.info(
        "Signal generated — total signals=%d, signal_rate=%.4f",
        len(signals),
        signal_rate,
    )
    return signals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="MLOps batch pipeline: rolling-mean signal generation",
    )
    parser.add_argument("--input", required=True, help="Path to input CSV data file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON file")
    parser.add_argument("--log-file", required=True, help="Path to output log file")
    return parser.parse_args()


def main() -> None:
    """Run the full batch pipeline."""
    start_time = time.time()
    args = parse_args()

    logger = setup_logging(args.log_file)
    logger.info("Job started")

    version = "v1"  # fallback if config cannot be loaded

    try:
        # Step 1 — Load + validate config
        config = load_config(args.config, logger)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        # Set deterministic seed immediately
        np.random.seed(seed)

        # Step 2 — Load + validate dataset
        df = load_dataset(args.input, logger)

        # Step 3 — Rolling mean
        rolling_mean = compute_rolling_mean(df, window, logger)

        # Step 4 — Signal generation
        signals = generate_signals(df["close"], rolling_mean, logger)

        # Step 5 — Metrics + timing
        elapsed_ms = int((time.time() - start_time) * 1000)
        rows_processed = len(signals)
        signal_rate = round(signals.mean(), 4)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": elapsed_ms,
            "seed": seed,
            "status": "success",
        }

        logger.info(
            "Metrics summary — rows_processed=%d, signal_rate=%.4f, latency_ms=%d, seed=%d",
            rows_processed,
            signal_rate,
            elapsed_ms,
            seed,
        )

        write_metrics(args.output, metrics)
        logger.info("Job ended — status=success, latency_ms=%d", elapsed_ms)

    except Exception as exc:
        elapsed_ms = int((time.time() - start_time) * 1000)
        error_message = str(exc)
        logger.error("Pipeline error: %s", error_message, exc_info=True)
        logger.info("Job ended — status=error, latency_ms=%d", elapsed_ms)
        write_error_metrics(args.output, version, error_message)
        sys.exit(1)


if __name__ == "__main__":
    main()
