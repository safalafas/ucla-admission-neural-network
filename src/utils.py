"""Shared logging setup."""

import logging
from pathlib import Path


def setup_logging():
    """Write basic application logs to logs/app.log."""
    log_path = Path(__file__).resolve().parents[1] / "logs" / "app.log"
    log_path.parent.mkdir(exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if not any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename) == log_path
        for handler in root_logger.handlers
    ):
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        root_logger.addHandler(handler)
