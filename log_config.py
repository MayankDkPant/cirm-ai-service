import json
import logging
import os
import sys
from datetime import datetime, timezone


class _JSONFormatter(logging.Formatter):
    """
    Emits each log record as a single-line JSON object to stdout.

    When record.msg is a dict, its keys are merged directly into the root of
    the JSON object — this lets callers write structured payloads with no
    extra wrapping. When record.msg is a plain string, it is stored under
    the "message" key.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry: dict = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
        }
        if isinstance(record.msg, dict):
            entry.update(record.msg)
        else:
            entry["message"] = record.getMessage()
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging() -> None:
    """
    Wire the root logger to emit structured JSON to stdout.

    Controlled by the LOG_LEVEL environment variable (default: INFO).
    Call once at application startup, before the first logger is used.
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JSONFormatter())

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [handler]

    # Suppress chatty third-party loggers that add noise without value
    for noisy in ("uvicorn.access", "httpx", "requests.packages.urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
