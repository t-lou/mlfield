import logging
import os
import re
from datetime import datetime

# Create logger
logger = logging.getLogger()


def configure_logger(
    logger_name: str,
    level: str = "INFO",
    log_dir: str | os.PathLike[str] = "logs",
) -> logging.Logger:
    """Configure a logger with both console and file handlers."""
    # Convert level string to logging constant
    log_level = getattr(logging, level.upper(), logging.INFO)

    # Create logs directory if missing
    os.makedirs(log_dir, exist_ok=True)

    # Configure logger
    logger.name = logger_name
    logger.setLevel(log_level)
    logger.propagate = False  # Avoid duplicate logs

    # Build log file path
    start_time = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    file_stem = re.sub(r"[^\w.-]+", "_", logger_name)
    log_file = os.path.join(log_dir, f"{file_stem}_{start_time}.log")

    # Formatter
    formatter = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(log_level)
    ch.setFormatter(formatter)

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(log_level)
    fh.setFormatter(formatter)

    # Replace handlers from previous calls without disturbing handlers owned by callers.
    for handler in logger.handlers[:]:
        if getattr(handler, "_mlfield_configured", False):
            logger.removeHandler(handler)
            handler.close()

    ch._mlfield_configured = True
    fh._mlfield_configured = True
    logger.addHandler(ch)
    logger.addHandler(fh)

    return logger
