"""Console logging helpers aligned with the reference application's conventions."""

import logging


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("agile_scrum_assistant")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(handler)
    return logger
