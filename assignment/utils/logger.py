import logging
import os
from datetime import datetime


def setup_logging(log_dir="logs", level=logging.INFO):
    """
    Call once, from the entrypoint (main.py), before running the pipeline.
    Every module's logger.info(...) call then goes to both the console and
    a timestamped file under log_dir.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_filepath = os.path.join(log_dir, f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_filepath),
            logging.StreamHandler(),
        ],
    )
    logging.getLogger(__name__).info(f"logging to {log_filepath}")
    return log_filepath
