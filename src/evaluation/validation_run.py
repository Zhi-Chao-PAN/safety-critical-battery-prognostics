"""Keep each reconstruction validation attempt and its status together."""

import logging
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from typing import Literal

logger = logging.getLogger(__name__)

ReportStatus = Literal["SUCCESS", "PARTIAL", "SKIPPED"]


def run_validation(protocol: str, evaluate: Callable[[Path], ReportStatus]) -> None:
    """Write each attempt in a fresh directory and mark its outcome after evaluation."""
    root = Path("robustness_results") / "runs" / protocol
    root.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    directory = Path(mkdtemp(prefix=prefix, dir=root)).resolve()
    running = directory / "RUNNING"
    running.touch(exist_ok=False)
    logger.info("RUNNING %s", directory)

    status = "FAILED"
    try:
        status = evaluate(directory)
    finally:
        running.rename(directory / status)
        logger.info("%s %s", status, directory)
