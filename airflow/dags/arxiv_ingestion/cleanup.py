import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Parsed content lives in PostgreSQL; cached PDFs are only needed to re-parse, so
# old ones can go. Partial downloads (*.part) are leftovers from crashed runs.
PDF_MAX_AGE_DAYS = 30
PARTIAL_DOWNLOAD_MAX_AGE_DAYS = 1


def remove_old_files(directory: Path, pattern: str, max_age_days: float, now: float) -> int:
    """Delete files matching ``pattern`` in ``directory`` older than ``max_age_days``."""
    cutoff = now - max_age_days * 86400
    removed = 0
    for path in directory.glob(pattern):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError as e:
            logger.warning(f"Could not remove {path}: {e}")
    return removed


def cleanup_pdf_cache(**context) -> dict:
    """Prune the PDF cache directory configured for the arXiv client."""
    from src.config import get_settings

    cache_dir = Path(get_settings().arxiv.pdf_cache_dir).resolve()
    if not cache_dir.is_dir():
        logger.info(f"PDF cache directory {cache_dir} does not exist; nothing to clean")
        return {"pdfs_removed": 0, "partials_removed": 0}

    now = time.time()
    result = {
        "pdfs_removed": remove_old_files(cache_dir, "*.pdf", PDF_MAX_AGE_DAYS, now),
        "partials_removed": remove_old_files(cache_dir, "*.part", PARTIAL_DOWNLOAD_MAX_AGE_DAYS, now),
    }
    logger.info(f"Cleaned PDF cache {cache_dir}: {result}")
    return result
