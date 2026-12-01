"""arXiv identifier helpers.

arXiv IDs carry an optional version suffix: ``2401.00001v2``, or for old-style IDs
``cs/0112017v1``. A paper is identified by the ID without the suffix; the suffix
names one revision of it. Only a trailing ``v<digits>`` is a version, so IDs that
contain a ``v`` elsewhere (``solv-int/9901001v1``) are handled correctly.
"""

import re
from typing import Optional, Tuple

_VERSION_SUFFIX = re.compile(r"v(\d+)$")


def split_version(arxiv_id: str) -> Tuple[str, Optional[int]]:
    """``"2401.00001v2"`` -> ``("2401.00001", 2)``; ``"2401.00001"`` -> ``("2401.00001", None)``."""
    match = _VERSION_SUFFIX.search(arxiv_id)
    if not match:
        return arxiv_id, None
    return arxiv_id[: match.start()], int(match.group(1))


def strip_version(arxiv_id: str) -> str:
    """The paper's ID without a version suffix."""
    return split_version(arxiv_id)[0]


def pdf_url(arxiv_id: str) -> str:
    """Canonical URL of the latest PDF for a paper."""
    return f"https://arxiv.org/pdf/{strip_version(arxiv_id)}.pdf"
