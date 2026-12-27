"""Who is asking, and which document groups they may read.

Callers send ``Authorization: Bearer <key>``. Keys are configured as SHA-256 hashes
(``AUTH__API_KEYS``), so the configuration never holds a usable credential. No header
means an anonymous caller, who sees public documents only. A wrong key is rejected
rather than downgraded to anonymous, so a typo cannot look like "no answer found".

Everything downstream takes a ``Principal``. To use SSO instead, replace
``authenticate`` with a function that validates a token and reads its groups claim.

No web framework imports here: the Airflow image uses this module without FastAPI.
"""

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import FrozenSet, Iterable, List, Optional

from src.config import AuthSettings
from src.exceptions import InvalidCredentials

PUBLIC_GROUP = "public"


def readable_groups(groups: Optional[Iterable[str]]) -> List[str]:
    """The groups to filter documents by. Always includes public, and nothing else by
    default, so code that forgets to pass groups shows too little instead of too much."""
    return sorted({PUBLIC_GROUP, *(groups or ())})


@dataclass(frozen=True)
class Principal:
    user: Optional[str] = None  # None: anonymous
    groups: FrozenSet[str] = field(default_factory=frozenset)

    @property
    def readable_groups(self) -> List[str]:
        return readable_groups(self.groups)

    @property
    def session_owner(self) -> str:
        """Namespace for this caller's conversations ("" for anonymous).

        Covers the groups as well as the user: earlier answers may quote documents the
        user could read then, so losing a group also ends the conversation.
        """
        if self.user is None:
            return ""
        return hashlib.sha256("\x00".join([self.user, *self.readable_groups]).encode()).hexdigest()[:16]


ANONYMOUS = Principal()


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def authenticate(authorization: Optional[str], settings: AuthSettings) -> Principal:
    """:raises InvalidCredentials: if credentials were sent but are not valid"""
    if not authorization:
        return ANONYMOUS
    scheme, _, key = authorization.partition(" ")
    if scheme.lower() == "bearer" and key.strip():
        digest = hash_api_key(key.strip())
        for known, identity in settings.api_keys.items():
            if hmac.compare_digest(known.lower(), digest):
                return Principal(user=identity.user, groups=frozenset(identity.groups))
    raise InvalidCredentials("Invalid API key")
