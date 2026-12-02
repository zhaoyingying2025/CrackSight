"""病害台账：把单次检测升级为同一点位的长期跟踪。"""

from src.ledger.store import (
    LedgerStore,
    STATUS_CLOSED,
    STATUS_CONVERGING,
    STATUS_DEVELOPING,
    STATUS_NEW,
    STATUS_STABLE,
)

__all__ = [
    "LedgerStore",
    "STATUS_NEW",
    "STATUS_DEVELOPING",
    "STATUS_STABLE",
    "STATUS_CONVERGING",
    "STATUS_CLOSED",
]
