from .base import ReplacementPolicy
from .fifo import FIFOPolicy

POLICIES = {"fifo": FIFOPolicy}


def make_policy(name: str) -> ReplacementPolicy:
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(f"no software replacement policy {name!r}") from None
