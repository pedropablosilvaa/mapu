"""The parity case type and the list of accepted differences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Case id -> why mapu does not match vegan yet. Every entry is a strict xfail:
# fixing the function makes the test XPASS and fail, so the entry must be
# removed in the same change. Never add an entry to silence a regression.
KNOWN_ISSUES: dict[str, str] = {}


@dataclass(frozen=True)
class Case:
    """One numerical comparison between vegan and mapu."""

    id: str
    func: str  # name in mapu.__all__
    r: str
    py: str
    rtol: float = 1e-7
    atol: float = 1e-9

    @property
    def known_issue(self) -> Optional[str]:
        """Reason this case is a strict xfail, or None if it must pass."""
        return KNOWN_ISSUES.get(self.id)
