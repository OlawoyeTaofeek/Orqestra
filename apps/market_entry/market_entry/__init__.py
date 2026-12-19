"""Market Entry Desk: a team of agents that writes an evidence-backed market-entry memo for African markets."""

from market_entry.models import Memo, Review
from market_entry.team import DeskConfig, MarketEntryDesk, Outcome

__all__ = ["DeskConfig", "MarketEntryDesk", "Memo", "Outcome", "Review"]
