"""Football events in match order, including enriched shot attempts."""

from .dataset import EventProvider, audit, load

__all__ = ["EventProvider", "audit", "load"]
