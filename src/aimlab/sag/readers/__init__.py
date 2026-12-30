"""Published relational reads on an existing SAG async session.

Each query takes a mapping of data source IDs to input IDs. For example,
``GraphQueries(session, {"products": ("guide",), "news": ()})`` can only read
the guide in the products partition. Pass None for an unrestricted partition.
The caller owns the session and can compose several queries in one transaction.
All records returned by these readers are detached values.
"""

from .content import Chunk, ContentQueries, Heading, LocatedTextHit, SectionHeading, TextHit
from .events import (
    EntityDetail,
    EntityLink,
    EventDetail,
    EventLink,
    EventQueries,
    Overview,
    TimeBucket,
    TimelineEvent,
    TimelinePage,
)
from .graph import Association, EventText, GraphEvent, GraphQueries, RankedEntity

__all__ = [
    "Association",
    "Chunk",
    "ContentQueries",
    "EntityDetail",
    "EntityLink",
    "EventDetail",
    "EventLink",
    "EventQueries",
    "EventText",
    "GraphEvent",
    "GraphQueries",
    "Heading",
    "LocatedTextHit",
    "Overview",
    "RankedEntity",
    "SectionHeading",
    "TextHit",
    "TimeBucket",
    "TimelineEvent",
    "TimelinePage",
]
