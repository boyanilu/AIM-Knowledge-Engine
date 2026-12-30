"""Text used by the native index and by callers rebuilding its vectors."""

# Describes how native document fields are composed before provider truncation.
NATIVE_EMBEDDING_INPUT_VERSION = "sag.native.v1"
DEFAULT_EVENT_CONTENT_LENGTH = 500


def chunk_embedding_inputs(heading: str | None, content: str | None) -> tuple[str, str]:
    """Return heading and body inputs. Untitled chunks can share the body vector."""
    # Native reuse checkpoints key the original body, even an empty string.
    # Legacy rows can have NULL content and only a heading.
    body = content if content is not None else heading or ""
    return heading or body, body


def event_embedding_inputs(
    title: str, content: str | None, *, max_length: int = DEFAULT_EVENT_CONTENT_LENGTH
) -> tuple[str, str]:
    """Return the unmodified title and the title-prefixed, truncated event body."""
    return title, f"{title}\n\n{(content or '')[:max_length]}"


def relation_embedding_input(description: str | None, event_id: str, entity_id: str) -> str:
    """Preserve the native fallback for an association without a description."""
    return description or f"{event_id}-{entity_id}"
