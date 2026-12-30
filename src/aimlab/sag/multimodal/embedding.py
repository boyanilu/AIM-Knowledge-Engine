"""DashScope text, image and joint embeddings, with stable model identities."""

from __future__ import annotations

import base64
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import urlsplit

from aimlab.sag.config import EmbeddingConfig
from aimlab.sag.core.adapters.models import ModelReuseIdentity, PreparedEmbeddingInput
from aimlab.sag.core.ai.embedding import truncate_for_embedding
from aimlab.sag.core.ai.request_errors import translate_ai_provider_error
from aimlab.sag.core.storage.index_schemas import valid_cosine_vector
from aimlab.sag.exceptions import AIError, AIInvalidRequestError, AITransientError, ConfigError
from aimlab.sag.utils import get_logger

if TYPE_CHECKING:
    from dashscope import AsyncClient

logger = get_logger("ai.multimodal")
_QWEN_BATCH_LIMIT = 20
_IMAGE_MIME = r"image/[a-zA-Z0-9.+-]+"
_T = TypeVar("_T")


def is_qwen_vl_embedding(model: str) -> bool:
    """Recognize gateway prefixes and version suffixes without rewriting the wire model."""
    name = model.rsplit("/", 1)[-1].casefold().partition(":")[0]
    return name == "qwen3-vl-embedding"


def dashscope_base_url(base_url: str) -> str:
    """Preserve the configured host and gateway prefix when using the native SDK."""
    url = urlsplit(base_url)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.port == 0
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
    ):
        raise AIInvalidRequestError(
            "DashScope embedding requires an HTTP(S) URL without credentials, query or fragment"
        )
    path = url.path.rstrip("/").removesuffix(
        "/services/embeddings/multimodal-embedding/multimodal-embedding"
    )
    if path.endswith("/compatible-mode/v1"):
        path = path.removesuffix("/compatible-mode/v1") + "/api/v1"
    return url._replace(path=path).geturl()


def image_data_uri(data: bytes, mime_type: str) -> str:
    """Encode the original image bytes without transcoding or consulting the host MIME map."""
    if not data or not re.fullmatch(_IMAGE_MIME, mime_type):
        raise AIInvalidRequestError("Expected non-empty image bytes and an image MIME type")
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def embedding_input(
    *, text: str = "", image: bytes | None = None, mime_type: str = "image/jpeg"
) -> dict[str, str]:
    """Preserve the distinction between an absent text field and a joint input."""
    item = {}
    if image is not None:
        item["image"] = image_data_uri(image, mime_type)
    if text.strip():
        item["text"] = text
    if not item:
        raise AIInvalidRequestError("Provide text or image bytes to embed")
    return item


async def encode_image_batch(
    adapter: Any,
    entries: list[tuple[_T, dict[str, str]]],
    before_batch: Callable[[], Awaitable[None]] | None = None,
) -> AsyncIterator[list[tuple[_T, list[float] | None]]]:
    """Isolate permanently rejected items, yielding each successful half for checkpointing."""
    if not entries:
        return
    if before_batch:
        await before_batch()
    try:
        vectors = await adapter.batch_generate_multimodal([entry for _, entry in entries])
    except AIInvalidRequestError as error:
        if error.retryable:
            raise
        if len(entries) > 1:
            mid = len(entries) // 2
            for part in (entries[:mid], entries[mid:]):
                async for batch in encode_image_batch(adapter, part, before_batch):
                    yield batch
            return
        vectors = [None]
    if not isinstance(vectors, (list, tuple)) or len(vectors) != len(entries):
        # A truncated batch has no reliable mapping between inputs and vectors.
        vectors = [None] * len(entries)
    yield [(item, vector) for (item, _), vector in zip(entries, vectors, strict=True)]


class DashScopeEmbeddingAdapter:
    """A reusable async adapter. Close it after use to release the SDK's HTTP client."""

    provider = "dashscope"

    def __init__(self, config: EmbeddingConfig, *, keyless: bool = False) -> None:
        self.config = config
        try:
            self.base_url = dashscope_base_url(config.base_url or "")
        except ValueError:
            raise AIInvalidRequestError("Configure a valid DashScope embedding base URL") from None
        self.keyless = keyless
        self.client: AsyncClient | None = None

    def reuse_identity(self) -> ModelReuseIdentity:
        # Existing AIM image fingerprints depend on these exact values and field names.
        return ModelReuseIdentity(
            provider=self.provider,
            endpoint=self.base_url,
            model=self.config.model,
            output_options_json=self.config.model_dump_json(
                include={"schema_dimensions", "request_dimensions", "max_tokens"},
            ),
            formatter_version="dashscope.multimodal.text.v1",
        )

    def prepare_input(self, text: str) -> PreparedEmbeddingInput:
        return PreparedEmbeddingInput(
            truncate_for_embedding(text, self.config.max_tokens), self.reuse_identity()
        )

    async def embed(
        self, *, text: str = "", image: bytes | None = None, mime_type: str = "image/jpeg"
    ) -> list[float]:
        """Embed one text, image or joint image and text input in the same vector space."""
        item = embedding_input(text=text, image=image, mime_type=mime_type)
        return await self.generate_multimodal(item)

    async def generate(self, text: str) -> list[float]:
        return (await self.batch_generate([text]))[0]

    async def generate_multimodal(self, item: dict[str, str]) -> list[float]:
        return (await self.batch_generate_multimodal([item]))[0]

    async def batch_generate(self, texts: list[str]) -> list[list[float]]:
        return await self.batch_generate_multimodal([{"text": text} for text in texts])

    async def batch_generate_multimodal(self, items: list[dict[str, str]]) -> list[list[float]]:
        """Embed text and/or inline image data URIs, preserving the caller's order."""
        if not items:
            return []
        # The SDK auto-uploads local media paths. Snapshot and validate every item
        # before the first await so a later batch cannot introduce a local file.
        inputs = [dict(item) for item in items]
        for item in inputs:
            if (
                not item
                or item.keys() - {"text", "image"}
                or not all(isinstance(value, str) for value in item.values())
            ):
                raise AIInvalidRequestError("Expected a text or image embedding input")
            if "image" in item and not re.match(rf"data:{_IMAGE_MIME};base64,.", item["image"]):
                raise AIInvalidRequestError("Expected an inline image data URI")
            if "text" in item:
                item["text"] = truncate_for_embedding(item["text"], self.config.max_tokens)
        limit = _QWEN_BATCH_LIMIT if is_qwen_vl_embedding(self.config.model) else len(inputs)
        vectors: list[list[float]] = []
        for start in range(0, len(inputs), limit):
            # A logical batch can span several SDK requests. Keep its inferred width.
            width = len(vectors[0]) if vectors else self.config.schema_dimensions
            vectors.extend(await self._request(inputs[start : start + limit], dimensions=width))
        return vectors

    async def _request(
        self, items: list[dict[str, str]], *, dimensions: int | None
    ) -> list[list[float]]:
        try:
            from dashscope import AsyncClient
            from dashscope.errors import APIConnectionError, APITimeoutError, DashScopeError
        except ImportError as exc:
            raise ConfigError("Install aimlab-sag[multimodal] to use DashScope embeddings") from exc

        if self.client is None:
            self.client = AsyncClient(
                api_key="" if self.keyless else (self.config.api_key or ""),
                workspace="",
                base_url=self.base_url,
                protocol="native",
                timeout=self.config.timeout,
                max_retries=self.config.max_retries,
                strict_validation=True,
            )
        try:
            result = await self.client.multimodal.embeddings.create(
                input=items,
                model=self.config.model,
                dimension=self.config.request_dimensions,
            )
        except APITimeoutError:
            raise AITransientError(
                "DashScope embedding timed out", details={"failure_kind": "timeout"}
            ) from None
        except APIConnectionError:
            raise AITransientError(
                "DashScope embedding unavailable", details={"failure_kind": "transient"}
            ) from None
        except DashScopeError as exc:
            status_code = exc.status_code
            if status_code == 200:
                # The concrete SDK error carries the semantic status of business errors.
                status_code = getattr(type(exc), "status_code", status_code)
            raise translate_ai_provider_error(
                exc,
                label="DashScope embedding failed",
                provider=self.provider,
                logger=logger,
                status_code=status_code,
            ) from None

        rows = sorted(result.embeddings, key=lambda row: row.index)
        if [row.index for row in rows] != list(range(len(items))):
            raise AIError(
                "DashScope returned an invalid result count or indices",
                details={"failure_kind": "invalid_embedding_response"},
            )
        for row in rows:
            if not row.embedding or (dimensions is not None and len(row.embedding) != dimensions):
                raise AIError(
                    "DashScope returned an invalid vector dimension",
                    details={"failure_kind": "invalid_embedding_dimensions"},
                )
            if dimensions is None:
                dimensions = len(row.embedding)
            if not valid_cosine_vector(row.embedding, dimensions):
                raise AIError(
                    "DashScope returned an invalid cosine embedding",
                    details={"failure_kind": "invalid_embedding_response"},
                )
        return [row.embedding for row in rows]

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()
            self.client = None
