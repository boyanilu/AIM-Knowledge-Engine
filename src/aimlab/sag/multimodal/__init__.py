"""Multimodal embeddings and a publication-aware image index for SAG."""

from types import MappingProxyType

from .embedding import (
    DashScopeEmbeddingAdapter,
    dashscope_base_url,
    embedding_input,
    encode_image_batch,
    image_data_uri,
    is_qwen_vl_embedding,
)
from .fingerprints import IMAGE_MIME_TYPES as _IMAGE_MIME_TYPES
from .fingerprints import (
    build_image_vector_profile,
    fingerprint_matcher,
    image_fingerprints,
    image_hint,
    image_mime,
    portable_image_fingerprint,
    profile_mismatch,
    valid_profile,
)
from .index import ImageIndex
from .types import (
    IMAGE_BATCH_SIZE,
    IMAGE_TABLE_NAME,
    AssetKey,
    ImageIndexDimensionMismatch,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageIndexStorageError,
    ImageScope,
    Publication,
    valid_image_vector,
)

# Hosts serve indexed assets using the same MIME types as the embedding client.
IMAGE_MIME_TYPES = MappingProxyType(_IMAGE_MIME_TYPES)

__all__ = [
    "IMAGE_BATCH_SIZE",
    "IMAGE_MIME_TYPES",
    "IMAGE_TABLE_NAME",
    "AssetKey",
    "DashScopeEmbeddingAdapter",
    "ImageIndex",
    "ImageIndexDimensionMismatch",
    "ImageIndexInputError",
    "ImageIndexSchemaMismatch",
    "ImageIndexStorageError",
    "ImageScope",
    "Publication",
    "build_image_vector_profile",
    "dashscope_base_url",
    "embedding_input",
    "encode_image_batch",
    "fingerprint_matcher",
    "image_data_uri",
    "image_fingerprints",
    "image_hint",
    "image_mime",
    "is_qwen_vl_embedding",
    "portable_image_fingerprint",
    "profile_mismatch",
    "valid_image_vector",
    "valid_profile",
]
