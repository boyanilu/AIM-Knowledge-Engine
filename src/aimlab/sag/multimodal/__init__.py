"""Multimodal embeddings and a publication-aware image index for SAG."""

from .embedding import (
    DashScopeEmbeddingAdapter,
    embedding_input,
    encode_image_batch,
    image_data_uri,
    is_qwen_vl_embedding,
)
from .fingerprints import image_fingerprints, image_hint, image_mime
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

__all__ = [
    "IMAGE_BATCH_SIZE",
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
    "embedding_input",
    "encode_image_batch",
    "image_data_uri",
    "image_fingerprints",
    "image_hint",
    "image_mime",
    "is_qwen_vl_embedding",
    "valid_image_vector",
]
