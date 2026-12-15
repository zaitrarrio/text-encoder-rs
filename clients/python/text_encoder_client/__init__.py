"""Python client for the text-encoder service (any backend: CUDA, TPU,
CPU, mock). No GPU/TPU or third-party packages required locally."""

from .client import (
    DEFAULT_ENDPOINT,
    AsyncEmbeddingClient,
    Embedding,
    EmbeddingClient,
    EncoderError,
    cache_key,
    pack_embedding,
    unpack_embedding,
)

__all__ = [
    "DEFAULT_ENDPOINT",
    "AsyncEmbeddingClient",
    "Embedding",
    "EmbeddingClient",
    "EncoderError",
    "cache_key",
    "pack_embedding",
    "unpack_embedding",
]

__version__ = "0.1.0"
