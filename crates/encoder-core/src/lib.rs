//! Core of the text-encoder service.
//!
//! A dedicated encoder service runs text encoders (UMT5-XXL for the Wan
//! family, T5, CLIP, ...) on their own GPU/TPU and serves prompt embeddings
//! to DiT workers, which therefore never load a text model. Embeddings are
//! cached in a shared Redis (the cache, not the miss transport: misses
//! return inline and write through asynchronously).
//!
//! This crate is std-only: binary embedding format, SHA-256 cache keys,
//! in-memory LRU and Redis (RESP) caches, the single-flight micro-batching
//! service, and a deterministic mock encoder. Real backends live in
//! `encoder-cuda` (NVIDIA CUDA / CPU reference) and `encoder-tpu` (GCP TPU via PJRT).

pub mod cache;
pub mod format;
pub mod json;
pub mod mock;
pub mod naming;
pub mod service;
pub mod sha256;

pub use cache::{Cache, MemoryCache, RedisCache};
pub use format::Dtype;
pub use format::{pack_embedding, peek_header, unpack_embedding, EmbeddingMeta};
pub use mock::MockEncoder;
pub use service::{cache_key, EncodeResult, EncoderService, Metrics, ServiceConfig, Source};

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Msg(String),
    Io(std::io::Error),
    UnknownEncoder(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Msg(m) => write!(f, "{m}"),
            Error::Io(e) => write!(f, "io: {e}"),
            Error::UnknownEncoder(id) => write!(f, "unknown encoder_id {id:?}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<String> for Error {
    fn from(m: String) -> Self {
        Error::Msg(m)
    }
}

impl From<&str> for Error {
    fn from(m: &str) -> Self {
        Error::Msg(m.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// One prompt's embedding: `tokens` rows of `dim` f32, trimmed to the real
/// token count (no padding). Row-major.
#[derive(Debug, Clone)]
pub struct Embedding {
    pub tokens: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Embedding {
    pub fn new(tokens: usize, dim: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != tokens * dim {
            return Err(Error::Msg(format!(
                "embedding data {} != tokens {tokens} * dim {dim}",
                data.len()
            )));
        }
        Ok(Self { tokens, dim, data })
    }
}

/// A text encoder backend. Implementations: mock (core), cudarc
/// (NVIDIA CUDA / CPU reference), PJRT (GCP TPU).
///
/// Embeddings are only shareable within one encoder id: every Wan variant
/// shares `umt5-xxl/wan@v1`, but other families (LTX T5, Hunyuan, H3) live in
/// different spaces and must use different ids.
pub trait Encoder: Send + Sync {
    /// Versioned id, e.g. "umt5-xxl/wan@v1". Part of every cache key.
    fn id(&self) -> &str;
    fn dim(&self) -> usize;
    fn max_tokens(&self) -> usize;
    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>>;
    /// Encode a batch of token-id sequences. Each output is trimmed to its
    /// own token count. Called from the service's single batcher thread, so
    /// implementations may assume one forward at a time (but must still be
    /// `Sync` for tokenize/health from request threads).
    fn encode_batch(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>>;
}
