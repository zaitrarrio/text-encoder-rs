//! DiT-worker-side client. Connects to a running encoder service
//! regardless of its backend (NVIDIA CUDA, GCP TPU, CPU, mock); the client
//! needs no accelerator locally.
//!
//! Lookup order: local in-process LRU -> Redis directly (if configured; the
//! key is computable from the prompt, no tokenizer needed) -> encoder
//! service HTTP (which checks the shared cache again, encodes on miss, and
//! returns the embedding inline). The primary GPU never loads a text model.

use encoder_core::cache::SharedCache;
use encoder_core::json;
/// `/v1/{id}/{action}` for an encoder id (legacy ids mapped to current ones;
/// `encoder_core::naming`).
fn route(encoder_id: &str, action: &str) -> String {
    format!(
        "/v1/{}/{action}",
        encoder_core::naming::canonical(encoder_id)
    )
}

use encoder_core::{cache_key, unpack_embedding, Cache, Embedding, Error, MemoryCache, Result};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

type HttpResponse = (u16, Vec<(String, String)>, Vec<u8>);

/// Canonical shared endpoint. Path selects the encoder model:
/// /umt5-xxl (Wan/FastWan/Strobe), /t5-xxl (LTX), /qwen3-vl-32b (H3).
/// This std-only client speaks plain HTTP, so Rust workers use the
/// internal origin (http://host:8790/umt5-xxl) behind the gateway;
/// the Python client speaks HTTPS to the public hostname directly.
pub const DEFAULT_ENDPOINT: &str = "https://text-encoding.media.gia.sh";

pub struct EmbeddingClient {
    endpoints: Vec<(String, u16, String)>, // host, port, path prefix
    rr: std::sync::atomic::AtomicUsize,
    redis: Option<SharedCache>,
    auth_token: Option<String>,
    local: MemoryCache,
}

impl EmbeddingClient {
    /// `encoder_url` like "http://encoder-box:8790", or a comma-separated
    /// list of replica URLs. Multiple endpoints = client-side load
    /// balancing (round-robin start, failover on connect error / 5xx), so
    /// autoscaling needs no load balancer in front.
    pub fn new(encoder_url: &str) -> Result<Self> {
        let mut endpoints = Vec::new();
        for url in encoder_url
            .split(',')
            .map(str::trim)
            .filter(|u| !u.is_empty())
        {
            if url.starts_with("https://") {
                return Err(Error::Msg(format!(
                    "encoder_url {url:?}: this client is plain-HTTP; use the internal origin behind {DEFAULT_ENDPOINT} (http://host:8790/<model>)"
                )));
            }
            let rest = url.strip_prefix("http://").ok_or_else(|| {
                Error::Msg(format!(
                    "encoder_url must be http://host:port[/model], got {url:?}"
                ))
            })?;
            let rest = rest.trim_end_matches('/');
            // Path prefix selects the encoder model, e.g.
            // http://encoder:8790/umt5-xxl
            let (authority, prefix) = match rest.split_once('/') {
                Some((a, p)) => (a, format!("/{p}")),
                None => (rest, String::new()),
            };
            let endpoint = match authority.rsplit_once(':') {
                Some((h, p)) => (
                    h.to_string(),
                    p.parse().map_err(|_| Error::Msg("bad port".into()))?,
                    prefix,
                ),
                None => (authority.to_string(), 8790, prefix),
            };
            endpoints.push(endpoint);
        }
        if endpoints.is_empty() {
            return Err(Error::Msg("at least one encoder_url is required".into()));
        }
        Ok(Self {
            endpoints,
            rr: std::sync::atomic::AtomicUsize::new(0),
            redis: None,
            auth_token: None,
            local: MemoryCache::new(256 * 1024 * 1024),
        })
    }

    pub fn with_redis(mut self, redis: SharedCache) -> Self {
        self.redis = Some(redis);
        self
    }

    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        self.auth_token = Some(token.into());
        self
    }

    /// Returns (embedding, source) where source is
    /// "local" | "redis" | "hit" | "miss" | "coalesced".
    /// `pad_to` zero-pads rows to the DiT's expected text length (512).
    pub fn get(
        &self,
        prompt: &str,
        encoder_id: &str,
        tenant: &str,
        pad_to: Option<usize>,
    ) -> Result<(Embedding, String)> {
        let key = cache_key(encoder_id, tenant, prompt);
        let mut source = "local".to_string();
        let mut blob = self.local.get(&key)?;
        if blob.is_none() {
            if let Some(redis) = &self.redis {
                blob = redis.get(&key)?;
                source = "redis".to_string();
            }
        }
        let blob = match blob {
            Some(b) => b,
            None => {
                let (b, s) = self.encode_http(prompt, encoder_id, tenant)?;
                source = s;
                b
            }
        };
        self.local.set(&key, &blob, Duration::from_secs(3600))?;
        let (mut emb, _) = unpack_embedding(&blob)?;
        if let Some(pad) = pad_to {
            if emb.tokens < pad {
                emb.data.resize(pad * emb.dim, 0.0);
                emb.tokens = pad;
            }
        }
        Ok((emb, source))
    }

    pub fn prefetch(&self, prompt: &str, encoder_id: &str, tenant: &str) -> Result<String> {
        let body = request_json(prompt, encoder_id, tenant);
        let (_, _, resp) = self.http("POST", &route(encoder_id, "prefetch"), Some(&body))?;
        Ok(String::from_utf8_lossy(&resp).into_owned())
    }

    /// Opt-in handshake: verify the endpoint serves this client's
    /// encoder. On Ok the endpoint is the default encoding source
    /// ("use_by_default":true in the returned JSON) and the caller
    /// must NOT download, copy, or load a local text encoder — the
    /// endpoint is healthy, local weights stay off the box. On Err
    /// the caller falls back to local/precomputed embeddings.
    pub fn check_in(&self, client: &str, encoder_id: &str) -> Result<String> {
        let body = format!(
            "{{\"client\":\"{}\",\"encoder_id\":\"{}\"}}",
            json::escape(client),
            json::escape(encoder_id)
        );
        let (status, _, resp) = self.http("POST", &route(encoder_id, "checkin"), Some(&body))?;
        if status != 200 {
            return Err(Error::Msg(format!(
                "check-in failed {status}: {}",
                String::from_utf8_lossy(&resp)
            )));
        }
        Ok(String::from_utf8_lossy(&resp).into_owned())
    }

    /// GET /v1/encoders as raw JSON.
    pub fn encoders(&self) -> Result<String> {
        let (status, _, resp) = self.http("GET", "/v1/encoders", None)?;
        if status != 200 {
            return Err(Error::Msg(format!("encoders failed: {status}")));
        }
        Ok(String::from_utf8_lossy(&resp).into_owned())
    }

    /// GET /health as raw JSON (includes the service backend, e.g. "tpu").
    pub fn health(&self) -> Result<String> {
        let (status, _, resp) = self.http("GET", "/health", None)?;
        if status != 200 {
            return Err(Error::Msg(format!("health check failed: {status}")));
        }
        Ok(String::from_utf8_lossy(&resp).into_owned())
    }

    /// GET /metrics as raw JSON.
    pub fn metrics(&self) -> Result<String> {
        let (status, _, resp) = self.http("GET", "/metrics", None)?;
        if status != 200 {
            return Err(Error::Msg(format!("metrics failed: {status}")));
        }
        Ok(String::from_utf8_lossy(&resp).into_owned())
    }

    /// Fetch many prompts concurrently; the service micro-batches misses.
    pub fn get_batch(
        &self,
        prompts: &[&str],
        encoder_id: &str,
        tenant: &str,
        pad_to: Option<usize>,
    ) -> Result<Vec<(Embedding, String)>> {
        let mut handles = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            // Each thread gets its own client sharing the Redis handle;
            // local LRU is per-thread here, shared cache still applies.
            let client = EmbeddingClient {
                endpoints: self.endpoints.clone(),
                rr: std::sync::atomic::AtomicUsize::new(0),
                redis: self.redis.clone(),
                auth_token: self.auth_token.clone(),
                local: MemoryCache::new(64 * 1024 * 1024),
            };
            let (prompt, encoder_id, tenant) = (
                prompt.to_string(),
                encoder_id.to_string(),
                tenant.to_string(),
            );
            handles.push(std::thread::spawn(move || {
                client.get(&prompt, &encoder_id, &tenant, pad_to)
            }));
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(
                h.join()
                    .map_err(|_| Error::Msg("client worker panicked".into()))??,
            );
        }
        Ok(out)
    }

    fn encode_http(
        &self,
        prompt: &str,
        encoder_id: &str,
        tenant: &str,
    ) -> Result<(Vec<u8>, String)> {
        let body = request_json(prompt, encoder_id, tenant);
        let (status, headers, resp) =
            self.http("POST", &route(encoder_id, "encode"), Some(&body))?;
        if status != 200 {
            return Err(Error::Msg(format!(
                "encoder service {status}: {}",
                String::from_utf8_lossy(&resp)
            )));
        }
        let source = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("x-cache"))
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| "miss".to_string());
        Ok((resp, source))
    }

    fn http(&self, method: &str, path: &str, body: Option<&str>) -> Result<HttpResponse> {
        let start = self.rr.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut last_err = None;
        for i in 0..self.endpoints.len() {
            let (host, port, prefix) = &self.endpoints[(start + i) % self.endpoints.len()];
            match self.http_once(host, *port, method, &format!("{prefix}{path}"), body) {
                Ok(resp) if resp.0 < 500 || i == self.endpoints.len() - 1 => return Ok(resp),
                Ok(resp) => {
                    last_err = Some(Error::Msg(format!("encoder {host}:{port} -> {}", resp.0)))
                }
                Err(e) => {
                    if i == self.endpoints.len() - 1 {
                        return Err(e);
                    }
                    last_err = Some(e);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| Error::Msg("no endpoints".into())))
    }

    fn http_once(
        &self,
        host: &str,
        port: u16,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> Result<HttpResponse> {
        let mut stream = TcpStream::connect((host, port))?;
        stream.set_read_timeout(Some(Duration::from_secs(120)))?;
        stream.set_nodelay(true)?;
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            host,
            port,
            body.map_or(0, |b| b.len())
        );
        if let Some(token) = &self.auth_token {
            req.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes())?;
        if let Some(body) = body {
            stream.write_all(body.as_bytes())?;
        }

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| Error::Msg(format!("bad HTTP status line {status_line:?}")))?;
        let mut headers = Vec::new();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let (k, v) = (k.trim().to_string(), v.trim().to_string());
                if k.eq_ignore_ascii_case("content-length") {
                    content_length = v.parse().unwrap_or(0);
                }
                headers.push((k, v));
            }
        }
        let mut resp = vec![0u8; content_length];
        reader.read_exact(&mut resp)?;
        Ok((status, headers, resp))
    }
}

fn request_json(prompt: &str, encoder_id: &str, tenant: &str) -> String {
    format!(
        "{{\"prompt\":\"{}\",\"encoder_id\":\"{}\",\"tenant\":\"{}\"}}",
        json::escape(prompt),
        json::escape(encoder_id),
        json::escape(tenant)
    )
}

/// Convenience: shared Redis cache handle for `with_redis`.
pub fn redis_cache(host: &str, port: u16) -> SharedCache {
    Arc::new(encoder_core::RedisCache::new(host, port))
}
