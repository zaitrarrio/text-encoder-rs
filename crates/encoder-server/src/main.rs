//! Text-encoder service binary.
//!
//!   POST /v1/encode    {prompt, encoder_id?, tenant?}
//!                      -> binary embedding blob; headers X-Cache
//!                         (hit|miss|coalesced), X-Tokens, X-Dim,
//!                         X-Embedding-Key, X-Encode-Ms, X-Total-Ms
//!   POST /v1/prefetch  {prompt, encoder_id?, tenant?} -> 202 {key, status}
//!   GET  /health       -> {status, backend, encoders}
//!   GET  /metrics      -> counters, hit rate, avg latencies, avg batch
//!
//! Env: PORT=8790, BACKEND=mock|candle|tpu, DEVICE=cpu|cuda|cuda:N|metal,
//! MODEL_DIR, TOKENIZER_PATH, CONFIG_PATH, DTYPE=bf16|f32, ENCODER_ID,
//! TPU_ARTIFACT_DIR, PJRT_PLUGIN_PATH, CACHE=memory|redis, REDIS_HOST,
//! REDIS_PORT, AUTH_TOKEN, BATCH_WINDOW_MS, MAX_BATCH, TTL_S,
//! MOCK_LATENCY_MS.

use encoder_core::cache::SharedCache;
use encoder_core::json::{self, Value};
use encoder_core::{
    Dtype, Encoder, EncoderService, Error, MemoryCache, MockEncoder, RedisCache, Result,
    ServiceConfig,
};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(any(feature = "candle", feature = "tpu"))]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn build_encoders(backend: &str) -> Result<Vec<Arc<dyn Encoder>>> {
    match backend {
        "mock" => {
            let latency =
                Duration::from_millis(env_or("MOCK_LATENCY_MS", "400").parse().unwrap_or(400));
            Ok(vec![
                Arc::new(MockEncoder::umt5(latency)) as Arc<dyn Encoder>,
                Arc::new(MockEncoder::new("t5-xxl@v1", 4096, 512, latency)),
                Arc::new(MockEncoder::new("clip-l@v1", 768, 77, latency / 8)),
            ])
        }
        "candle" => {
            #[cfg(feature = "candle")]
            {
                let model_dir = PathBuf::from(
                    std::env::var("MODEL_DIR")
                        .map_err(|_| Error::Msg("BACKEND=candle needs MODEL_DIR".into()))?,
                );
                let tokenizer = PathBuf::from(env_or(
                    "TOKENIZER_PATH",
                    model_dir
                        .join("tokenizer.json")
                        .to_str()
                        .unwrap_or("tokenizer.json"),
                ));
                let cfg = match std::env::var("CONFIG_PATH") {
                    Ok(p) => encoder_candle::Umt5Config::from_hf_json(
                        &std::fs::read_to_string(&p)
                            .map_err(|e| Error::Msg(format!("CONFIG_PATH {p}: {e}")))?,
                    )?,
                    Err(_) => {
                        let candidate = model_dir.join("config.json");
                        if candidate.exists() {
                            encoder_candle::Umt5Config::from_hf_json(&std::fs::read_to_string(
                                &candidate,
                            )?)?
                        } else {
                            encoder_candle::Umt5Config::xxl()
                        }
                    }
                };
                let device = encoder_candle::DeviceKind::parse(&env_or("DEVICE", "cuda"))?;
                let bf16 = env_or("DTYPE", "bf16") == "bf16";
                let encoder = encoder_candle::CandleEncoder::open(
                    env_or("ENCODER_ID", "umt5-xxl@v1"),
                    &tokenizer,
                    &model_dir,
                    cfg,
                    device,
                    bf16,
                )?;
                Ok(vec![Arc::new(encoder) as Arc<dyn Encoder>])
            }
            #[cfg(not(feature = "candle"))]
            Err(Error::Msg(
                "BACKEND=candle but binary built without the candle feature".into(),
            ))
        }
        "tpu" => {
            #[cfg(feature = "tpu")]
            {
                let artifact = PathBuf::from(
                    std::env::var("TPU_ARTIFACT_DIR")
                        .map_err(|_| Error::Msg("BACKEND=tpu needs TPU_ARTIFACT_DIR".into()))?,
                );
                let tokenizer = PathBuf::from(
                    std::env::var("TOKENIZER_PATH")
                        .map_err(|_| Error::Msg("BACKEND=tpu needs TOKENIZER_PATH".into()))?,
                );
                let plugin = std::env::var("PJRT_PLUGIN_PATH").ok().map(PathBuf::from);
                let encoder =
                    encoder_tpu::TpuEncoder::open(&artifact, &tokenizer, plugin.as_deref())?;
                Ok(vec![Arc::new(encoder) as Arc<dyn Encoder>])
            }
            #[cfg(not(feature = "tpu"))]
            Err(Error::Msg(
                "BACKEND=tpu but binary built without the tpu feature (cargo build --features tpu)"
                    .into(),
            ))
        }
        other => Err(Error::Msg(format!(
            "unknown BACKEND {other:?} (mock|candle|tpu)"
        ))),
    }
}

fn build_cache() -> SharedCache {
    if env_or("CACHE", "memory") == "redis" {
        Arc::new(RedisCache::new(
            env_or("REDIS_HOST", "127.0.0.1"),
            env_or("REDIS_PORT", "6379").parse().unwrap_or(6379),
        ))
    } else {
        Arc::new(MemoryCache::default())
    }
}

struct App {
    service: Arc<EncoderService>,
    backend: String,
    auth_token: Option<String>,
    default_encoder: String,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("fatal: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let backend = env_or("BACKEND", "mock");
    let encoders = build_encoders(&backend)?;
    let default_encoder = encoders
        .first()
        .map(|e| e.id().to_string())
        .unwrap_or_else(|| "umt5-xxl@v1".to_string());
    let config = ServiceConfig {
        batch_window: Duration::from_millis(env_or("BATCH_WINDOW_MS", "10").parse().unwrap_or(10)),
        max_batch: env_or("MAX_BATCH", "32").parse().unwrap_or(32),
        ttl: Duration::from_secs(env_or("TTL_S", "3600").parse().unwrap_or(3600)),
        dtype: Dtype::parse(&env_or("EMBEDDING_DTYPE", "bf16"))?,
    };
    let cache = build_cache();
    let cache_name = if env_or("CACHE", "memory") == "redis" {
        "redis"
    } else {
        "memory"
    };
    let service = EncoderService::new(encoders, cache, config);
    let app = Arc::new(App {
        service,
        backend: backend.clone(),
        auth_token: std::env::var("AUTH_TOKEN").ok().filter(|t| !t.is_empty()),
        default_encoder,
    });
    let port: u16 = env_or("PORT", "8790").parse().unwrap_or(8790);
    let listener = TcpListener::bind(("0.0.0.0", port))?;
    println!(
        "text-encoder-server on :{port} backend={backend} cache={cache_name} encoders={:?}",
        app.service.encoder_ids()
    );
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let app = app.clone();
                std::thread::spawn(move || {
                    if let Err(e) = handle(&app, stream) {
                        eprintln!("request error: {e}");
                    }
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

fn handle(app: &App, stream: TcpStream) -> Result<()> {
    stream.set_nodelay(true)?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;

    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_lowercase(), v.trim().to_string());
        }
    }
    let content_length: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body)?;

    let authorized = match &app.auth_token {
        None => true,
        Some(token) => headers
            .get("authorization")
            .map(|v| v == &format!("Bearer {token}"))
            .unwrap_or(false),
    };

    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let encoders = app
                .service
                .encoder_ids()
                .iter()
                .map(|id| format!("\"{}\"", json::escape(id)))
                .collect::<Vec<_>>()
                .join(",");
            send_json(
                &mut writer,
                200,
                &format!(
                    "{{\"status\":\"ok\",\"backend\":\"{}\",\"encoders\":[{}]}}",
                    json::escape(&app.backend),
                    encoders
                ),
            )
        }
        ("GET", "/metrics") => send_json(&mut writer, 200, &app.service.metrics().to_json()),
        ("POST", "/v1/encode") | ("POST", "/v1/prefetch") => {
            if !authorized {
                return send_json(&mut writer, 401, "{\"error\":\"unauthorized\"}");
            }
            let req = match json::parse_object(&String::from_utf8_lossy(&body)) {
                Ok(r) => r,
                Err(e) => {
                    return send_json(
                        &mut writer,
                        400,
                        &format!("{{\"error\":\"{}\"}}", json::escape(&e.to_string())),
                    )
                }
            };
            let prompt = match req.get("prompt") {
                Some(Value::Str(s)) => s.clone(),
                _ => return send_json(&mut writer, 400, "{\"error\":\"missing prompt\"}"),
            };
            let encoder_id = match req.get("encoder_id") {
                Some(Value::Str(s)) => s.clone(),
                _ => app.default_encoder.clone(),
            };
            let tenant = match req.get("tenant") {
                Some(Value::Str(s)) => s.clone(),
                _ => "default".to_string(),
            };
            if path == "/v1/prefetch" {
                return match app.service.prefetch(&prompt, &encoder_id, &tenant) {
                    Ok((key, status)) => send_json(
                        &mut writer,
                        202,
                        &format!(
                            "{{\"key\":\"{}\",\"status\":\"{}\"}}",
                            json::escape(&key),
                            status
                        ),
                    ),
                    Err(e) => send_error(&mut writer, &e),
                };
            }
            match app.service.get_or_encode(&prompt, &encoder_id, &tenant) {
                Ok(result) => {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\
                         Content-Length: {}\r\nX-Cache: {}\r\nX-Tokens: {}\r\nX-Dim: {}\r\n\
                         X-Embedding-Key: {}\r\nX-Encode-Ms: {:.2}\r\nX-Total-Ms: {:.2}\r\n\
                         Connection: close\r\n\r\n",
                        result.blob.len(),
                        result.source.as_str(),
                        result.tokens,
                        result.dim,
                        result.key,
                        result.encode_ms,
                        result.total_ms
                    );
                    writer.write_all(head.as_bytes())?;
                    writer.write_all(&result.blob)?;
                    Ok(())
                }
                Err(e) => send_error(&mut writer, &e),
            }
        }
        _ => send_json(&mut writer, 404, "{\"error\":\"not found\"}"),
    }
}

fn send_error(writer: &mut TcpStream, e: &Error) -> Result<()> {
    let code = if matches!(e, Error::UnknownEncoder(_)) {
        400
    } else {
        500
    };
    send_json(
        writer,
        code,
        &format!("{{\"error\":\"{}\"}}", json::escape(&e.to_string())),
    )
}

fn send_json(writer: &mut TcpStream, code: u16, body: &str) -> Result<()> {
    let reason = match code {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    writer.write_all(head.as_bytes())?;
    writer.write_all(body.as_bytes())?;
    Ok(())
}
