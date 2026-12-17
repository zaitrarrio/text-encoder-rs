//! Text-encoder service binary.
//!
//! Path-based model routing (text-encoding.media.gia.sh): the encoder id
//! is the path (`encoder_core::naming`, `{model}/{recipe}@vN`):
//!   POST /v1/{model}/{recipe}@vN/encode|prefetch|checkin
//!   GET  /v1/{model}/{recipe}@vN/health
//!   (legacy: /{alias}/v1/... with the ids before the convention,
//!   "umt5-xxl" -> "umt5-xxl/wan@v1"; legacy ids in bodies and ENCODER_ID
//!   are accepted too)
//!   GET  /ping         -> 200 once loaded (RunPod load-balancing probe)
//!   GET  /v1/encoders  -> registered encoders with dim/max_tokens/path
//!   POST /v1/checkin   {client, encoder_id?, version?} -> opt-in
//!                      handshake; success means "use this endpoint by
//!                      default" for that client.
//!
//!   POST /v1/encode    {prompt, encoder_id?, tenant?}
//!                      -> binary embedding blob; headers X-Cache
//!                         (hit|miss|coalesced), X-Tokens, X-Dim,
//!                         X-Embedding-Key, X-Encode-Ms, X-Total-Ms
//!   POST /v1/prefetch  {prompt, encoder_id?, tenant?} -> 202 {key, status}
//!   GET  /health       -> {status, backend, encoders}
//!   GET  /metrics      -> counters, hit rate, avg latencies, avg batch
//!
//! Env: PORT=8790, BACKEND=mock|cuda|cpu|tpu, DEVICE=cpu|cuda|cuda:N,
//! MODEL_DIR, TOKENIZER_PATH, CONFIG_PATH, DTYPE=bf16|f32, ENCODER_ID,
//! ENCODER_IDS (several encoders, MODEL_DIR/<naming::dir_name(id)>/ each),
//! TPU_ARTIFACT_DIR, PJRT_PLUGIN_PATH, CACHE=memory|redis, REDIS_HOST,
//! REDIS_PORT, AUTH_TOKEN, BATCH_WINDOW_MS, MAX_BATCH, TTL_S,
//! MOCK_LATENCY_MS.

use encoder_core::cache::SharedCache;
use encoder_core::json::{self, Value};
use encoder_core::naming;
use encoder_core::{
    Dtype, Encoder, EncoderService, Error, MemoryCache, MockEncoder, RedisCache, Result,
    ServiceConfig,
};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(any(feature = "encoder", feature = "tpu"))]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

mod residency;

/// An ENCODER_IDS worker's residency, for `GET /v1/residency`.
static RESIDENCY: std::sync::OnceLock<Arc<residency::Residency>> = std::sync::OnceLock::new();

/// `ENCODER_ID`, legacy ids mapped to the current ones.
#[allow(dead_code)]
fn encoder_id_env(default: &str) -> String {
    naming::canonical(&env_or("ENCODER_ID", default)).to_string()
}

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

/// One encoder of a preset kind from its model directory.
#[cfg(feature = "encoder")]
fn open_cuda(
    id: &str,
    kind: &str,
    model_dir: &std::path::Path,
    tokenizer: &std::path::Path,
    config: Option<&std::path::Path>,
    device: encoder_cuda::DeviceKind,
    bf16: bool,
) -> Result<Arc<dyn Encoder>> {
    let id = id.to_string();
    Ok(match kind {
        "qwen3vl" => Arc::from(encoder_cuda::open_qwen(
            id,
            tokenizer,
            model_dir,
            encoder_cuda::QwenConfig::h3(),
            device,
            bf16,
        )?),
        "gemma4" => Arc::from(encoder_cuda::open_gemma(
            id,
            tokenizer,
            model_dir,
            encoder_cuda::GemmaConfig::ltx25(),
            device,
            bf16,
        )?),
        "umt5" | "t5" => {
            let config = config
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| model_dir.join("config.json"));
            let cfg = if config.exists() {
                encoder_cuda::Umt5Config::from_hf_json(
                    &std::fs::read_to_string(&config)
                        .map_err(|e| Error::Msg(format!("config {}: {e}", config.display())))?,
                )?
            } else if id.starts_with("t5-11b/") {
                encoder_cuda::Umt5Config::t5_11b()
            } else if kind == "t5" {
                encoder_cuda::Umt5Config::t5_xxl()
            } else {
                encoder_cuda::Umt5Config::xxl()
            };
            Arc::from(encoder_cuda::open_umt5(
                id, tokenizer, model_dir, cfg, device, bf16,
            )?)
        }
        // The newer presets: architecture, template, taps and rows all
        // come from the kind (config.json beside the weights is read for
        // the T5 / CLIP kinds).
        other => Arc::from(encoder_cuda::open_kind(
            other, id, tokenizer, model_dir, device,
        )?),
    })
}

/// `ENCODER_IDS=a,b,…`: one worker serving several encoders, each from
/// `MODEL_DIR/<naming::dir_name(id)>/` with its tokenizer.json (and
/// config.json) beside the weights, through a `Residency`:
///
/// - `ENCODER_PRELOAD`: `all` (default), `none` or a list; loaded at boot,
///   in order, while they fit (the listener binds after them). The rest
///   load on their first request, evicting the least recently used.
/// - `ENCODER_GPU_GB=id=GB,…`: each id's device bytes (the placement's
///   estimate); otherwise the weights' size on disk, until measured.
/// - `GPU_BUDGET_GB`: what the resident encoders may take (default: 92 %
///   of the device less 1.5 GB for the context and activations).
/// - `ENCODER_PIN=a,…`: never evicted.
/// - `WEIGHTS_PLAN_BASE` (+ `WEIGHTS_TOKEN`): an id's weights are fetched
///   from `<base><id>` with weights-rs before its first load (files already
///   at their size are kept).
#[cfg(feature = "encoder")]
fn multi_encoder(
    ids: &str,
    model_dir: PathBuf,
    device: encoder_cuda::DeviceKind,
    bf16: bool,
) -> Result<Vec<Arc<dyn Encoder>>> {
    let mut presets = Vec::new();
    for id in ids.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let id = naming::canonical(id).to_string();
        let p = encoder_cuda::PRESETS
            .iter()
            .find(|p| p.id == id)
            .ok_or_else(|| Error::Msg(format!("ENCODER_IDS: unknown id {id}")))?;
        presets.push(*p);
    }
    let order: Vec<String> = presets.iter().map(|p| p.id.to_string()).collect();
    let list = |key: &str| -> Vec<String> {
        env_or(key, "")
            .split(',')
            .map(|s| naming::canonical(s.trim()).to_string())
            .filter(|s| !s.is_empty())
            .collect()
    };
    let estimates = residency::parse_estimates(&env_or("ENCODER_GPU_GB", ""))?;
    let cuda_index = match device {
        encoder_cuda::DeviceKind::Cuda(i) => Some(i),
        encoder_cuda::DeviceKind::Cpu => None,
    };
    let total = cuda_index
        .and_then(encoder_cuda::device_memory)
        .map(|(_, t)| t);
    let budget = match std::env::var("GPU_BUDGET_GB") {
        Ok(gb) => {
            (gb.parse::<f64>()
                .map_err(|_| Error::Msg(format!("GPU_BUDGET_GB {gb:?}")))?
                * 1e9) as u64
        }
        Err(_) => total.map_or(u64::MAX, |t| {
            ((t as f64 * 0.92) as u64).saturating_sub(1_500_000_000)
        }),
    };
    let kinds: HashMap<String, &'static str> =
        presets.iter().map(|p| (p.id.to_string(), p.kind)).collect();
    let open_dir = model_dir.clone();
    let res = residency::Residency::new(
        order.clone(),
        &estimates,
        &list("ENCODER_PIN"),
        budget,
        total,
        Box::new(move |id: &str| {
            let dir = open_dir.join(naming::dir_name(id));
            let kind = kinds
                .get(id)
                .ok_or_else(|| Error::UnknownEncoder(id.to_string()))?;
            open_cuda(
                id,
                kind,
                &dir,
                &dir.join("tokenizer.json"),
                None,
                device,
                bf16,
            )
        }),
        Box::new(move |id: &str| fetch_weights(id, &model_dir.join(naming::dir_name(id)))),
        Box::new(move || {
            cuda_index
                .and_then(encoder_cuda::device_memory)
                .map(|(f, _)| f)
        }),
    );
    let preload = match env_or("ENCODER_PRELOAD", "all").as_str() {
        "all" => order.clone(),
        "none" => Vec::new(),
        _ => list("ENCODER_PRELOAD"),
    };
    println!(
        "residency: {} encoders, budget {}, preloading {}",
        order.len(),
        if budget == u64::MAX {
            "unlimited".to_string()
        } else {
            format!("{:.1} GB", budget as f64 / 1e9)
        },
        preload.len()
    );
    for (id, why) in res.preload(&preload) {
        println!("residency: {id} not preloaded: {why}");
    }
    let _ = RESIDENCY.set(res.clone());
    Ok(presets
        .iter()
        .map(|p| {
            Arc::new(residency::Lazy::new(p.id, p.dim, p.max_tokens, res.clone()))
                as Arc<dyn Encoder>
        })
        .collect())
}

/// Make an id's weights local: with `WEIGHTS_PLAN_BASE` set, its plan is
/// fetched (once per process) and handed to weights-rs; returns the bytes
/// of its safetensors files in `dir`.
#[cfg(feature = "encoder")]
fn fetch_weights(id: &str, dir: &std::path::Path) -> Result<Option<u64>> {
    use std::process::Command;
    static FETCHED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let base = env_or("WEIGHTS_PLAN_BASE", "");
    let done = FETCHED
        .lock()
        .map(|f| f.iter().any(|d| d == id))
        .unwrap_or(false);
    if !base.is_empty() && !done {
        let token = std::env::var("WEIGHTS_TOKEN")
            .map_err(|_| Error::Msg("WEIGHTS_PLAN_BASE needs WEIGHTS_TOKEN".into()))?;
        std::fs::create_dir_all(dir)?;
        let plan = std::env::temp_dir().join(format!("plan-{}", naming::dir_name(id)));
        let header = format!("x-weights-token: {token}");
        let run = |cmd: &mut Command, what: &str| -> Result<()> {
            let status = cmd.status()?;
            if status.success() {
                Ok(())
            } else {
                Err(Error::Msg(format!("{what} for {id} failed: {status}")))
            }
        };
        run(
            Command::new("curl")
                .args(["-fsS", "--retry", "5", "--retry-all-errors", "-H"])
                .arg(&header)
                .arg("-o")
                .arg(&plan)
                .arg(format!("{base}{id}")),
            "the weights plan",
        )?;
        // A presigned plan (R2 URLs) is its own authorization: the token
        // goes only to the gateway's /_weights/obj/ URLs.
        let mut weights = Command::new("weights");
        weights.args(["-j", &env_or("WEIGHTS_JOBS", "32")]);
        if std::fs::read_to_string(&plan)?.contains("/_weights/obj/") {
            weights.arg("-H").arg(&header);
        }
        run(
            weights.arg("plan").arg(&plan).arg("--root").arg(dir),
            "weights-rs",
        )?;
        let _ = std::fs::remove_file(&plan);
        if let Ok(mut f) = FETCHED.lock() {
            f.push(id.to_string());
        }
    }
    let bytes: u64 = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0);
    Ok((bytes > 0).then_some(bytes))
}

fn build_encoders(backend: &str) -> Result<Vec<Arc<dyn Encoder>>> {
    match backend {
        "mock" => {
            let latency =
                Duration::from_millis(env_or("MOCK_LATENCY_MS", "400").parse().unwrap_or(400));
            #[allow(unused_mut)]
            let mut encoders = vec![
                Arc::new(MockEncoder::umt5(latency)) as Arc<dyn Encoder>,
                Arc::new(MockEncoder::new(
                    "t5-v1.1-xxl/default@v1",
                    4096,
                    512,
                    latency,
                )),
                Arc::new(MockEncoder::new(
                    "clip-vit-l-14/default@v1",
                    768,
                    77,
                    latency / 8,
                )),
                Arc::new(MockEncoder::new(
                    "qwen3-vl-32b/h3@v1",
                    5120,
                    1024,
                    latency * 4,
                )),
                Arc::new(MockEncoder::new(
                    "gemma-4-12b/ltx2.5@v1",
                    49 * 3840,
                    1024,
                    latency * 2,
                )),
            ];
            // Every other served id, with its real dim / token cap.
            #[cfg(feature = "encoder")]
            for p in encoder_cuda::PRESETS {
                if !encoders.iter().any(|e| e.id() == p.id) {
                    encoders.push(Arc::new(MockEncoder::new(
                        p.id,
                        p.dim,
                        p.max_tokens,
                        latency,
                    )));
                }
            }
            Ok(encoders)
        }
        "cuda" | "cpu" => {
            #[cfg(feature = "encoder")]
            {
                let model_dir = PathBuf::from(
                    std::env::var("MODEL_DIR")
                        .map_err(|_| Error::Msg("BACKEND=cuda needs MODEL_DIR".into()))?,
                );
                let device = encoder_cuda::DeviceKind::parse(&env_or(
                    "DEVICE",
                    if backend == "cpu" { "cpu" } else { "cuda" },
                ))?;
                let bf16 = env_or("DTYPE", "bf16") == "bf16";
                // ENCODER_IDS=a,b,…: one worker serving several encoders
                // (multi_encoder).
                let ids = env_or("ENCODER_IDS", "");
                if !ids.trim().is_empty() {
                    return multi_encoder(&ids, model_dir, device, bf16);
                }
                let tokenizer = PathBuf::from(env_or(
                    "TOKENIZER_PATH",
                    model_dir
                        .join("tokenizer.json")
                        .to_str()
                        .unwrap_or("tokenizer.json"),
                ));
                // ENCODER_KIND = a preset kind (encoder_cuda::PRESETS:
                // umt5, t5, qwen3vl, gemma4, gemma-3-12b, …); default from
                // the ENCODER_ID, else umt5.
                let kind = env_or("ENCODER_KIND", "");
                let kind = if kind.is_empty() {
                    let id = encoder_id_env("");
                    encoder_cuda::PRESETS
                        .iter()
                        .find(|p| p.id == id)
                        .map_or("umt5", |p| p.kind)
                        .to_string()
                } else {
                    kind
                };
                let default_id = match kind.as_str() {
                    "qwen3vl" => "qwen3-vl-32b/h3@v1",
                    "gemma4" => "gemma-4-12b/ltx2.5@v1",
                    "t5" => "t5-v1.1-xxl/default@v1",
                    "umt5" => "umt5-xxl/wan@v1",
                    other => encoder_cuda::presets::by_kind(other).map_or(other, |p| p.id),
                };
                let id = encoder_id_env(default_id);
                let config = std::env::var("CONFIG_PATH").ok().map(PathBuf::from);
                Ok(vec![open_cuda(
                    &id,
                    &kind,
                    &model_dir,
                    &tokenizer,
                    config.as_deref(),
                    device,
                    bf16,
                )?])
            }
            #[cfg(not(feature = "encoder"))]
            Err(Error::Msg(
                "BACKEND=cuda but binary built without the encoder feature".into(),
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
            "unknown BACKEND {other:?} (mock|cuda|cpu|tpu)"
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
    checkins: std::sync::atomic::AtomicU64,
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
        .unwrap_or_else(|| "umt5-xxl/wan@v1".to_string());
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
        checkins: std::sync::atomic::AtomicU64::new(0),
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

    // Path-based model routing: /{alias}/v1/... selects the encoder by
    // path (alias = id without "@version"); bare /v1/... uses the body
    // encoder_id or the server default. Query strings are ignored.
    let clean_path = path.split('?').next().unwrap_or("").to_string();
    let (path_encoder, route) = resolve_route(&clean_path);
    let route = route.as_str();

    match (method.as_str(), route) {
        // RunPod's load-balancing workers are probed at /ping; the server
        // listens only once its encoder is loaded, so it is ready.
        ("GET", "/ping") => send_json(&mut writer, 200, "{\"status\":\"ok\"}"),
        ("GET", "/health") | ("GET", "/") => {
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
        ("GET", "/v1/residency") => match RESIDENCY.get() {
            Some(r) => send_json(&mut writer, 200, &r.status_json()),
            None => send_json(
                &mut writer,
                404,
                "{\"error\":\"not a multi-encoder worker\"}",
            ),
        },
        ("GET", "/metrics") => {
            let mut body = app.service.metrics().to_json();
            body.insert_str(
                body.len() - 1,
                &format!(
                    ",\"checkins\":{}",
                    app.checkins.load(std::sync::atomic::Ordering::Relaxed)
                ),
            );
            send_json(&mut writer, 200, &body)
        }
        ("GET", "/v1/encoders") => {
            let items = app
                .service
                .encoder_info()
                .iter()
                .map(|(id, dim, max)| {
                    format!(
                        "{{\"encoder_id\":\"{}\",\"path\":\"/v1/{}\",\"dim\":{},\"max_tokens\":{}}}",
                        json::escape(id),
                        json::escape(id),
                        dim,
                        max
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            send_json(&mut writer, 200, &format!("{{\"encoders\":[{}]}}", items))
        }
        ("POST", "/v1/checkin") => {
            if !authorized {
                return send_json(&mut writer, 401, "{\"error\":\"unauthorized\"}");
            }
            let req = json::parse_object(&String::from_utf8_lossy(&body)).unwrap_or_default();
            let encoder_id = path_encoder
                .clone()
                .unwrap_or_else(|| match req.get("encoder_id") {
                    Some(Value::Str(s)) => naming::canonical(s).to_string(),
                    _ => app.default_encoder.clone(),
                });
            let client = match req.get("client") {
                Some(Value::Str(s)) => s.clone(),
                _ => "unknown".to_string(),
            };
            match app
                .service
                .encoder_info()
                .into_iter()
                .find(|(id, _, _)| *id == encoder_id)
            {
                Some((id, dim, max)) => {
                    app.checkins
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    send_json(
                        &mut writer,
                        200,
                        &format!(
                            "{{\"status\":\"ok\",\"client\":\"{}\",\"encoder_id\":\"{}\",\
                             \"path\":\"/v1/{}\",\"dim\":{},\"max_tokens\":{},\
                             \"backend\":\"{}\",\"use_by_default\":true}}",
                            json::escape(&client),
                            json::escape(&id),
                            json::escape(&id),
                            dim,
                            max,
                            json::escape(&app.backend)
                        ),
                    )
                }
                None => send_json(
                    &mut writer,
                    404,
                    &format!(
                        "{{\"error\":\"unknown encoder {}\",\"use_by_default\":false}}",
                        json::escape(&encoder_id)
                    ),
                ),
            }
        }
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
            let body_encoder = match req.get("encoder_id") {
                Some(Value::Str(s)) => Some(naming::canonical(s).to_string()),
                _ => None,
            };
            if let (Some(p), Some(b)) = (&path_encoder, &body_encoder) {
                if p != b {
                    return send_json(
                        &mut writer,
                        400,
                        "{\"error\":\"path encoder and body encoder_id disagree\"}",
                    );
                }
            }
            let encoder_id = path_encoder
                .clone()
                .or(body_encoder)
                .unwrap_or_else(|| app.default_encoder.clone());
            let tenant = match req.get("tenant") {
                Some(Value::Str(s)) => s.clone(),
                _ => "default".to_string(),
            };
            if route == "/v1/prefetch" {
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

/// Split a request path into the encoder it names and the route under it
/// (`encoder_core::naming::split_path`: `/v1/{model}/{recipe}@vN/encode`,
/// or a legacy `/{alias}/v1/encode`); otherwise the path is returned
/// unchanged with no path encoder.
fn resolve_route(path: &str) -> (Option<String>, String) {
    match naming::split_path(path) {
        Some((id, route)) => (Some(id), route),
        None => (None, path.to_string()),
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
