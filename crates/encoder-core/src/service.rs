//! Encoder service core: cache lookup, single-flight, micro-batching.
//!
//! Request flow for a prompt:
//!   1. cache GET (Redis / memory)     -> hit: return blob (~ms)
//!   2. single-flight check            -> same prompt already encoding:
//!      wait on that flight (coalesced)
//!   3. micro-batch queue              -> collect for batch_window or
//!      max_batch, group by encoder id,
//!      one batched forward per encoder
//!   4. return embedding directly to waiters; write through to cache async.
//!      The flight entry is retained until the cache write lands, so
//!      arrivals during the write coalesce onto the finished flight instead
//!      of re-encoding.
//!
//! Cache key is derived from the exact prompt text + versioned encoder id +
//! tenant, so any DiT worker can compute it and check Redis itself without
//! shipping a tokenizer.

use crate::cache::SharedCache;
use crate::format::{pack_embedding, peek_header, Dtype};
use crate::sha256::sha256_hex;
use crate::{Encoder, Error, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The shared-cache key. Legacy ids name the same embeddings as their
/// current ids (`naming::canonical`), so both read the same entry.
pub fn cache_key(encoder_id: &str, tenant: &str, prompt: &str) -> String {
    let encoder_id = crate::naming::canonical(encoder_id);
    format!(
        "emb:{tenant}:{encoder_id}:{}",
        sha256_hex(prompt.as_bytes())
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Hit,
    Miss,
    Coalesced,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Hit => "hit",
            Source::Miss => "miss",
            Source::Coalesced => "coalesced",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodeResult {
    pub blob: Vec<u8>,
    pub key: String,
    pub source: Source,
    pub tokens: usize,
    pub dim: usize,
    pub encode_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ServiceConfig {
    pub batch_window: Duration,
    pub max_batch: usize,
    pub ttl: Duration,
    pub dtype: Dtype,
}

impl Default for ServiceConfig {
    fn default() -> Self {
        Self {
            batch_window: Duration::from_millis(10),
            max_batch: 32,
            ttl: Duration::from_secs(3600),
            dtype: Dtype::Bf16,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct Metrics {
    pub hits: u64,
    pub misses: u64,
    pub coalesced: u64,
    pub prefetches: u64,
    pub batches: u64,
    pub encoded_prompts: u64,
    pub errors: u64,
    pub hit_ms_total: f64,
    pub miss_ms_total: f64,
    /// Jobs waiting in the micro-batch queue (autoscaling signal).
    pub queue_depth: u64,
    /// Distinct prompts currently encoding or writing through.
    pub in_flight: u64,
    /// 1 while a batched forward is running on the accelerator.
    pub encoding: u64,
}

impl Metrics {
    pub fn to_json(&self) -> String {
        let total = self.hits + self.misses + self.coalesced;
        let hit_rate = if total > 0 {
            self.hits as f64 / total as f64
        } else {
            0.0
        };
        let avg_hit = if self.hits > 0 {
            self.hit_ms_total / self.hits as f64
        } else {
            0.0
        };
        let avg_miss = if self.misses > 0 {
            self.miss_ms_total / self.misses as f64
        } else {
            0.0
        };
        let avg_batch = if self.batches > 0 {
            self.encoded_prompts as f64 / self.batches as f64
        } else {
            0.0
        };
        format!(
            "{{\"hits\":{},\"misses\":{},\"coalesced\":{},\"prefetches\":{},\"batches\":{},\
             \"encoded_prompts\":{},\"errors\":{},\"requests\":{},\"hit_rate\":{:.4},\
             \"avg_hit_ms\":{:.3},\"avg_miss_ms\":{:.2},\"avg_batch_size\":{:.2},\
             \"queue_depth\":{},\"in_flight\":{},\"encoding\":{}}}",
            self.hits,
            self.misses,
            self.coalesced,
            self.prefetches,
            self.batches,
            self.encoded_prompts,
            self.errors,
            total,
            hit_rate,
            avg_hit,
            avg_miss,
            avg_batch,
            self.queue_depth,
            self.in_flight,
            self.encoding
        )
    }
}

struct Flight {
    state: Mutex<Option<std::result::Result<EncodeResult, String>>>,
    done: Condvar,
}

impl Flight {
    fn new() -> Self {
        Self {
            state: Mutex::new(None),
            done: Condvar::new(),
        }
    }
    fn complete(&self, result: std::result::Result<EncodeResult, String>) {
        *self.state.lock().unwrap() = Some(result);
        self.done.notify_all();
    }
    fn wait(&self) -> std::result::Result<EncodeResult, String> {
        let mut state = self.state.lock().unwrap();
        loop {
            if let Some(r) = &*state {
                return r.clone();
            }
            state = self.done.wait(state).unwrap();
        }
    }
}

struct Job {
    key: String,
    encoder_id: String,
    token_ids: Vec<u32>,
    flight: Arc<Flight>,
}

pub struct EncoderService {
    encoders: HashMap<String, Arc<dyn Encoder>>,
    cache: SharedCache,
    config: ServiceConfig,
    flights: Arc<Mutex<HashMap<String, Arc<Flight>>>>,
    queue: Sender<Job>,
    metrics: Arc<Mutex<Metrics>>,
    queued: Arc<AtomicU64>,
    encoding: Arc<AtomicBool>,
}

impl EncoderService {
    pub fn new(
        encoders: Vec<Arc<dyn Encoder>>,
        cache: SharedCache,
        config: ServiceConfig,
    ) -> Arc<Self> {
        let encoders: HashMap<String, Arc<dyn Encoder>> = encoders
            .into_iter()
            .map(|e| (e.id().to_string(), e))
            .collect();
        let (tx, rx) = channel::<Job>();
        let service = Arc::new(Self {
            encoders,
            cache,
            config,
            flights: Arc::new(Mutex::new(HashMap::new())),
            queue: tx,
            metrics: Arc::new(Mutex::new(Metrics::default())),
            queued: Arc::new(AtomicU64::new(0)),
            encoding: Arc::new(AtomicBool::new(false)),
        });
        let worker = service.clone();
        std::thread::Builder::new()
            .name("encoder-batcher".into())
            .spawn(move || worker.batch_loop(rx))
            .expect("spawn batcher");
        service
    }

    /// (id, dim, max_tokens) for every registered encoder.
    pub fn encoder_info(&self) -> Vec<(String, usize, usize)> {
        let mut info: Vec<_> = self
            .encoders
            .values()
            .map(|e| (e.id().to_string(), e.dim(), e.max_tokens()))
            .collect();
        info.sort();
        info
    }

    pub fn encoder_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.encoders.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn metrics(&self) -> Metrics {
        let mut m = self.metrics.lock().unwrap().clone();
        m.queue_depth = self.queued.load(Ordering::Relaxed);
        m.in_flight = self.flights.lock().unwrap().len() as u64;
        m.encoding = self.encoding.load(Ordering::Relaxed) as u64;
        m
    }

    pub fn get_or_encode(
        &self,
        prompt: &str,
        encoder_id: &str,
        tenant: &str,
    ) -> Result<EncodeResult> {
        let encoder = self
            .encoders
            .get(encoder_id)
            .ok_or_else(|| Error::UnknownEncoder(encoder_id.to_string()))?;
        let start = Instant::now();
        let key = cache_key(encoder_id, tenant, prompt);

        if let Some(blob) = self.cache.get(&key)? {
            let meta = peek_header(&blob)?;
            let total_ms = start.elapsed().as_secs_f64() * 1000.0;
            let mut m = self.metrics.lock().unwrap();
            m.hits += 1;
            m.hit_ms_total += total_ms;
            return Ok(EncodeResult {
                blob,
                key,
                source: Source::Hit,
                tokens: meta.tokens,
                dim: meta.dim,
                encode_ms: 0.0,
                total_ms,
            });
        }

        let (flight, leader) = {
            let mut flights = self.flights.lock().unwrap();
            match flights.get(&key) {
                Some(f) => (f.clone(), false),
                None => {
                    let f = Arc::new(Flight::new());
                    flights.insert(key.clone(), f.clone());
                    (f, true)
                }
            }
        };
        if leader {
            self.metrics.lock().unwrap().misses += 1;
            let token_ids = encoder.tokenize(prompt)?;
            self.queued.fetch_add(1, Ordering::Relaxed);
            self.queue
                .send(Job {
                    key: key.clone(),
                    encoder_id: encoder_id.to_string(),
                    token_ids,
                    flight: flight.clone(),
                })
                .map_err(|_| Error::Msg("batcher thread died".into()))?;
        } else {
            self.metrics.lock().unwrap().coalesced += 1;
        }

        let result = flight.wait().map_err(Error::Msg)?;
        let total_ms = start.elapsed().as_secs_f64() * 1000.0;
        if leader {
            self.metrics.lock().unwrap().miss_ms_total += total_ms;
            Ok(EncodeResult { total_ms, ..result })
        } else {
            Ok(EncodeResult {
                source: Source::Coalesced,
                total_ms,
                ..result
            })
        }
    }

    /// Warm the cache without blocking. Call at prompt submission, while the
    /// job is still queued for a DiT slot, and encoding latency is hidden.
    pub fn prefetch(
        self: &Arc<Self>,
        prompt: &str,
        encoder_id: &str,
        tenant: &str,
    ) -> Result<(String, &'static str)> {
        if !self.encoders.contains_key(encoder_id) {
            return Err(Error::UnknownEncoder(encoder_id.to_string()));
        }
        let key = cache_key(encoder_id, tenant, prompt);
        self.metrics.lock().unwrap().prefetches += 1;
        if self.cache.get(&key)?.is_some() {
            return Ok((key, "hit"));
        }
        let service = self.clone();
        let (prompt, encoder_id, tenant) = (
            prompt.to_string(),
            encoder_id.to_string(),
            tenant.to_string(),
        );
        std::thread::spawn(move || {
            if service
                .get_or_encode(&prompt, &encoder_id, &tenant)
                .is_err()
            {
                service.metrics.lock().unwrap().errors += 1;
            }
        });
        Ok((key, "queued"))
    }

    fn batch_loop(self: Arc<Self>, rx: Receiver<Job>) {
        while let Ok(first) = rx.recv() {
            let mut jobs = vec![first];
            let deadline = Instant::now() + self.config.batch_window;
            while jobs.len() < self.config.max_batch {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                match rx.recv_timeout(remaining) {
                    Ok(job) => jobs.push(job),
                    Err(_) => break,
                }
            }
            self.queued.fetch_sub(jobs.len() as u64, Ordering::Relaxed);
            self.run_batch(jobs);
        }
    }

    fn run_batch(self: &Arc<Self>, jobs: Vec<Job>) {
        let mut by_encoder: HashMap<String, Vec<Job>> = HashMap::new();
        for job in jobs {
            by_encoder
                .entry(job.encoder_id.clone())
                .or_default()
                .push(job);
        }
        for (encoder_id, group) in by_encoder {
            let Some(encoder) = self.encoders.get(&encoder_id) else {
                continue;
            };
            let batch: Vec<Vec<u32>> = group.iter().map(|j| j.token_ids.clone()).collect();
            let t0 = Instant::now();
            self.encoding.store(true, Ordering::Relaxed);
            let encoded = encoder.encode_batch(&batch);
            self.encoding.store(false, Ordering::Relaxed);
            match encoded {
                Ok(embeddings) => {
                    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    {
                        let mut m = self.metrics.lock().unwrap();
                        m.batches += 1;
                        m.encoded_prompts += group.len() as u64;
                    }
                    for (job, emb) in group.into_iter().zip(embeddings) {
                        let blob = pack_embedding(&emb, self.config.dtype);
                        let result = EncodeResult {
                            blob,
                            key: job.key.clone(),
                            source: Source::Miss,
                            tokens: emb.tokens,
                            dim: emb.dim,
                            encode_ms,
                            total_ms: encode_ms,
                        };
                        job.flight.complete(Ok(result));
                        // Write through async; flight retained until the
                        // write lands so late arrivals coalesce.
                        let service = self.clone();
                        std::thread::spawn(move || {
                            let blob = job.flight.wait().map(|r| r.blob).unwrap_or_default();
                            if service
                                .cache
                                .set(&job.key, &blob, service.config.ttl)
                                .is_err()
                            {
                                service.metrics.lock().unwrap().errors += 1;
                            }
                            service.flights.lock().unwrap().remove(&job.key);
                        });
                    }
                }
                Err(e) => {
                    self.metrics.lock().unwrap().errors += 1;
                    for job in group {
                        job.flight.complete(Err(e.to_string()));
                        self.flights.lock().unwrap().remove(&job.key);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::MemoryCache;
    use crate::mock::MockEncoder;
    use std::sync::atomic::Ordering;

    fn make_service(
        latency_ms: u64,
        batch_window_ms: u64,
    ) -> (Arc<EncoderService>, Arc<MockEncoder>) {
        let mock = Arc::new(MockEncoder::umt5(Duration::from_millis(latency_ms)));
        let clip = Arc::new(MockEncoder::new(
            "clip-vit-l-14/default@v1",
            768,
            77,
            Duration::from_millis(5),
        ));
        let service = EncoderService::new(
            vec![mock.clone() as Arc<dyn Encoder>, clip as Arc<dyn Encoder>],
            Arc::new(MemoryCache::default()),
            ServiceConfig {
                batch_window: Duration::from_millis(batch_window_ms),
                ..Default::default()
            },
        );
        (service, mock)
    }

    #[test]
    fn cache_hit_skips_encode() {
        let (service, mock) = make_service(30, 10);
        let first = service
            .get_or_encode("a red fox in a meadow", "umt5-xxl/wan@v1", "default")
            .unwrap();
        assert_eq!(first.source, Source::Miss);
        assert_eq!(first.dim, 4096);
        std::thread::sleep(Duration::from_millis(50));
        let second = service
            .get_or_encode("a red fox in a meadow", "umt5-xxl/wan@v1", "default")
            .unwrap();
        assert_eq!(second.source, Source::Hit);
        assert_eq!(second.blob, first.blob);
        assert_eq!(mock.prompts_encoded.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn single_flight_coalesces_duplicates() {
        let (service, mock) = make_service(80, 10);
        let barrier = Arc::new(std::sync::Barrier::new(16));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let (s, b) = (service.clone(), barrier.clone());
            handles.push(std::thread::spawn(move || {
                b.wait();
                s.get_or_encode(
                    "same prompt from every worker",
                    "umt5-xxl/wan@v1",
                    "default",
                )
                .unwrap()
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(mock.prompts_encoded.load(Ordering::Relaxed), 1);
        assert!(results.iter().all(|r| r.blob == results[0].blob));
        assert_eq!(
            results.iter().filter(|r| r.source == Source::Miss).count(),
            1
        );
    }

    #[test]
    fn micro_batching_groups_unique_prompts() {
        let (service, mock) = make_service(50, 40);
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for i in 0..8 {
            let (s, b) = (service.clone(), barrier.clone());
            handles.push(std::thread::spawn(move || {
                b.wait();
                s.get_or_encode(
                    &format!("unique prompt number {i} with words"),
                    "umt5-xxl/wan@v1",
                    "default",
                )
                .unwrap()
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(mock.prompts_encoded.load(Ordering::Relaxed), 8);
        assert!(
            mock.batch_calls.load(Ordering::Relaxed) <= 2,
            "one batched forward, not eight"
        );
    }

    #[test]
    fn encoders_and_tenants_namespaced() {
        let (service, mock) = make_service(10, 5);
        let wan = service
            .get_or_encode("a castle on a hill", "umt5-xxl/wan@v1", "default")
            .unwrap();
        let clip = service
            .get_or_encode("a castle on a hill", "clip-vit-l-14/default@v1", "default")
            .unwrap();
        assert_eq!((wan.dim, clip.dim), (4096, 768));
        assert_ne!(wan.key, clip.key);
        std::thread::sleep(Duration::from_millis(30));
        let other_tenant = service
            .get_or_encode("a castle on a hill", "umt5-xxl/wan@v1", "bob")
            .unwrap();
        assert_eq!(
            other_tenant.source,
            Source::Miss,
            "no cross-tenant cache sharing"
        );
        assert_eq!(mock.prompts_encoded.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn prefetch_warms_cache() {
        let (service, _) = make_service(40, 5);
        let (_, status) = service
            .prefetch("prefetched prompt words here", "umt5-xxl/wan@v1", "default")
            .unwrap();
        assert_eq!(status, "queued");
        std::thread::sleep(Duration::from_millis(300));
        let result = service
            .get_or_encode("prefetched prompt words here", "umt5-xxl/wan@v1", "default")
            .unwrap();
        assert_eq!(result.source, Source::Hit);
    }

    #[test]
    fn unknown_encoder_rejected() {
        let (service, _) = make_service(1, 1);
        assert!(matches!(
            service.get_or_encode("hello", "nope@v9", "default"),
            Err(Error::UnknownEncoder(_))
        ));
    }
}
