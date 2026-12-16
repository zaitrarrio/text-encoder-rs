//! Benchmark: simulate a fleet of DiT workers against the encoder service.
//!
//!   cargo run --release --bin bench -- --workers 20 --jobs 200 --pool 40 --latency-ms 50
//!
//! --pool is the number of distinct prompts jobs draw from; a small pool
//! models gallery prompts / retries / seed sweeps, pool >= jobs is the
//! all-unique worst case. --latency-ms is the simulated single-prompt GPU
//! encode time (real UMT5-XXL warm on GPU is roughly 200-800ms).

use encoder_core::{Encoder, EncoderService, MemoryCache, MockEncoder, ServiceConfig, Source};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn arg(name: &str, default: f64) -> f64 {
    let args: Vec<String> = std::env::args().collect();
    for w in args.windows(2) {
        if w[0] == name {
            return w[1].parse().unwrap_or(default);
        }
    }
    default
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn pct(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((p / 100.0) * v.len() as f64) as usize % v.len()]
}

fn main() {
    let workers = arg("--workers", 20.0) as usize;
    let jobs_n = arg("--jobs", 200.0) as usize;
    let pool_n = arg("--pool", 40.0) as usize;
    let latency_ms = arg("--latency-ms", 50.0);
    let batch_window_ms = arg("--batch-window-ms", 10.0) as u64;

    const WORDS: &[&str] = &[
        "a",
        "red",
        "fox",
        "green",
        "meadow",
        "dawn",
        "cinematic",
        "light",
        "rain",
        "city",
        "ocean",
        "waves",
        "mountain",
        "drone",
        "shot",
        "portrait",
        "neon",
        "street",
        "market",
    ];
    let mut rng = Rng(7);
    let pool: Vec<String> = (0..pool_n)
        .map(|_| {
            let n = 8 + rng.below(33);
            (0..n)
                .map(|_| WORDS[rng.below(WORDS.len())])
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    let jobs: Vec<String> = (0..jobs_n)
        .map(|_| pool[rng.below(pool.len())].clone())
        .collect();

    let service = EncoderService::new(
        vec![Arc::new(MockEncoder::umt5(Duration::from_secs_f64(
            latency_ms / 1000.0,
        ))) as Arc<dyn Encoder>],
        Arc::new(MemoryCache::default()),
        ServiceConfig {
            batch_window: Duration::from_millis(batch_window_ms),
            ..Default::default()
        },
    );
    let queue = Arc::new(Mutex::new(jobs.into_iter()));
    let results: Arc<Mutex<Vec<(Source, f64, usize)>>> = Arc::new(Mutex::new(Vec::new()));
    let start = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..workers {
        let (service, queue, results) = (service.clone(), queue.clone(), results.clone());
        handles.push(std::thread::spawn(move || loop {
            let prompt = queue.lock().unwrap().next();
            let Some(prompt) = prompt else { return };
            let t0 = Instant::now();
            let r = service
                .get_or_encode(&prompt, "umt5-xxl/wan@v1", "default")
                .unwrap();
            results.lock().unwrap().push((
                r.source,
                t0.elapsed().as_secs_f64() * 1000.0,
                r.blob.len(),
            ));
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let wall = start.elapsed().as_secs_f64();
    let results = results.lock().unwrap();
    let m = service.metrics();
    println!(
        "workers={workers} jobs={jobs_n} distinct_prompts<={pool_n} simulated_encode={latency_ms:.0}ms batch_window={batch_window_ms}ms"
    );
    println!(
        "wall {wall:.2}s  throughput {:.1} jobs/s  hit_rate {:.0}%  encodes {} in {} batches (avg {:.2})",
        jobs_n as f64 / wall,
        if m.hits + m.misses + m.coalesced > 0 {
            m.hits as f64 / (m.hits + m.misses + m.coalesced) as f64 * 100.0
        } else {
            0.0
        },
        m.encoded_prompts,
        m.batches,
        if m.batches > 0 { m.encoded_prompts as f64 / m.batches as f64 } else { 0.0 }
    );
    for (source, label) in [
        (Source::Hit, "hit"),
        (Source::Coalesced, "coalesced"),
        (Source::Miss, "miss"),
    ] {
        let vals: Vec<f64> = results
            .iter()
            .filter(|r| r.0 == source)
            .map(|r| r.1)
            .collect();
        if !vals.is_empty() {
            println!(
                "  {label:>9}: n={:<4} p50 {:7.2}ms  p95 {:7.2}ms  mean {:7.2}ms",
                vals.len(),
                pct(&vals, 50.0),
                pct(&vals, 95.0),
                vals.iter().sum::<f64>() / vals.len() as f64
            );
        }
    }
    let avg_blob = results.iter().map(|r| r.2 as f64).sum::<f64>() / results.len() as f64;
    println!(
        "avg embedding blob {:.0} KiB (~{:.1}ms on 1 GbE, {:.2}ms on 10 GbE)",
        avg_blob / 1024.0,
        avg_blob * 8.0 / 1e6,
        avg_blob * 8.0 / 1e7
    );
}
