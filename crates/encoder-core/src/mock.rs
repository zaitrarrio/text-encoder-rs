//! Deterministic mock encoder with realistic shapes and simulated latency,
//! so the whole system (cache, single-flight, micro-batching, wire format,
//! client, deployment) can be exercised without a GPU.

use crate::sha256::sha256;
use crate::{Embedding, Encoder, Result};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

pub struct MockEncoder {
    id: String,
    dim: usize,
    max_tokens: usize,
    latency: Duration,
    pub batch_calls: AtomicUsize,
    pub prompts_encoded: AtomicUsize,
}

impl MockEncoder {
    pub fn new(id: impl Into<String>, dim: usize, max_tokens: usize, latency: Duration) -> Self {
        Self {
            id: id.into(),
            dim,
            max_tokens,
            latency,
            batch_calls: AtomicUsize::new(0),
            prompts_encoded: AtomicUsize::new(0),
        }
    }

    pub fn umt5(latency: Duration) -> Self {
        Self::new("umt5-xxl/wan@v1", 4096, 512, latency)
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// xoshiro-ish PRNG seeded per prompt; deterministic across runs/platforms.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        // uniform in [-1, 1), scaled to embedding-like magnitude
        let v = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (v * 2.0 - 1.0) * 0.5
    }
}

impl Encoder for MockEncoder {
    fn id(&self) -> &str {
        &self.id
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        let mut ids: Vec<u32> = prompt
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| crc32(w.as_bytes()) % 250_000 + 3)
            .collect();
        ids.push(1); // EOS
        ids.truncate(self.max_tokens);
        Ok(ids)
    }

    fn encode_batch(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        self.prompts_encoded
            .fetch_add(batch.len(), Ordering::Relaxed);
        if !self.latency.is_zero() {
            // Batching amortizes the fixed weight-read cost:
            // batch of N costs latency * (0.4 + 0.6*sqrt(N)).
            let factor = 0.4 + 0.6 * (batch.len() as f64).sqrt();
            std::thread::sleep(self.latency.mul_f64(factor));
        }
        let mut out = Vec::with_capacity(batch.len());
        for ids in batch {
            let seed_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
            let digest = sha256(&seed_bytes);
            let seed = u64::from_le_bytes(digest[..8].try_into().unwrap()) | 1;
            let mut rng = Rng(seed);
            let data: Vec<f32> = (0..ids.len() * self.dim).map(|_| rng.next_f32()).collect();
            out.push(Embedding::new(ids.len(), self.dim, data)?);
        }
        Ok(out)
    }
}
