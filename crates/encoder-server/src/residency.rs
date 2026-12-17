//! Which encoders are on the GPU: one worker serves several encoder ids,
//! more than its card holds at once, and loads each on its first request.
//!
//! Every id has a byte cost (the placement's estimate from the weights'
//! headers, `ENCODER_GPU_GB`, replaced by the measured device-memory drop
//! once it has loaded). Loading an id evicts the least recently used
//! resident ids (never pinned ones) until the resident costs plus its own
//! fit the budget, waits for requests still holding an evicted encoder to
//! finish, then opens it. Loads run one at a time; a request for an id that
//! is loading waits for that load. `Lazy` is the `Encoder` the service sees:
//! it resolves the resident encoder on every call.

use encoder_core::{json, Embedding, Encoder, Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

pub type Open = Box<dyn Fn(&str) -> Result<Arc<dyn Encoder>> + Send + Sync>;
pub type Fetch = Box<dyn Fn(&str) -> Result<Option<u64>> + Send + Sync>;
pub type Free = Box<dyn Fn() -> Option<u64> + Send + Sync>;

/// How long a load waits for in-flight requests on the encoders it evicted.
const DRAIN: Duration = Duration::from_secs(120);

#[derive(Default)]
struct Slot {
    enc: Option<Arc<dyn Encoder>>,
    loading: bool,
    /// Bytes the placement estimated (or the weights' size on disk).
    estimate: Option<u64>,
    /// Device memory the last load took.
    measured: Option<u64>,
    pinned: bool,
    last_used: Option<Instant>,
    loads: u32,
    evictions: u32,
    last_load_s: Option<f64>,
    last_fetch_s: Option<f64>,
    error: Option<String>,
}

impl Slot {
    fn cost(&self) -> u64 {
        self.measured.or(self.estimate).unwrap_or(0)
    }
}

pub struct Residency {
    order: Vec<String>,
    slots: Mutex<HashMap<String, Slot>>,
    changed: Condvar,
    loading: Mutex<()>,
    budget: u64,
    total: Option<u64>,
    open: Open,
    fetch: Fetch,
    free: Free,
    started: Instant,
}

impl Residency {
    /// `ids` in serving order; `estimates` in bytes; `budget` the bytes the
    /// resident encoders may take (`u64::MAX`: no limit); `total` the
    /// device's memory, for the status. `fetch` makes an id's weights local
    /// and returns their size on disk when it knows it.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ids: Vec<String>,
        estimates: &HashMap<String, u64>,
        pinned: &[String],
        budget: u64,
        total: Option<u64>,
        open: Open,
        fetch: Fetch,
        free: Free,
    ) -> Arc<Self> {
        let slots = ids
            .iter()
            .map(|id| {
                let slot = Slot {
                    estimate: estimates.get(id).copied(),
                    pinned: pinned.contains(id),
                    ..Slot::default()
                };
                (id.clone(), slot)
            })
            .collect();
        Arc::new(Self {
            order: ids,
            slots: Mutex::new(slots),
            changed: Condvar::new(),
            loading: Mutex::new(()),
            budget,
            total,
            open,
            fetch,
            free,
            started: Instant::now(),
        })
    }

    #[cfg(test)]
    pub fn ids(&self) -> &[String] {
        &self.order
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Slot>> {
        self.slots.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Load the ids that fit beside what is resident, in order, without
    /// evicting anything (boot). Returns the ids it could not load.
    pub fn preload(&self, ids: &[String]) -> Vec<(String, String)> {
        let mut skipped = Vec::new();
        for id in ids {
            let fits = {
                let st = self.lock();
                let used: u64 = st
                    .values()
                    .filter(|s| s.enc.is_some())
                    .map(Slot::cost)
                    .sum();
                let need = st.get(id).map(Slot::cost).unwrap_or(0);
                used.saturating_add(need) <= self.budget
            };
            if !fits {
                skipped.push((id.clone(), "does not fit beside the others".into()));
                continue;
            }
            if let Err(e) = self.get(id) {
                skipped.push((id.clone(), e.to_string()));
            }
        }
        skipped
    }

    /// The resident encoder for `id`, loading it first if it is not.
    pub fn get(&self, id: &str) -> Result<Arc<dyn Encoder>> {
        let mut st = self.lock();
        loop {
            let slot = st
                .get_mut(id)
                .ok_or_else(|| Error::UnknownEncoder(id.to_string()))?;
            if let Some(enc) = &slot.enc {
                slot.last_used = Some(Instant::now());
                return Ok(enc.clone());
            }
            if slot.loading {
                st = self.changed.wait(st).unwrap_or_else(|p| p.into_inner());
                continue;
            }
            slot.loading = true;
            break;
        }
        drop(st);
        let result = self.load(id);
        let mut st = self.lock();
        let slot = st.get_mut(id).expect("slot exists");
        slot.loading = false;
        let out = match result {
            Ok((enc, secs, measured)) => {
                slot.enc = Some(enc.clone());
                slot.loads += 1;
                slot.last_load_s = Some(secs);
                slot.last_used = Some(Instant::now());
                slot.error = None;
                // A drop well below the estimate means memory freed during
                // the load (an evicted encoder's), not this encoder's size.
                match (measured, slot.estimate) {
                    (Some(m), Some(e)) if m < e / 4 => {
                        println!("residency: ignoring {id}'s measured {m} bytes (estimate {e})")
                    }
                    (Some(_), _) => slot.measured = measured,
                    _ => {}
                }
                Ok(enc)
            }
            Err(e) => {
                slot.error = Some(e.to_string());
                Err(e)
            }
        };
        self.changed.notify_all();
        out
    }

    fn load(&self, id: &str) -> Result<(Arc<dyn Encoder>, f64, Option<u64>)> {
        let _one = self.loading.lock().unwrap_or_else(|p| p.into_inner());
        let fetched = Instant::now();
        let disk = (self.fetch)(id)?;
        let fetch_s = fetched.elapsed().as_secs_f64();
        let mut drained: Vec<(String, Weak<dyn Encoder>)> = Vec::new();
        {
            let mut st = self.lock();
            if let Some(slot) = st.get_mut(id) {
                slot.last_fetch_s = Some(fetch_s);
                if slot.estimate.is_none() {
                    slot.estimate = disk;
                }
            }
            let need = st.get(id).map(Slot::cost).unwrap_or(0);
            loop {
                let used: u64 = st
                    .iter()
                    .filter(|(k, s)| k.as_str() != id && s.enc.is_some())
                    .map(|(_, s)| s.cost())
                    .sum();
                if used.saturating_add(need) <= self.budget {
                    break;
                }
                let victim = st
                    .iter()
                    .filter(|(k, s)| k.as_str() != id && s.enc.is_some() && !s.pinned)
                    .min_by_key(|(_, s)| s.last_used)
                    .map(|(k, _)| k.clone());
                let Some(victim) = victim else { break };
                let slot = st.get_mut(&victim).expect("victim exists");
                if let Some(enc) = slot.enc.take() {
                    drained.push((victim.clone(), Arc::downgrade(&enc)));
                }
                slot.evictions += 1;
                println!("residency: evicted {victim} to load {id}");
            }
        }
        let deadline = Instant::now() + DRAIN;
        while drained.iter().any(|(_, w)| w.strong_count() > 0) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        for (victim, w) in &drained {
            if w.strong_count() > 0 {
                println!(
                    "residency: {victim} still in use after {} s",
                    DRAIN.as_secs()
                );
            }
        }
        let before = (self.free)();
        let started = Instant::now();
        let enc = (self.open)(id)?;
        let secs = started.elapsed().as_secs_f64();
        let measured = before.zip((self.free)()).map(|(b, a)| b.saturating_sub(a));
        println!(
            "residency: loaded {id} in {secs:.1} s (fetch {fetch_s:.1} s){}",
            measured.map_or(String::new(), |m| format!(
                ", {:.2} GB on the device",
                m as f64 / 1e9
            ))
        );
        Ok((enc, secs, measured))
    }

    /// `GET /v1/residency`.
    pub fn status_json(&self) -> String {
        let st = self.lock();
        let now = Instant::now();
        let used: u64 = st
            .values()
            .filter(|s| s.enc.is_some())
            .map(Slot::cost)
            .sum();
        let opt = |v: Option<u64>| v.map_or("null".to_string(), |v| v.to_string());
        let optf = |v: Option<f64>| v.map_or("null".to_string(), |v| format!("{v:.2}"));
        let items = self
            .order
            .iter()
            .map(|id| {
                let s = &st[id];
                let state = if s.enc.is_some() {
                    "resident"
                } else if s.loading {
                    "loading"
                } else {
                    "cold"
                };
                format!(
                    "{{\"encoder_id\":\"{}\",\"state\":\"{state}\",\"pinned\":{},\
                     \"estimate_bytes\":{},\"measured_bytes\":{},\"loads\":{},\"evictions\":{},\
                     \"last_load_s\":{},\"last_fetch_s\":{},\"idle_s\":{},\"error\":{}}}",
                    json::escape(id),
                    s.pinned,
                    opt(s.estimate),
                    opt(s.measured),
                    s.loads,
                    s.evictions,
                    optf(s.last_load_s),
                    optf(s.last_fetch_s),
                    optf(s.last_used.map(|t| now.duration_since(t).as_secs_f64())),
                    s.error
                        .as_ref()
                        .map_or("null".to_string(), |e| format!("\"{}\"", json::escape(e))),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let budget = if self.budget == u64::MAX {
            "null".to_string()
        } else {
            self.budget.to_string()
        };
        format!(
            "{{\"uptime_s\":{:.0},\"device_total_bytes\":{},\"device_free_bytes\":{},\
             \"budget_bytes\":{budget},\"resident_bytes\":{used},\"encoders\":[{items}]}}",
            now.duration_since(self.started).as_secs_f64(),
            opt(self.total),
            opt((self.free)()),
        )
    }
}

/// The encoder the service holds for an id served through a `Residency`.
pub struct Lazy {
    id: String,
    dim: usize,
    max_tokens: usize,
    residency: Arc<Residency>,
}

impl Lazy {
    pub fn new(id: &str, dim: usize, max_tokens: usize, residency: Arc<Residency>) -> Self {
        Self {
            id: id.to_string(),
            dim,
            max_tokens,
            residency,
        }
    }
}

impl Encoder for Lazy {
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
        self.residency.get(&self.id)?.tokenize(prompt)
    }
    fn encode_batch(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        self.residency.get(&self.id)?.encode_batch(batch)
    }
}

/// `ENCODER_GPU_GB=id=11.4,id2=0.2` → bytes per id.
pub fn parse_estimates(s: &str) -> Result<HashMap<String, u64>> {
    let mut out = HashMap::new();
    for item in s.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (id, gb) = item
            .rsplit_once('=')
            .ok_or_else(|| Error::Msg(format!("ENCODER_GPU_GB: {item:?} is not id=GB")))?;
        let gb: f64 = gb
            .trim()
            .parse()
            .map_err(|_| Error::Msg(format!("ENCODER_GPU_GB: {item:?} is not id=GB")))?;
        out.insert(
            encoder_core::naming::canonical(id.trim()).to_string(),
            (gb * 1e9) as u64,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use encoder_core::MockEncoder;
    use std::sync::atomic::{AtomicU32, Ordering};

    const GB: u64 = 1_000_000_000;

    fn residency(budget: u64, opens: Arc<AtomicU32>) -> Arc<Residency> {
        let ids: Vec<String> = ["a/x@v1", "b/x@v1", "c/x@v1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let est = parse_estimates("a/x@v1=4,b/x@v1=4,c/x@v1=6").unwrap();
        Residency::new(
            ids,
            &est,
            &[],
            budget,
            Some(24 * GB),
            Box::new(move |id: &str| {
                opens.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(MockEncoder::new(id, 8, 16, Duration::ZERO)) as Arc<dyn Encoder>)
            }),
            Box::new(|_| Ok(None)),
            Box::new(|| None),
        )
    }

    fn state(r: &Residency, id: &str) -> String {
        let s = r.status_json();
        let at = s.find(&format!("\"encoder_id\":\"{id}\"")).unwrap();
        let rest = &s[at..];
        let st = rest.find("\"state\":\"").unwrap() + 9;
        rest[st..].split('"').next().unwrap().to_string()
    }

    #[test]
    fn loads_on_first_use_and_evicts_the_least_recently_used() {
        let opens = Arc::new(AtomicU32::new(0));
        let r = residency(10 * GB, opens.clone());
        assert_eq!(state(&r, "a/x@v1"), "cold");
        r.get("a/x@v1").unwrap();
        r.get("b/x@v1").unwrap();
        r.get("a/x@v1").unwrap(); // a is now more recent than b
        assert_eq!(opens.load(Ordering::SeqCst), 2);
        r.get("c/x@v1").unwrap(); // 4 + 4 + 6 > 10: b goes
        assert_eq!(state(&r, "a/x@v1"), "resident");
        assert_eq!(state(&r, "b/x@v1"), "cold");
        assert_eq!(state(&r, "c/x@v1"), "resident");
        r.get("b/x@v1").unwrap(); // a is the least recent now
        assert_eq!(state(&r, "a/x@v1"), "cold");
        assert_eq!(opens.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn preload_never_evicts() {
        let r = residency(9 * GB, Arc::new(AtomicU32::new(0)));
        let ids: Vec<String> = r.ids().to_vec();
        let skipped = r.preload(&ids);
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].0, "c/x@v1");
        assert_eq!(state(&r, "a/x@v1"), "resident");
        assert_eq!(state(&r, "b/x@v1"), "resident");
    }

    #[test]
    fn concurrent_requests_share_one_load() {
        let opens = Arc::new(AtomicU32::new(0));
        let r = residency(u64::MAX, opens.clone());
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let r = r.clone();
                std::thread::spawn(move || Lazy::new("a/x@v1", 8, 16, r).tokenize("hi").unwrap())
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(opens.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn unknown_ids_and_bad_estimates_are_errors() {
        let r = residency(u64::MAX, Arc::new(AtomicU32::new(0)));
        assert!(matches!(r.get("z/x@v1"), Err(Error::UnknownEncoder(_))));
        assert!(parse_estimates("a/x@v1").is_err());
        assert!(parse_estimates("a/x@v1=lots").is_err());
        assert_eq!(
            parse_estimates("a/x@v1=1.5").unwrap()["a/x@v1"],
            1_500_000_000
        );
    }
}
