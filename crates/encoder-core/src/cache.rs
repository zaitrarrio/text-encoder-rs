//! Embedding cache backends: in-memory LRU and Redis (stdlib RESP client).
//!
//! The cache is disposable by design — losing it only means prompts
//! re-encode. Values are raw binary embedding blobs (see format.rs); the
//! Redis client is binary-safe and dependency-free.

use crate::{Error, Result};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub trait Cache: Send + Sync {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>>;
    fn set(&self, key: &str, value: &[u8], ttl: Duration) -> Result<()>;
    fn ping(&self) -> Result<bool>;
}

// ---------------------------------------------------------------- memory

pub struct MemoryCache {
    inner: Mutex<MemoryInner>,
    max_bytes: usize,
}

struct MemoryInner {
    map: HashMap<String, (Vec<u8>, Instant)>,
    order: VecDeque<String>,
    bytes: usize,
}

impl MemoryCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(MemoryInner {
                map: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
            }),
            max_bytes,
        }
    }
}

impl Default for MemoryCache {
    fn default() -> Self {
        Self::new(512 * 1024 * 1024)
    }
}

impl Cache for MemoryCache {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let mut inner = self.inner.lock().unwrap();
        match inner.map.get(key) {
            Some((value, expiry)) if Instant::now() < *expiry => Ok(Some(value.clone())),
            Some(_) => {
                let (value, _) = inner.map.remove(key).unwrap();
                inner.bytes -= value.len();
                Ok(None)
            }
            None => Ok(None),
        }
    }

    fn set(&self, key: &str, value: &[u8], ttl: Duration) -> Result<()> {
        let mut inner = self.inner.lock().unwrap();
        if let Some((old, _)) = inner.map.remove(key) {
            inner.bytes -= old.len();
        }
        inner
            .map
            .insert(key.to_string(), (value.to_vec(), Instant::now() + ttl));
        inner.order.push_back(key.to_string());
        inner.bytes += value.len();
        while inner.bytes > self.max_bytes {
            match inner.order.pop_front() {
                Some(k) => {
                    if let Some((evicted, _)) = inner.map.remove(&k) {
                        inner.bytes -= evicted.len();
                    }
                }
                None => break,
            }
        }
        Ok(())
    }

    fn ping(&self) -> Result<bool> {
        Ok(true)
    }
}

// ----------------------------------------------------------------- redis

/// Minimal pooled RESP client: GET / SET EX / PING. Binary-safe.
pub struct RedisCache {
    host: String,
    port: u16,
    pool: Mutex<Vec<RedisConn>>,
    pool_size: usize,
    timeout: Duration,
}

struct RedisConn {
    writer: TcpStream,
    reader: BufReader<TcpStream>,
}

impl RedisCache {
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            port,
            pool: Mutex::new(Vec::new()),
            pool_size: 8,
            timeout: Duration::from_secs(5),
        }
    }

    fn acquire(&self) -> Result<RedisConn> {
        if let Some(conn) = self.pool.lock().unwrap().pop() {
            return Ok(conn);
        }
        let stream = TcpStream::connect((self.host.as_str(), self.port))?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        stream.set_nodelay(true)?;
        let reader = BufReader::new(stream.try_clone()?);
        Ok(RedisConn {
            writer: stream,
            reader,
        })
    }

    fn release(&self, conn: RedisConn) {
        let mut pool = self.pool.lock().unwrap();
        if pool.len() < self.pool_size {
            pool.push(conn);
        }
    }

    fn cmd(&self, args: &[&[u8]]) -> Result<Resp> {
        let mut conn = self.acquire()?;
        let result = (|| {
            conn.writer.write_all(&resp_encode(args))?;
            resp_read(&mut conn.reader)
        })();
        match result {
            Ok(v) => {
                self.release(conn);
                Ok(v)
            }
            Err(e) => Err(e), // drop the connection on any error
        }
    }
}

impl Cache for RedisCache {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        match self.cmd(&[b"GET", key.as_bytes()])? {
            Resp::Bulk(v) => Ok(v),
            other => Err(Error::Msg(format!("redis GET: unexpected reply {other:?}"))),
        }
    }

    fn set(&self, key: &str, value: &[u8], ttl: Duration) -> Result<()> {
        let ttl_s = ttl.as_secs().max(1).to_string();
        match self.cmd(&[b"SET", key.as_bytes(), value, b"EX", ttl_s.as_bytes()])? {
            Resp::Simple(_) => Ok(()),
            other => Err(Error::Msg(format!("redis SET: unexpected reply {other:?}"))),
        }
    }

    fn ping(&self) -> Result<bool> {
        Ok(matches!(self.cmd(&[b"PING"])?, Resp::Simple(s) if s == "PONG"))
    }
}

#[derive(Debug)]
#[allow(dead_code)]
enum Resp {
    Simple(String),
    Int(i64),
    Bulk(Option<Vec<u8>>),
    Array(Option<Vec<Resp>>),
}

fn resp_encode(args: &[&[u8]]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", args.len()).into_bytes();
    for a in args {
        out.extend_from_slice(format!("${}\r\n", a.len()).as_bytes());
        out.extend_from_slice(a);
        out.extend_from_slice(b"\r\n");
    }
    out
}

fn resp_read(reader: &mut impl BufRead) -> Result<Resp> {
    let mut line = Vec::new();
    if reader.read_until(b'\n', &mut line)? == 0 {
        return Err(Error::Msg("redis connection closed".into()));
    }
    let (prefix, rest) = line
        .split_first()
        .ok_or_else(|| Error::Msg("empty redis reply".into()))?;
    let rest = trim_crlf(rest);
    match prefix {
        b'+' => Ok(Resp::Simple(String::from_utf8_lossy(rest).into_owned())),
        b'-' => Err(Error::Msg(format!(
            "redis error: {}",
            String::from_utf8_lossy(rest)
        ))),
        b':' => Ok(Resp::Int(parse_i64(rest)?)),
        b'$' => {
            let n = parse_i64(rest)?;
            if n < 0 {
                return Ok(Resp::Bulk(None));
            }
            let mut buf = vec![0u8; n as usize + 2];
            reader.read_exact(&mut buf)?;
            buf.truncate(n as usize);
            Ok(Resp::Bulk(Some(buf)))
        }
        b'*' => {
            let n = parse_i64(rest)?;
            if n < 0 {
                return Ok(Resp::Array(None));
            }
            let mut items = Vec::with_capacity(n as usize);
            for _ in 0..n {
                items.push(resp_read(reader)?);
            }
            Ok(Resp::Array(Some(items)))
        }
        _ => Err(Error::Msg(format!("bad RESP prefix {:?}", *prefix as char))),
    }
}

fn trim_crlf(mut b: &[u8]) -> &[u8] {
    if b.ends_with(b"\n") {
        b = &b[..b.len() - 1];
    }
    if b.ends_with(b"\r") {
        b = &b[..b.len() - 1];
    }
    b
}

fn parse_i64(b: &[u8]) -> Result<i64> {
    std::str::from_utf8(b)
        .map_err(|_| Error::Msg("redis: non-utf8 integer".into()))?
        .parse()
        .map_err(|_| Error::Msg("redis: bad integer".into()))
}

/// Shared cache handle used by the service and client.
pub type SharedCache = Arc<dyn Cache>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn memory_lru_ttl_and_eviction() {
        let cache = MemoryCache::new(100);
        cache.set("a", &[1u8; 60], Duration::from_secs(60)).unwrap();
        cache.set("b", &[2u8; 60], Duration::from_secs(60)).unwrap();
        assert!(
            cache.get("a").unwrap().is_none(),
            "a evicted over byte budget"
        );
        assert_eq!(cache.get("b").unwrap().unwrap().len(), 60);
        cache.set("c", b"x", Duration::from_millis(1)).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        assert!(cache.get("c").unwrap().is_none(), "expired");
    }

    /// In-process fake Redis speaking just enough RESP.
    fn fake_redis() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let store: Arc<Mutex<HashMap<Vec<u8>, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::new()));
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let store = store.clone();
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut writer = stream;
                    loop {
                        let cmd = match resp_read(&mut reader) {
                            Ok(Resp::Array(Some(items))) => items,
                            _ => return,
                        };
                        let parts: Vec<Vec<u8>> = cmd
                            .into_iter()
                            .map(|i| match i {
                                Resp::Bulk(Some(v)) => v,
                                _ => Vec::new(),
                            })
                            .collect();
                        let name = String::from_utf8_lossy(&parts[0]).to_uppercase();
                        let reply: Vec<u8> = match name.as_str() {
                            "PING" => b"+PONG\r\n".to_vec(),
                            "GET" => match store.lock().unwrap().get(&parts[1]) {
                                Some(v) => {
                                    let mut r = format!("${}\r\n", v.len()).into_bytes();
                                    r.extend_from_slice(v);
                                    r.extend_from_slice(b"\r\n");
                                    r
                                }
                                None => b"$-1\r\n".to_vec(),
                            },
                            "SET" => {
                                store
                                    .lock()
                                    .unwrap()
                                    .insert(parts[1].clone(), parts[2].clone());
                                b"+OK\r\n".to_vec()
                            }
                            _ => b"-ERR unknown\r\n".to_vec(),
                        };
                        if writer.write_all(&reply).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        port
    }

    #[test]
    fn redis_binary_safe_roundtrip() {
        let port = fake_redis();
        let redis = RedisCache::new("127.0.0.1", port);
        assert!(redis.ping().unwrap());
        let blob: Vec<u8> = b"\x00\xff\r\nEMB1-binary-\x00\x01".repeat(1000);
        redis.set("k", &blob, Duration::from_secs(60)).unwrap();
        assert_eq!(redis.get("k").unwrap().unwrap(), blob);
        assert!(redis.get("missing").unwrap().is_none());
    }
}
