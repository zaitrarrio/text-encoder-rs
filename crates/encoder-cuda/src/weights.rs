//! Own safetensors loader: single file or a directory of `*.safetensors`
//! shards. Tensors are shape-checked against the model config at load;
//! bf16/f16/f32 storage is supported. Host tensors keep their stored
//! precision (bf16 bits stay bf16 for direct device upload; the CPU
//! reference widens to f32).

use encoder_core::{Error, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum HostData {
    Bf16(Vec<u16>),
    F32(Vec<f32>),
}

#[derive(Debug, Clone)]
pub struct HostTensor {
    pub shape: Vec<usize>,
    pub data: HostData,
}

impl HostTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn to_f32(&self) -> Vec<f32> {
        match &self.data {
            HostData::F32(v) => v.clone(),
            HostData::Bf16(v) => v.iter().map(|&b| bf16_to_f32(b)).collect(),
        }
    }
    pub fn to_bf16_bits(&self) -> Vec<u16> {
        match &self.data {
            HostData::Bf16(v) => v.clone(),
            HostData::F32(v) => v.iter().map(|&x| f32_to_bf16(x)).collect(),
        }
    }
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round-to-nearest-even, matching the wire format's bf16 conversion.
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return 0x7fc0;
    }
    let lsb = (bits >> 16) & 1;
    ((bits + 0x7fff + lsb) >> 16) as u16
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: normalize.
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// A source of named, shape-checked host tensors.
pub trait WeightSource {
    fn get(&self, name: &str, shape: &[usize]) -> Result<HostTensor>;
    fn contains(&self, name: &str) -> bool;
    /// The stored shape of `name`, if present.
    fn shape(&self, name: &str) -> Option<Vec<usize>>;
    /// `name` at whatever shape it is stored (callers check it).
    fn get_any(&self, name: &str) -> Result<HostTensor> {
        let shape = self
            .shape(name)
            .ok_or_else(|| Error::Msg(format!("missing weight {name}")))?;
        self.get(name, &shape)
    }
}

impl WeightSource for HashMap<String, HostTensor> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<HostTensor> {
        let t = self
            .get(name)
            .ok_or_else(|| Error::Msg(format!("missing weight {name}")))?;
        check_shape(name, &t.shape, shape)?;
        Ok(t.clone())
    }
    fn contains(&self, name: &str) -> bool {
        self.contains_key(name)
    }
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        HashMap::get(self, name).map(|t| t.shape.clone())
    }
}

fn check_shape(name: &str, got: &[usize], want: &[usize]) -> Result<()> {
    if got != want {
        return Err(Error::Msg(format!(
            "weight {name}: shape {got:?}, expected {want:?}"
        )));
    }
    Ok(())
}

struct Shard {
    bytes: Vec<u8>,
    header_len: usize,
    tensors: HashMap<String, (String, Vec<usize>, usize, usize)>, // dtype, shape, begin, end
}

/// Safetensors checkpoint: one file, or every `*.safetensors` shard in a
/// directory (sorted by name). Files are read into memory; tensors are
/// decoded on demand so only the layers a model uses are materialized.
pub struct Safetensors {
    shards: Vec<Shard>,
    index: HashMap<String, usize>,
}

impl Safetensors {
    pub fn open(path: &Path) -> Result<Self> {
        let paths = safetensors_paths(path)?;
        let mut shards = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for p in &paths {
            let bytes =
                std::fs::read(p).map_err(|e| Error::Msg(format!("read {}: {e}", p.display())))?;
            if bytes.len() < 8 {
                return Err(Error::Msg(format!(
                    "{}: truncated safetensors",
                    p.display()
                )));
            }
            let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let header_end = 8usize
                .checked_add(header_len)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| Error::Msg(format!("{}: bad header length", p.display())))?;
            let header: serde_json::Value =
                serde_json::from_slice(&bytes[8..header_end]).map_err(|e| {
                    Error::Msg(format!("{}: parse safetensors header: {e}", p.display()))
                })?;
            let obj = header
                .as_object()
                .ok_or_else(|| Error::Msg(format!("{}: header is not an object", p.display())))?;
            let shard_idx = shards.len();
            let mut tensors = HashMap::new();
            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = meta["dtype"].as_str().unwrap_or("").to_string();
                let shape: Vec<usize> = meta["shape"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_u64().map(|n| n as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                let offsets = meta["data_offsets"].as_array().ok_or_else(|| {
                    Error::Msg(format!("{}: {name} missing data_offsets", p.display()))
                })?;
                let begin = offsets.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let end = offsets.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                index.insert(name.clone(), shard_idx);
                tensors.insert(name.clone(), (dtype, shape, begin, end));
            }
            shards.push(Shard {
                bytes,
                header_len,
                tensors,
            });
        }
        Ok(Self { shards, index })
    }
}

impl WeightSource for Safetensors {
    fn get(&self, name: &str, shape: &[usize]) -> Result<HostTensor> {
        let shard = &self.shards[*self
            .index
            .get(name)
            .ok_or_else(|| Error::Msg(format!("missing weight {name}")))?];
        let (dtype, tshape, begin, end) = &shard.tensors[name];
        check_shape(name, tshape, shape)?;
        let start = 8 + shard.header_len + begin;
        let raw = shard
            .bytes
            .get(start..8 + shard.header_len + end)
            .ok_or_else(|| Error::Msg(format!("weight {name}: offsets out of range")))?;
        let numel: usize = tshape.iter().product();
        let data = match dtype.as_str() {
            "BF16" => {
                if raw.len() != numel * 2 {
                    return Err(Error::Msg(format!("weight {name}: byte length mismatch")));
                }
                HostData::Bf16(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect(),
                )
            }
            "F16" => {
                if raw.len() != numel * 2 {
                    return Err(Error::Msg(format!("weight {name}: byte length mismatch")));
                }
                HostData::F32(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect(),
                )
            }
            "F32" => {
                if raw.len() != numel * 4 {
                    return Err(Error::Msg(format!("weight {name}: byte length mismatch")));
                }
                HostData::F32(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                )
            }
            other => {
                return Err(Error::Msg(format!(
                    "weight {name}: unsupported dtype {other}"
                )))
            }
        };
        Ok(HostTensor {
            shape: tshape.clone(),
            data,
        })
    }
    fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        let shard = &self.shards[*self.index.get(name)?];
        shard.tensors.get(name).map(|t| t.1.clone())
    }
}

fn safetensors_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if path.is_dir() {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(Error::Msg(format!(
                "no *.safetensors shards in {}",
                path.display()
            )));
        }
        return Ok(paths);
    }
    Err(Error::Msg(format!(
        "weights path {} is neither a file nor a directory",
        path.display()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_round_trip() {
        for x in [0.0f32, 1.0, -2.5, 0.1, 1234.5] {
            let back = bf16_to_f32(f32_to_bf16(x));
            assert!((back - x).abs() <= x.abs() * 0.004 + 1e-6, "{x} -> {back}");
        }
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
    }

    #[test]
    fn safetensors_round_trip() {
        // Hand-build a one-tensor bf16 file and read it back.
        let header = br#"{"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        for v in [1.0f32, -2.0, 0.5, 4.0] {
            bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let dir = std::env::temp_dir().join(format!("enc-st-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        std::fs::write(&path, &bytes).unwrap();
        let st = Safetensors::open(&path).unwrap();
        assert!(st.contains("w"));
        let t = st.get("w", &[2, 2]).unwrap();
        assert_eq!(t.to_f32(), vec![1.0, -2.0, 0.5, 4.0]);
        assert!(st.get("w", &[4]).is_err());
        assert!(st.get("nope", &[1]).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
