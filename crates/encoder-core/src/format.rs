//! Binary wire/cache format for prompt embeddings. Identical to the Python
//! prototype, so caches are interchangeable.
//!
//! Layout: 14-byte header + raw little-endian payload.
//!   magic   4s  b"EMB1"
//!   version u8  1
//!   dtype   u8  1=bf16 2=fp16 3=fp32
//!   tokens  u32 BE, sequence length (trimmed, no padding)
//!   dim     u32 BE, embedding width
//! Payload is tokens*dim values, row-major. A trimmed 64x4096 bf16
//! embedding is 512 KiB on the wire and in Redis; no JSON/base64 anywhere.

use crate::{Embedding, Error, Result};

const MAGIC: &[u8; 4] = b"EMB1";
const VERSION: u8 = 1;
const HEADER_LEN: usize = 14;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    Fp16,
    Fp32,
}

impl Dtype {
    fn code(self) -> u8 {
        match self {
            Dtype::Bf16 => 1,
            Dtype::Fp16 => 2,
            Dtype::Fp32 => 3,
        }
    }
    fn from_code(c: u8) -> Result<Self> {
        match c {
            1 => Ok(Dtype::Bf16),
            2 => Ok(Dtype::Fp16),
            3 => Ok(Dtype::Fp32),
            _ => Err(Error::Msg(format!("unknown embedding dtype code {c}"))),
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(Dtype::Bf16),
            "fp16" => Ok(Dtype::Fp16),
            "fp32" => Ok(Dtype::Fp32),
            _ => Err(Error::Msg(format!("unknown dtype {s:?} (bf16|fp16|fp32)"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingMeta {
    pub dtype: Dtype,
    pub tokens: usize,
    pub dim: usize,
}

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    // round-to-nearest-even
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f32_to_fp16(x: f32) -> u16 {
    // IEEE 754 half conversion, round-to-nearest-even.
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7FFFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x800000;
        let shift = (14 - e) as u32;
        let mut half = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && half & 1 == 1) {
            half += 1;
        }
        return sign | half;
    }
    let mut half = sign | ((e as u16) << 10) | (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    half
}

fn fp16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // subnormal: normalize
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7F800000 | (frac << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub fn pack_embedding(emb: &Embedding, dtype: Dtype) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + emb.data.len() * 2);
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(dtype.code());
    out.extend_from_slice(&(emb.tokens as u32).to_be_bytes());
    out.extend_from_slice(&(emb.dim as u32).to_be_bytes());
    match dtype {
        Dtype::Bf16 => {
            for &x in &emb.data {
                out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
            }
        }
        Dtype::Fp16 => {
            for &x in &emb.data {
                out.extend_from_slice(&f32_to_fp16(x).to_le_bytes());
            }
        }
        Dtype::Fp32 => {
            for &x in &emb.data {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    out
}

pub fn peek_header(data: &[u8]) -> Result<EmbeddingMeta> {
    if data.len() < HEADER_LEN {
        return Err(Error::Msg("embedding blob too short".into()));
    }
    if &data[0..4] != MAGIC {
        return Err(Error::Msg("bad embedding magic".into()));
    }
    if data[4] != VERSION {
        return Err(Error::Msg(format!(
            "unsupported embedding version {}",
            data[4]
        )));
    }
    Ok(EmbeddingMeta {
        dtype: Dtype::from_code(data[5])?,
        tokens: u32::from_be_bytes([data[6], data[7], data[8], data[9]]) as usize,
        dim: u32::from_be_bytes([data[10], data[11], data[12], data[13]]) as usize,
    })
}

pub fn unpack_embedding(data: &[u8]) -> Result<(Embedding, EmbeddingMeta)> {
    let meta = peek_header(data)?;
    let payload = &data[HEADER_LEN..];
    let n = meta.tokens * meta.dim;
    let values: Vec<f32> = match meta.dtype {
        Dtype::Bf16 => {
            if payload.len() < n * 2 {
                return Err(Error::Msg("embedding payload truncated".into()));
            }
            payload[..n * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect()
        }
        Dtype::Fp16 => {
            if payload.len() < n * 2 {
                return Err(Error::Msg("embedding payload truncated".into()));
            }
            payload[..n * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| fp16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect()
        }
        Dtype::Fp32 => {
            if payload.len() < n * 4 {
                return Err(Error::Msg("embedding payload truncated".into()));
            }
            payload[..n * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        }
    };
    Ok((Embedding::new(meta.tokens, meta.dim, values)?, meta))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Embedding {
        let data: Vec<f32> = (0..64 * 4096)
            .map(|i| ((i % 997) as f32 - 498.0) / 250.0)
            .collect();
        Embedding::new(64, 4096, data).unwrap()
    }

    #[test]
    fn bf16_roundtrip() {
        let emb = sample();
        let blob = pack_embedding(&emb, Dtype::Bf16);
        assert_eq!(blob.len(), HEADER_LEN + 64 * 4096 * 2);
        let (back, meta) = unpack_embedding(&blob).unwrap();
        assert_eq!(
            meta,
            EmbeddingMeta {
                dtype: Dtype::Bf16,
                tokens: 64,
                dim: 4096
            }
        );
        for (a, b) in emb.data.iter().zip(&back.data) {
            assert!((a - b).abs() < 0.02, "{a} vs {b}");
        }
    }

    #[test]
    fn fp16_and_fp32_roundtrip() {
        let emb = Embedding::new(
            2,
            4,
            vec![0.0, 1.0, -1.5, 0.3333, 65504.0, 1e-4, -0.0, 2.5],
        )
        .unwrap();
        let (back, _) = unpack_embedding(&pack_embedding(&emb, Dtype::Fp16)).unwrap();
        for (a, b) in emb.data.iter().zip(&back.data) {
            assert!((a - b).abs() <= (a.abs() * 0.001).max(1e-4), "{a} vs {b}");
        }
        let (back, _) = unpack_embedding(&pack_embedding(&emb, Dtype::Fp32)).unwrap();
        assert_eq!(back.data, emb.data);
    }

    #[test]
    fn bad_magic_rejected() {
        assert!(unpack_embedding(b"NOPE\0\0\0\0\0\0\0\0\0\0").is_err());
        assert!(unpack_embedding(b"EMB1").is_err());
    }
}
