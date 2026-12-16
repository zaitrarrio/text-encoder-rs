//! Artifact format + pure batching logic (unit-testable without a TPU).
//!
//! Artifact dir (written by tools/export_tpu.py):
//!   manifest.json  {encoder_id, dim, batch, seq, max_tokens,
//!                   weights: [{name, dtype, shape, file, offset, len}]}
//!   model.mlir     StableHLO program, signature:
//!                  (token_ids i32[batch,seq], attention_mask i32[batch,seq],
//!                   ...weights in manifest order) -> f32[batch,seq,dim]
//!   weights.bin    concatenated raw weight bytes; manifest offsets into it
//!
//! XLA shapes are static, so batch/seq are fixed by the artifact: batches
//! are chunked to `batch` (last chunk dummy-padded) and each prompt is
//! zero-padded to `seq`, then outputs are trimmed to real token counts.

use encoder_core::{Embedding, Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct WeightSpec {
    pub name: String,
    pub dtype: String, // "bf16" | "f32"
    pub shape: Vec<i64>,
    pub file: String,
    pub offset: u64,
    pub len: u64,
}

impl WeightSpec {
    pub fn elem_size(&self) -> usize {
        match self.dtype.as_str() {
            "bf16" => 2,
            _ => 4, // f32; validated at parse
        }
    }
    pub fn elems(&self) -> i64 {
        self.shape.iter().product()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    pub encoder_id: String,
    pub dim: usize,
    pub batch: usize,
    pub seq: usize,
    pub max_tokens: usize,
    pub weights: Vec<WeightSpec>,
}

fn get_u64(v: &serde_json::Value, key: &str) -> Result<u64> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .ok_or_else(|| Error::Msg(format!("manifest: missing/invalid {key:?}")))
}

fn get_str<'a>(v: &'a serde_json::Value, key: &str) -> Result<&'a str> {
    v.get(key)
        .and_then(|x| x.as_str())
        .ok_or_else(|| Error::Msg(format!("manifest: missing/invalid {key:?}")))
}

pub fn parse_manifest(text: &str) -> Result<Manifest> {
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| Error::Msg(format!("manifest json: {e}")))?;
    let encoder_id = get_str(&v, "encoder_id")?.to_string();
    let dim = get_u64(&v, "dim")? as usize;
    let batch = get_u64(&v, "batch")? as usize;
    let seq = get_u64(&v, "seq")? as usize;
    let max_tokens = get_u64(&v, "max_tokens")? as usize;
    if dim == 0 || batch == 0 || seq == 0 || max_tokens == 0 {
        return Err(Error::Msg(
            "manifest: dim/batch/seq/max_tokens must be > 0".to_string(),
        ));
    }
    let weights_json = v
        .get("weights")
        .and_then(|w| w.as_array())
        .ok_or_else(|| Error::Msg("manifest: missing weights array".to_string()))?;
    if weights_json.is_empty() {
        return Err(Error::Msg("manifest: weights array is empty".to_string()));
    }
    let mut weights = Vec::with_capacity(weights_json.len());
    for (i, w) in weights_json.iter().enumerate() {
        let name = get_str(w, "name")?.to_string();
        let dtype = get_str(w, "dtype")?.to_string();
        if dtype != "bf16" && dtype != "f32" {
            return Err(Error::Msg(format!(
                "manifest: weight {i} ({name}) dtype {dtype:?}, expected bf16|f32"
            )));
        }
        let shape: Vec<i64> = w
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| Error::Msg(format!("manifest: weight {name} missing shape")))?
            .iter()
            .map(|d| {
                d.as_i64()
                    .filter(|&d| d > 0)
                    .ok_or_else(|| Error::Msg(format!("manifest: weight {name} bad shape dim")))
            })
            .collect::<Result<Vec<_>>>()?;
        if shape.is_empty() {
            return Err(Error::Msg(format!(
                "manifest: weight {name} has empty shape"
            )));
        }
        let spec = WeightSpec {
            name,
            dtype,
            shape,
            file: get_str(w, "file")?.to_string(),
            offset: get_u64(w, "offset")?,
            len: get_u64(w, "len")?,
        };
        let expected = spec.elems() as u64 * spec.elem_size() as u64;
        if spec.len != expected {
            return Err(Error::Msg(format!(
                "manifest: weight {} len {} != shape {:?} * {} bytes = {}",
                spec.name,
                spec.len,
                spec.shape,
                spec.elem_size(),
                expected
            )));
        }
        weights.push(spec);
    }
    Ok(Manifest {
        encoder_id,
        dim,
        batch,
        seq,
        max_tokens,
        weights,
    })
}

/// One artifact-sized execution: `real` prompts plus `dummy` padding rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchPlan {
    pub real: usize,
    pub dummy: usize,
}

/// Chunk `n_prompts` into artifact-batch groups.
/// e.g. plan_batches(5, 4) = [{real:4,dummy:0}, {real:1,dummy:3}]
pub fn plan_batches(n_prompts: usize, artifact_batch: usize) -> Vec<BatchPlan> {
    assert!(artifact_batch > 0);
    let mut plans = Vec::new();
    let mut remaining = n_prompts;
    while remaining > 0 {
        let real = remaining.min(artifact_batch);
        plans.push(BatchPlan {
            real,
            dummy: artifact_batch - real,
        });
        remaining -= real;
    }
    plans
}

/// Pad a chunk of token-id sequences to [artifact_batch, seq] ids + mask.
/// Rows past the chunk and positions past each prompt are 0 with mask 0.
/// Returns (ids, mask, real_lengths) with lengths truncated to seq.
pub fn pad_batch(
    chunk: &[Vec<u32>],
    artifact_batch: usize,
    seq: usize,
) -> (Vec<i32>, Vec<i32>, Vec<usize>) {
    assert!(chunk.len() <= artifact_batch);
    let mut ids = vec![0i32; artifact_batch * seq];
    let mut mask = vec![0i32; artifact_batch * seq];
    let mut lengths = Vec::with_capacity(chunk.len());
    for (row, prompt) in chunk.iter().enumerate() {
        let len = prompt.len().min(seq);
        lengths.push(len);
        for (col, &id) in prompt.iter().take(len).enumerate() {
            ids[row * seq + col] = id as i32;
            mask[row * seq + col] = 1;
        }
    }
    (ids, mask, lengths)
}

/// Trim a flat [artifact_batch, seq, dim] output to one Embedding per real
/// prompt, each with `lengths[i]` rows.
pub fn trim_output(
    flat: &[f32],
    seq: usize,
    dim: usize,
    lengths: &[usize],
) -> Result<Vec<Embedding>> {
    let rows = seq * dim;
    if flat.len() < lengths.len() * rows {
        return Err(Error::Msg(format!(
            "trim_output: flat {} too small for {} prompts x {seq} x {dim}",
            flat.len(),
            lengths.len()
        )));
    }
    let mut out = Vec::with_capacity(lengths.len());
    for (i, &len) in lengths.iter().enumerate() {
        let len = len.min(seq);
        let data = flat[i * rows..i * rows + len * dim].to_vec();
        out.push(Embedding::new(len, dim, data)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"{
        "encoder_id": "umt5-xxl/wan@v1",
        "dim": 4096, "batch": 4, "seq": 512, "max_tokens": 512,
        "weights": [
            {"name": "shared.weight", "dtype": "bf16", "shape": [256384, 4096],
             "file": "weights.bin", "offset": 0, "len": 2100297728},
            {"name": "encoder.final_layer_norm.weight", "dtype": "f32",
             "shape": [4096], "file": "weights.bin", "offset": 2100297728, "len": 16384}
        ]
    }"#;

    #[test]
    fn manifest_parses() {
        let m = parse_manifest(MANIFEST).unwrap();
        assert_eq!(m.encoder_id, "umt5-xxl/wan@v1");
        assert_eq!((m.dim, m.batch, m.seq, m.max_tokens), (4096, 4, 512, 512));
        assert_eq!(m.weights.len(), 2);
        assert_eq!(m.weights[0].elems(), 256384 * 4096);
        assert_eq!(m.weights[1].dtype, "f32");
    }

    #[test]
    fn manifest_rejects_bad_len_and_dtype() {
        let bad_len = MANIFEST.replace("\"len\": 16384", "\"len\": 100");
        assert!(parse_manifest(&bad_len).is_err());
        let bad_dtype = MANIFEST.replace("\"bf16\"", "\"fp8\"");
        assert!(parse_manifest(&bad_dtype).is_err());
        assert!(parse_manifest("{}").is_err());
        assert!(parse_manifest("not json").is_err());
    }

    #[test]
    fn batch_plan_chunks_with_dummy_rows() {
        assert_eq!(
            plan_batches(5, 4),
            vec![
                BatchPlan { real: 4, dummy: 0 },
                BatchPlan { real: 1, dummy: 3 }
            ]
        );
        assert_eq!(plan_batches(0, 4), vec![]);
        assert_eq!(
            plan_batches(8, 4),
            vec![
                BatchPlan { real: 4, dummy: 0 },
                BatchPlan { real: 4, dummy: 0 }
            ]
        );
        assert_eq!(plan_batches(1, 8), vec![BatchPlan { real: 1, dummy: 7 }]);
    }

    #[test]
    fn pad_and_trim_roundtrip() {
        let chunk = vec![vec![10u32, 11, 12], vec![20u32]];
        let (ids, mask, lengths) = pad_batch(&chunk, 4, 5);
        assert_eq!(lengths, vec![3, 1]);
        assert_eq!(&ids[0..5], &[10, 11, 12, 0, 0]);
        assert_eq!(&mask[0..5], &[1, 1, 1, 0, 0]);
        assert_eq!(&ids[5..10], &[20, 0, 0, 0, 0]);
        assert!(ids[10..].iter().all(|&x| x == 0)); // dummy rows
        assert!(mask[10..].iter().all(|&x| x == 0));

        // flat [4, 5, 2]: row r, col c = [r*10+c, -(r*10+c)]
        let mut flat = Vec::new();
        for r in 0..4 {
            for c in 0..5 {
                flat.push((r * 10 + c) as f32);
                flat.push(-((r * 10 + c) as f32));
            }
        }
        let embs = trim_output(&flat, 5, 2, &lengths).unwrap();
        assert_eq!(embs.len(), 2);
        assert_eq!(embs[0].tokens, 3);
        assert_eq!(embs[0].data, vec![0.0, 0.0, 1.0, -1.0, 2.0, -2.0]);
        assert_eq!(embs[1].tokens, 1);
        assert_eq!(embs[1].data, vec![10.0, -10.0]);
    }

    #[test]
    fn pad_truncates_to_seq() {
        let chunk = vec![vec![1u32, 2, 3, 4, 5, 6]];
        let (ids, mask, lengths) = pad_batch(&chunk, 1, 4);
        assert_eq!(lengths, vec![4]);
        assert_eq!(ids, vec![1, 2, 3, 4]);
        assert_eq!(mask, vec![1, 1, 1, 1]);
    }
}
