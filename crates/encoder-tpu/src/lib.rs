//! GCP Cloud TPU text-encoder backend via the PJRT C API.
//!
//! The encoder (UMT5-XXL for the Wan family) is AOT-exported to a StableHLO
//! artifact by `tools/export_tpu.py` with fixed batch/seq shapes (XLA is
//! static-shaped). At startup this crate dlopens the PJRT plugin
//! (`libtpu.so`, preinstalled on TPU VMs), compiles the program, and uploads
//! the weights once as device buffers. Each encode pads the batch to the
//! artifact shape, executes, and trims outputs to real token counts.
//!
//! Status: compiles and unit-tests anywhere (pure logic + a stub when no C
//! compiler is present). The PJRT runtime path is UNTESTED without TPU
//! hardware; first hardware gate is a parity check against the cudarc
//! backend's embeddings. See README.md.

mod artifact;
mod ffi;

pub use artifact::{pad_batch, parse_manifest, plan_batches, trim_output, BatchPlan, Manifest};

use encoder_core::{Embedding, Encoder, Error, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Wan's `prompt_clean` without ftfy: unescape the common HTML entities and
/// collapse whitespace. Matches fastwan-text / the cudarc backend so cache
/// entries are identical across backends.
pub fn clean_prompt(p: &str) -> String {
    let p = p
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    p.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Plugin path resolution: explicit arg > $PJRT_PLUGIN_PATH > /lib/libtpu.so.
pub fn resolve_plugin_path(arg: Option<&Path>) -> PathBuf {
    if let Some(p) = arg {
        return p.to_path_buf();
    }
    if let Ok(env) = std::env::var("PJRT_PLUGIN_PATH") {
        if !env.is_empty() {
            return PathBuf::from(env);
        }
    }
    PathBuf::from("/lib/libtpu.so")
}

struct Inner {
    pjrt: ffi::Pjrt,
    exec: Option<ffi::Executable>,
    weights: Vec<ffi::Buffer>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // Buffers and executable must die before the client.
        for w in self.weights.drain(..) {
            self.pjrt.destroy_buffer(w);
        }
        if let Some(exec) = self.exec.take() {
            self.pjrt.destroy_executable(exec);
        }
    }
}

pub struct TpuEncoder {
    manifest: Manifest,
    tokenizer: tokenizers::Tokenizer,
    inner: Mutex<Inner>,
}

impl TpuEncoder {
    /// Open an exported artifact dir. `tokenizer_path` is a tokenizer.json.
    /// `plugin_path` overrides PJRT plugin resolution (see
    /// resolve_plugin_path).
    pub fn open(
        artifact_dir: &Path,
        tokenizer_path: &Path,
        plugin_path: Option<&Path>,
    ) -> Result<Self> {
        let manifest_text = std::fs::read_to_string(artifact_dir.join("manifest.json"))
            .map_err(|e| Error::Msg(format!("read manifest.json: {e}")))?;
        let manifest = parse_manifest(&manifest_text)?;
        let mlir = std::fs::read_to_string(artifact_dir.join("model.mlir"))
            .map_err(|e| Error::Msg(format!("read model.mlir: {e}")))?;
        if mlir.trim().is_empty() {
            return Err(Error::Msg("model.mlir is empty".to_string()));
        }

        let plugin = resolve_plugin_path(plugin_path);
        let pjrt = ffi::Pjrt::open(&plugin)?;
        let exec = pjrt.compile(&mlir)?;

        // Upload weights once, in manifest order (program inputs 2..).
        let mut file_cache: HashMap<String, Vec<u8>> = HashMap::new();
        let mut weights = Vec::with_capacity(manifest.weights.len());
        for spec in &manifest.weights {
            if !file_cache.contains_key(&spec.file) {
                let bytes = std::fs::read(artifact_dir.join(&spec.file))
                    .map_err(|e| Error::Msg(format!("read weight file {}: {e}", spec.file)))?;
                file_cache.insert(spec.file.clone(), bytes);
            }
            let file_bytes = &file_cache[&spec.file];
            let start = spec.offset as usize;
            let end = start + spec.len as usize;
            if end > file_bytes.len() {
                return Err(Error::Msg(format!(
                    "weight {} [{start}..{end}] exceeds {} ({} bytes)",
                    spec.name,
                    spec.file,
                    file_bytes.len()
                )));
            }
            let dtype_code = if spec.dtype == "bf16" {
                ffi::DTYPE_BF16
            } else {
                ffi::DTYPE_F32
            };
            match pjrt.buffer_from_host(dtype_code, &spec.shape, &file_bytes[start..end]) {
                Ok(buf) => weights.push(buf),
                Err(e) => {
                    for w in weights.drain(..) {
                        pjrt.destroy_buffer(w);
                    }
                    pjrt.destroy_executable(exec);
                    return Err(Error::Msg(format!("upload weight {}: {e}", spec.name)));
                }
            }
        }

        let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path)
            .map_err(|e| Error::Msg(format!("tokenizer {}: {e}", tokenizer_path.display())))?;

        Ok(Self {
            manifest,
            tokenizer,
            inner: Mutex::new(Inner {
                pjrt,
                exec: Some(exec),
                weights,
            }),
        })
    }

    fn encode_chunk(&self, inner: &Inner, chunk: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let m = &self.manifest;
        let (ids, mask, lengths) = pad_batch(chunk, m.batch, m.seq);
        let ids_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) };
        let mask_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(mask.as_ptr() as *const u8, mask.len() * 4) };
        let dims = [m.batch as i64, m.seq as i64];
        let ids_buf = inner
            .pjrt
            .buffer_from_host(ffi::DTYPE_I32, &dims, ids_bytes)?;
        let mask_buf = match inner
            .pjrt
            .buffer_from_host(ffi::DTYPE_I32, &dims, mask_bytes)
        {
            Ok(b) => b,
            Err(e) => {
                inner.pjrt.destroy_buffer(ids_buf);
                return Err(e);
            }
        };

        let exec = inner.exec.as_ref().expect("executable present until drop");
        let mut inputs: Vec<&ffi::Buffer> = Vec::with_capacity(2 + inner.weights.len());
        inputs.push(&ids_buf);
        inputs.push(&mask_buf);
        inputs.extend(inner.weights.iter());

        let result = (|| -> Result<Vec<Embedding>> {
            let outputs = inner.pjrt.execute(exec, &inputs, 1)?;
            let mut flat = vec![0.0f32; m.batch * m.seq * m.dim];
            let copy = inner.pjrt.buffer_to_host_f32(&outputs[0], &mut flat);
            for out in outputs {
                inner.pjrt.destroy_buffer(out);
            }
            copy?;
            trim_output(&flat, m.seq, m.dim, &lengths)
        })();

        inner.pjrt.destroy_buffer(ids_buf);
        inner.pjrt.destroy_buffer(mask_buf);
        result
    }
}

impl Encoder for TpuEncoder {
    fn id(&self) -> &str {
        &self.manifest.encoder_id
    }

    fn dim(&self) -> usize {
        self.manifest.dim
    }

    fn max_tokens(&self) -> usize {
        self.manifest.max_tokens.min(512)
    }

    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(clean_prompt(prompt), true)
            .map_err(|e| Error::Msg(format!("tokenize: {e}")))?;
        let mut ids = enc.get_ids().to_vec();
        ids.truncate(self.max_tokens());
        Ok(ids)
    }

    fn encode_batch(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let inner = self
            .inner
            .lock()
            .map_err(|_| Error::Msg("encoder mutex poisoned".to_string()))?;
        let mut out = Vec::with_capacity(batch.len());
        let mut offset = 0;
        for plan in plan_batches(batch.len(), self.manifest.batch) {
            let chunk = &batch[offset..offset + plan.real];
            out.extend(self.encode_chunk(&inner, chunk)?);
            offset += plan.real;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_prompt_matches_wan() {
        assert_eq!(
            clean_prompt("  a &amp; b\n&lt;tag&gt;  &quot;x&quot; &#39;y&#39; "),
            "a & b <tag> \"x\" 'y'"
        );
    }

    #[test]
    fn plugin_path_resolution() {
        let explicit = Path::new("/opt/libtpu.so");
        assert_eq!(resolve_plugin_path(Some(explicit)), explicit);
        // Env-dependent branches are covered by code inspection; the
        // default must be the TPU VM location when env is unset/empty.
        if std::env::var_os("PJRT_PLUGIN_PATH").is_none() {
            assert_eq!(resolve_plugin_path(None), PathBuf::from("/lib/libtpu.so"));
        }
    }

    #[test]
    fn open_with_bogus_plugin_errors_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "encoder-tpu-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("manifest.json"),
            r#"{"encoder_id":"umt5-xxl/wan@v1","dim":4096,"batch":1,"seq":512,
                "max_tokens":512,
                "weights":[{"name":"w","dtype":"bf16","shape":[2,2],
                             "file":"weights.bin","offset":0,"len":8}]}"#,
        )
        .unwrap();
        std::fs::write(dir.join("model.mlir"), "module {}").unwrap();
        let result = TpuEncoder::open(
            &dir,
            Path::new("/nonexistent/tokenizer.json"),
            Some(Path::new("/nonexistent/libtpu.so")),
        );
        let _ = std::fs::remove_dir_all(&dir);
        match result {
            Ok(_) => panic!("bogus plugin path must not open"),
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("libtpu") || msg.contains("stub") || msg.contains("PJRT"),
                    "unexpected error: {msg}"
                );
            }
        }
    }
}
