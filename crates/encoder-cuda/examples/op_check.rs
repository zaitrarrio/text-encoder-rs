//! Every `Backend` op on the CUDA backend against the CPU reference, on
//! random bf16-representable inputs, at the shapes the presets use.
//!
//!     cargo run --release -p encoder-cuda --features cuda --example op_check
//!
//! Prints one line per case (max |Δ| over max |ref|) and exits 1 when any
//! case is above its tolerance (bf16 activations: 3e-2).
#[cfg(feature = "cuda")]
fn main() {
    std::process::exit(imp::run());
}
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("op_check needs --features cuda");
    std::process::exit(2);
}

#[cfg(feature = "cuda")]
mod imp {
    use encoder_cuda::backend::{Act, AttnParams, Backend, Cpu, Gate, HeadNorm, Rope, Weight};
    use encoder_cuda::cuda::CudaBackend;
    use encoder_cuda::{HostData, HostTensor};

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.0 >> 40) as f32) / (1u64 << 24) as f32;
            bf16(u * 2.0 - 1.0)
        }
        fn v(&mut self, n: usize, s: f32) -> Vec<f32> {
            (0..n).map(|_| bf16(self.f() * s)).collect()
        }
    }
    fn bf16(x: f32) -> f32 {
        let b = x.to_bits();
        let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
        f32::from_bits(r & 0xffff_0000)
    }
    fn t(shape: &[usize], d: Vec<f32>) -> HostTensor {
        HostTensor {
            shape: shape.to_vec(),
            data: HostData::F32(d),
        }
    }

    struct Ctx {
        cpu: Cpu,
        gpu: CudaBackend,
        fails: usize,
    }

    impl Ctx {
        fn check(&mut self, name: &str, a: &[f32], b: &[f32], tol: f32) {
            let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-6);
            let mut worst = 0f32;
            let mut at = 0;
            let mut nan = false;
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                if !x.is_finite() {
                    nan = true;
                }
                let d = (x - y).abs();
                if d > worst {
                    worst = d;
                    at = i;
                }
            }
            let rel = worst / scale;
            let ok = !nan && a.len() == b.len() && rel <= tol;
            if !ok {
                self.fails += 1;
            }
            println!(
                "{} {name}: rel {rel:.3e} (max |d| {worst:.3e} at {at}: gpu {} cpu {}; |ref| {scale:.3e}; n {} / {}){}",
                if ok { "ok  " } else { "FAIL" },
                a.get(at).copied().unwrap_or(f32::NAN),
                b.get(at).copied().unwrap_or(f32::NAN),
                a.len(),
                b.len(),
                if nan { " NaN" } else { "" }
            );
        }
        fn down_g(&self, x: &<CudaBackend as Backend>::Buf, rows: usize, dim: usize) -> Vec<f32> {
            self.gpu
                .download_trim(x, &[rows], rows, dim)
                .unwrap()
                .remove(0)
        }
    }

    pub fn run() -> i32 {
        let gpu = match CudaBackend::new(0) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("cuda: {e}");
                return 2;
            }
        };
        let mut c = Ctx {
            cpu: Cpu,
            gpu,
            fails: 0,
        };
        let mut r = Rng(7);
        let tol = 3e-2;

        // upload / download round trip
        for (rows, dim) in [(1, 8), (37, 768), (77, 1280)] {
            let x = r.v(rows * dim, 3.0);
            let g = c.gpu.upload(&t(&[rows, dim], x.clone())).unwrap();
            let out = c.down_g(&g, rows, dim);
            c.check(&format!("upload {rows}x{dim}"), &out, &x, 1e-6);
            let g = c.gpu.upload_f32(&x).unwrap();
            let out = c.down_g(&g, rows, dim);
            c.check(&format!("upload_f32 {rows}x{dim}"), &out, &x, 1e-6);
        }
        // a bf16 host tensor (what safetensors gives)
        {
            let x = r.v(64 * 96, 2.0);
            let bits: Vec<u16> = x.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            let ht = HostTensor {
                shape: vec![64, 96],
                data: HostData::Bf16(bits),
            };
            let g = c.gpu.upload(&ht).unwrap();
            c.check("upload bf16 64x96", &c.down_g(&g, 64, 96), &x, 1e-6);
        }

        // embed
        {
            let (vocab, dim) = (500, 384);
            let table = r.v(vocab * dim, 1.0);
            let ids: Vec<u32> = (0..41).map(|i| (i * 37 % vocab) as u32).collect();
            let tc = c.cpu.upload(&t(&[vocab, dim], table.clone())).unwrap();
            let tg = c.gpu.upload(&t(&[vocab, dim], table)).unwrap();
            let a = c.down_g(&c.gpu.embed(&tg, dim, &ids, 2.5).unwrap(), ids.len(), dim);
            let b = c.cpu.embed(&tc, dim, &ids, 2.5).unwrap();
            c.check("embed", &a, &b, tol);
        }

        // linear
        for (rows, inp, out) in [
            (1, 64, 32),
            (22, 768, 768),
            (37, 768, 3072),
            (77, 1280, 5120),
            (512, 2560, 2560),
            (5, 3072, 768),
        ] {
            let x = r.v(rows * inp, 1.0);
            let w = r.v(out * inp, 0.05);
            let xc = x.clone();
            let wc = Weight::load(&c.cpu, t(&[out, inp], w.clone())).unwrap();
            let wg = Weight::load(&c.gpu, t(&[out, inp], w)).unwrap();
            let xg = c.gpu.upload_f32(&x).unwrap();
            let a = c.down_g(&c.gpu.linear(&xg, rows, &wg).unwrap(), rows, out);
            let b = c.cpu.linear(&xc, rows, &wc).unwrap();
            c.check(&format!("linear {rows}x{inp}->{out}"), &a, &b, tol);
        }

        // rms / layer_norm / bias_add / act / add / scale / gate_mul
        for (rows, dim) in [(3, 64), (37, 768), (20, 3840)] {
            let x = r.v(rows * dim, 4.0);
            let w = r.v(dim, 1.0);
            let bvec = r.v(dim, 1.0);
            let xg = c.gpu.upload_f32(&x).unwrap();
            let wg = c.gpu.upload_f32(&w).unwrap();
            let bg = c.gpu.upload_f32(&bvec).unwrap();
            let a = c.down_g(
                &c.gpu.rms(&xg, rows, dim, Some(&wg), 1e-6).unwrap(),
                rows,
                dim,
            );
            let b = c.cpu.rms(&x, rows, dim, Some(&w), 1e-6).unwrap();
            c.check(&format!("rms w {rows}x{dim}"), &a, &b, tol);
            let a = c.down_g(&c.gpu.rms(&xg, rows, dim, None, 1e-6).unwrap(), rows, dim);
            let b = c.cpu.rms(&x, rows, dim, None, 1e-6).unwrap();
            c.check(&format!("rms none {rows}x{dim}"), &a, &b, tol);
            let a = c.down_g(
                &c.gpu.layer_norm(&xg, rows, dim, &wg, &bg, 1e-5).unwrap(),
                rows,
                dim,
            );
            let b = c.cpu.layer_norm(&x, rows, dim, &w, &bvec, 1e-5).unwrap();
            c.check(&format!("layer_norm {rows}x{dim}"), &a, &b, tol);
            let a = c.down_g(&c.gpu.bias_add(&xg, rows, &bg).unwrap(), rows, dim);
            let b = c.cpu.bias_add(&x, rows, &bvec).unwrap();
            c.check(&format!("bias_add {rows}x{dim}"), &a, &b, tol);
            for act in [Act::QuickGelu, Act::GeluErf, Act::Relu] {
                let a = c.down_g(&c.gpu.act(&xg, act).unwrap(), rows, dim);
                let b = c.cpu.act(&x, act).unwrap();
                c.check(&format!("act {act:?} {rows}x{dim}"), &a, &b, tol);
            }
            let y = r.v(rows * dim, 4.0);
            let yg = c.gpu.upload_f32(&y).unwrap();
            let a = c.down_g(&c.gpu.add(&xg, &yg).unwrap(), rows, dim);
            c.check(
                &format!("add {rows}x{dim}"),
                &a,
                &c.cpu.add(&x, &y).unwrap(),
                tol,
            );
            let a = c.down_g(&c.gpu.scale(&xg, 0.37).unwrap(), rows, dim);
            c.check(
                &format!("scale {rows}x{dim}"),
                &a,
                &c.cpu.scale(&x, 0.37).unwrap(),
                tol,
            );
            for gate in [Gate::GeluTanh, Gate::Silu] {
                let a = c.down_g(&c.gpu.gate_mul(&xg, &yg, gate).unwrap(), rows, dim);
                let b = c.cpu.gate_mul(&x, &y, gate).unwrap();
                c.check(&format!("gate_mul {gate:?} {rows}x{dim}"), &a, &b, tol);
            }
        }

        // stack_states
        {
            let (rows, hidden, n) = (13, 96, 4);
            let states: Vec<Vec<f32>> = (0..n).map(|_| r.v(rows * hidden, 2.0)).collect();
            let sg: Vec<_> = states
                .iter()
                .map(|s| c.gpu.upload_f32(s).unwrap())
                .collect();
            let a = c.down_g(
                &c.gpu.stack_states(&sg, rows, hidden).unwrap(),
                rows,
                n * hidden,
            );
            let b = c.cpu.stack_states(&states, rows, hidden).unwrap();
            c.check("stack_states 4x13x96", &a, &b, tol);
        }

        // head_norm_rope
        for (batch, seq, heads, hd, rotated, pos_div, norm, rope) in [
            (1, 22, 4, 64, 32, 1.0, false, true),
            (2, 17, 8, 128, 64, 1.0, true, true),
            (1, 40, 4, 256, 128, 8.0, true, true),
            (1, 9, 2, 256, 64, 1.0, true, true),
            (2, 11, 3, 128, 64, 1.0, true, false),
        ] {
            let rows = batch * seq;
            let dim = heads * hd;
            let x = r.v(rows * dim, 2.0);
            let w = r.v(hd, 1.0);
            let xg = c.gpu.upload_f32(&x).unwrap();
            let wg = c.gpu.upload_f32(&w).unwrap();
            let rp = rope.then_some(Rope {
                theta: 1e6,
                rotated,
                pos_div,
            });
            let ng = norm.then_some(HeadNorm {
                w: Some(&wg),
                eps: 1e-6,
            });
            let nc = norm.then_some(HeadNorm {
                w: Some(&w),
                eps: 1e-6,
            });
            let a = c.down_g(
                &c.gpu
                    .head_norm_rope(&xg, batch, seq, heads, hd, ng, rp)
                    .unwrap(),
                rows,
                dim,
            );
            let b = c
                .cpu
                .head_norm_rope(&x, batch, seq, heads, hd, nc, rp)
                .unwrap();
            c.check(&format!("head_norm_rope b{batch} s{seq} h{heads} d{hd} rot{rotated} div{pos_div} norm{norm} rope{rope}"), &a, &b, tol);
        }

        // attention
        struct A {
            batch: usize,
            seq: usize,
            heads: usize,
            kv: usize,
            hd: usize,
            causal: bool,
            softcap: f32,
            rel: bool,
            lens: Vec<usize>,
        }
        let cases = vec![
            A {
                batch: 1,
                seq: 22,
                heads: 12,
                kv: 12,
                hd: 64,
                causal: true,
                softcap: 0.0,
                rel: false,
                lens: vec![22],
            },
            A {
                batch: 3,
                seq: 77,
                heads: 12,
                kv: 12,
                hd: 64,
                causal: true,
                softcap: 0.0,
                rel: false,
                lens: vec![22, 30, 77],
            },
            A {
                batch: 1,
                seq: 77,
                heads: 16,
                kv: 16,
                hd: 64,
                causal: true,
                softcap: 0.0,
                rel: false,
                lens: vec![77],
            },
            A {
                batch: 1,
                seq: 30,
                heads: 20,
                kv: 20,
                hd: 64,
                causal: true,
                softcap: 0.0,
                rel: false,
                lens: vec![30],
            },
            A {
                batch: 2,
                seq: 40,
                heads: 32,
                kv: 8,
                hd: 128,
                causal: true,
                softcap: 0.0,
                rel: false,
                lens: vec![40, 25],
            },
            A {
                batch: 1,
                seq: 117,
                heads: 28,
                kv: 4,
                hd: 128,
                causal: true,
                softcap: 0.0,
                rel: false,
                lens: vec![117],
            },
            A {
                batch: 1,
                seq: 512,
                heads: 32,
                kv: 8,
                hd: 128,
                causal: true,
                softcap: 0.0,
                rel: false,
                lens: vec![300],
            },
            A {
                batch: 1,
                seq: 29,
                heads: 16,
                kv: 8,
                hd: 256,
                causal: true,
                softcap: 0.0,
                rel: false,
                lens: vec![29],
            },
            A {
                batch: 2,
                seq: 21,
                heads: 8,
                kv: 4,
                hd: 256,
                causal: true,
                softcap: 50.0,
                rel: false,
                lens: vec![21, 20],
            },
            A {
                batch: 1,
                seq: 256,
                heads: 6,
                kv: 6,
                hd: 64,
                causal: false,
                softcap: 0.0,
                rel: true,
                lens: vec![256],
            },
            A {
                batch: 2,
                seq: 19,
                heads: 12,
                kv: 12,
                hd: 64,
                causal: false,
                softcap: 0.0,
                rel: true,
                lens: vec![19, 12],
            },
            A {
                batch: 1,
                seq: 33,
                heads: 4,
                kv: 4,
                hd: 64,
                causal: false,
                softcap: 0.0,
                rel: false,
                lens: vec![33],
            },
        ];
        for a_ in cases {
            let rows = a_.batch * a_.seq;
            let q = r.v(rows * a_.heads * a_.hd, 1.0);
            let k = r.v(rows * a_.kv * a_.hd, 1.0);
            let v = r.v(rows * a_.kv * a_.hd, 1.0);
            let p = AttnParams {
                batch: a_.batch,
                seq: a_.seq,
                heads: a_.heads,
                kv_heads: a_.kv,
                head_dim: a_.hd,
                scale: (a_.hd as f32).powf(-0.5) * 2.0,
                causal: a_.causal,
                softcap: a_.softcap,
            };
            let buckets = 32;
            let table = r.v(buckets * a_.heads, 2.0);
            let idx: Vec<u32> = (0..a_.seq * a_.seq)
                .map(|i| ((i * 7 + i / a_.seq) % buckets) as u32)
                .collect();
            let tg = c.gpu.upload_f32(&table).unwrap();
            let (qg, kg, vg) = (
                c.gpu.upload_f32(&q).unwrap(),
                c.gpu.upload_f32(&k).unwrap(),
                c.gpu.upload_f32(&v).unwrap(),
            );
            let og = c
                .gpu
                .attention(
                    &qg,
                    &kg,
                    &vg,
                    &p,
                    &a_.lens,
                    a_.rel.then_some((&tg, idx.as_slice())),
                )
                .unwrap();
            let oc = c
                .cpu
                .attention(
                    &q,
                    &k,
                    &v,
                    &p,
                    &a_.lens,
                    a_.rel.then_some((&table, idx.as_slice())),
                )
                .unwrap();
            let dim = a_.heads * a_.hd;
            // Compare only real query rows (padded rows are unspecified).
            let ga = c.gpu.download_trim(&og, &a_.lens, a_.seq, dim).unwrap();
            let ca = c.cpu.download_trim(&oc, &a_.lens, a_.seq, dim).unwrap();
            c.check(
                &format!(
                    "attention b{} s{} h{}/{} d{} causal{} cap{} rel{} lens{:?}",
                    a_.batch,
                    a_.seq,
                    a_.heads,
                    a_.kv,
                    a_.hd,
                    a_.causal,
                    a_.softcap,
                    a_.rel,
                    a_.lens
                ),
                &ga.concat(),
                &ca.concat(),
                tol,
            );
        }
        println!("{} failing case(s)", c.fails);
        i32::from(c.fails > 0)
    }
}
