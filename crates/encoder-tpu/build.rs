//! Compiles shim/pjrt_shim.c into a static lib with $CC/cc/gcc directly
//! (no cc crate). If no C compiler is available or compilation fails, emit
//! a warning and set cfg(te_no_shim): the Rust side then compiles with a
//! stub whose PJRT calls error at runtime, so `cargo test` passes anywhere.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(te_no_shim)");
    println!("cargo:rerun-if-changed=shim/pjrt_shim.c");
    println!("cargo:rerun-if-changed=shim/pjrt_shim.h");
    println!("cargo:rerun-if-changed=vendor/pjrt_c_api.h");
    println!("cargo:rerun-if-env-changed=CC");

    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("pjrt_shim.o");
    let lib = out.join("libte_pjrt_shim.a");

    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compiled = Command::new(&cc)
        .args(["-O2", "-fPIC", "-Wall", "-Wextra", "-std=c11"])
        .arg("-I")
        .arg(root.join("shim"))
        .arg("-I")
        .arg(root.join("vendor"))
        .arg("-c")
        .arg(root.join("shim/pjrt_shim.c"))
        .arg("-o")
        .arg(&obj)
        .status();

    let ok = match compiled {
        Ok(status) if status.success() => {
            // Archive with ar; fall back to linking the object directly via
            // a one-object archive name if ar is missing is not possible, so
            // treat ar failure as no-shim too.
            match Command::new("ar").arg("rcs").arg(&lib).arg(&obj).status() {
                Ok(s) => s.success(),
                Err(_) => false,
            }
        }
        _ => false,
    };

    if ok {
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=te_pjrt_shim");
        println!("cargo:rustc-link-lib=dylib=dl");
    } else {
        println!(
            "cargo:warning=encoder-tpu: no working C compiler ({cc}) or shim \
             compilation failed; building with PJRT stub that errors at runtime"
        );
        println!("cargo:rustc-cfg=te_no_shim");
    }
}
