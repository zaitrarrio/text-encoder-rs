//! Safe-ish wrapper over shim/pjrt_shim.h.
//!
//! When build.rs could not compile the shim (no C compiler), cfg(te_no_shim)
//! swaps in stubs that error at runtime so the crate still builds and its
//! pure-logic tests pass anywhere.

use encoder_core::{Error, Result};
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

pub const DTYPE_F32: c_int = 0;
pub const DTYPE_BF16: c_int = 1;
pub const DTYPE_I32: c_int = 2;

#[cfg(not(te_no_shim))]
mod sys {
    use std::os::raw::{c_char, c_int, c_void};

    pub enum TePjrt {}
    pub enum TePjrtExecutable {}
    pub enum TePjrtBuffer {}

    extern "C" {
        pub fn te_pjrt_open(plugin_path: *const c_char, err: *mut *mut c_char) -> *mut TePjrt;
        pub fn te_pjrt_compile(
            h: *mut TePjrt,
            mlir_text: *const c_char,
            mlir_len: usize,
            err: *mut *mut c_char,
        ) -> *mut TePjrtExecutable;
        pub fn te_pjrt_buffer_from_host(
            h: *mut TePjrt,
            dtype_code: c_int,
            dims: *const i64,
            ndims: usize,
            data: *const c_void,
            len_bytes: usize,
            err: *mut *mut c_char,
        ) -> *mut TePjrtBuffer;
        pub fn te_pjrt_execute(
            h: *mut TePjrt,
            exec: *mut TePjrtExecutable,
            input_buffers: *const *mut TePjrtBuffer,
            n_inputs: usize,
            output_buffers_out: *mut *mut TePjrtBuffer,
            n_outputs: usize,
            err: *mut *mut c_char,
        ) -> c_int;
        pub fn te_pjrt_buffer_to_host_f32(
            h: *mut TePjrt,
            buffer: *mut TePjrtBuffer,
            out: *mut f32,
            n_floats: usize,
            err: *mut *mut c_char,
        ) -> c_int;
        pub fn te_pjrt_buffer_destroy(h: *mut TePjrt, buffer: *mut TePjrtBuffer);
        pub fn te_pjrt_executable_destroy(h: *mut TePjrt, exec: *mut TePjrtExecutable);
        pub fn te_pjrt_destroy(h: *mut TePjrt);
        pub fn te_pjrt_free_error(err: *mut c_char);
    }
}

#[cfg(not(te_no_shim))]
fn take_error(err: *mut c_char, context: &str) -> Error {
    if err.is_null() {
        return Error::Msg(format!("{context}: unknown PJRT shim error"));
    }
    // SAFETY: err is a malloc'ed NUL-terminated string from the shim.
    let msg = unsafe { std::ffi::CStr::from_ptr(err) }
        .to_string_lossy()
        .into_owned();
    unsafe { sys::te_pjrt_free_error(err) };
    Error::Msg(format!("{context}: {msg}"))
}

#[cfg(te_no_shim)]
fn stub_error() -> Error {
    Error::Msg(
        "encoder-tpu was built without a C compiler, so the PJRT shim is a stub; \
         rebuild on a machine with cc/gcc to run on TPU"
            .to_string(),
    )
}

/// Owned PJRT handle. All methods take &self; callers serialize access
/// (TpuEncoder holds it behind a Mutex).
pub struct Pjrt {
    #[cfg(not(te_no_shim))]
    handle: *mut sys::TePjrt,
    #[cfg(te_no_shim)]
    _private: (),
}

// SAFETY: the handle is only used under TpuEncoder's Mutex, and PJRT
// clients are documented as thread-safe for the calls we make.
unsafe impl Send for Pjrt {}

pub struct Executable {
    #[cfg(not(te_no_shim))]
    ptr: *mut sys::TePjrtExecutable,
    #[cfg(te_no_shim)]
    _private: (),
}

pub struct Buffer {
    #[cfg(not(te_no_shim))]
    ptr: *mut sys::TePjrtBuffer,
    #[cfg(te_no_shim)]
    _private: (),
}

// SAFETY: same reasoning as Pjrt — handles are only touched under
// TpuEncoder's Mutex; they are never aliased across threads concurrently.
unsafe impl Send for Executable {}
unsafe impl Send for Buffer {}

impl Pjrt {
    pub fn open(plugin_path: &Path) -> Result<Self> {
        #[cfg(te_no_shim)]
        {
            let _ = plugin_path;
            Err(stub_error())
        }
        #[cfg(not(te_no_shim))]
        {
            let c_path = CString::new(plugin_path.as_os_str().as_encoded_bytes())
                .map_err(|_| Error::Msg("plugin path contains NUL".to_string()))?;
            let mut err: *mut c_char = std::ptr::null_mut();
            // SAFETY: c_path is NUL-terminated; err is a valid out-param.
            let handle = unsafe { sys::te_pjrt_open(c_path.as_ptr(), &mut err) };
            if handle.is_null() {
                return Err(take_error(
                    err,
                    &format!("open PJRT plugin {}", plugin_path.display()),
                ));
            }
            Ok(Self { handle })
        }
    }

    pub fn compile(&self, mlir: &str) -> Result<Executable> {
        #[cfg(te_no_shim)]
        {
            let _ = mlir;
            Err(stub_error())
        }
        #[cfg(not(te_no_shim))]
        {
            let mut err: *mut c_char = std::ptr::null_mut();
            // SAFETY: mlir bytes + len; shim does not retain the pointer.
            let ptr = unsafe {
                sys::te_pjrt_compile(
                    self.handle,
                    mlir.as_ptr() as *const c_char,
                    mlir.len(),
                    &mut err,
                )
            };
            if ptr.is_null() {
                return Err(take_error(err, "compile StableHLO program"));
            }
            Ok(Executable { ptr })
        }
    }

    pub fn buffer_from_host(&self, dtype_code: c_int, dims: &[i64], data: &[u8]) -> Result<Buffer> {
        #[cfg(te_no_shim)]
        {
            let _ = (dtype_code, dims, data);
            Err(stub_error())
        }
        #[cfg(not(te_no_shim))]
        {
            let mut err: *mut c_char = std::ptr::null_mut();
            // SAFETY: dims/data slices live for the call; the shim blocks
            // until the transfer completes.
            let ptr = unsafe {
                sys::te_pjrt_buffer_from_host(
                    self.handle,
                    dtype_code,
                    dims.as_ptr(),
                    dims.len(),
                    data.as_ptr() as *const c_void,
                    data.len(),
                    &mut err,
                )
            };
            if ptr.is_null() {
                return Err(take_error(err, "upload buffer to TPU"));
            }
            Ok(Buffer { ptr })
        }
    }

    pub fn execute(
        &self,
        exec: &Executable,
        inputs: &[&Buffer],
        n_outputs: usize,
    ) -> Result<Vec<Buffer>> {
        #[cfg(te_no_shim)]
        {
            let _ = (exec, inputs, n_outputs);
            Err(stub_error())
        }
        #[cfg(not(te_no_shim))]
        {
            let input_ptrs: Vec<*mut sys::TePjrtBuffer> = inputs.iter().map(|b| b.ptr).collect();
            let mut output_ptrs: Vec<*mut sys::TePjrtBuffer> =
                vec![std::ptr::null_mut(); n_outputs];
            let mut err: *mut c_char = std::ptr::null_mut();
            // SAFETY: arrays sized as passed; shim fills output_ptrs with
            // owned buffer handles on success, leaves them NULL on error.
            let rc = unsafe {
                sys::te_pjrt_execute(
                    self.handle,
                    exec.ptr,
                    input_ptrs.as_ptr(),
                    input_ptrs.len(),
                    output_ptrs.as_mut_ptr(),
                    n_outputs,
                    &mut err,
                )
            };
            if rc != 0 {
                return Err(take_error(err, "execute on TPU"));
            }
            Ok(output_ptrs.into_iter().map(|ptr| Buffer { ptr }).collect())
        }
    }

    pub fn buffer_to_host_f32(&self, buffer: &Buffer, out: &mut [f32]) -> Result<()> {
        #[cfg(te_no_shim)]
        {
            let _ = (buffer, out);
            Err(stub_error())
        }
        #[cfg(not(te_no_shim))]
        {
            let mut err: *mut c_char = std::ptr::null_mut();
            // SAFETY: out sized n_floats; shim blocks until copy completes.
            let rc = unsafe {
                sys::te_pjrt_buffer_to_host_f32(
                    self.handle,
                    buffer.ptr,
                    out.as_mut_ptr(),
                    out.len(),
                    &mut err,
                )
            };
            if rc != 0 {
                return Err(take_error(err, "copy TPU buffer to host"));
            }
            Ok(())
        }
    }

    pub fn destroy_buffer(&self, buffer: Buffer) {
        #[cfg(not(te_no_shim))]
        // SAFETY: buffer was created by this handle and is consumed here.
        unsafe {
            sys::te_pjrt_buffer_destroy(self.handle, buffer.ptr)
        }
        #[cfg(te_no_shim)]
        let _ = buffer;
    }

    pub fn destroy_executable(&self, exec: Executable) {
        #[cfg(not(te_no_shim))]
        // SAFETY: exec was compiled by this handle and is consumed here.
        unsafe {
            sys::te_pjrt_executable_destroy(self.handle, exec.ptr)
        }
        #[cfg(te_no_shim)]
        let _ = exec;
    }
}

impl Drop for Pjrt {
    fn drop(&mut self) {
        #[cfg(not(te_no_shim))]
        // SAFETY: handle from te_pjrt_open, destroyed once. Executables and
        // buffers must be destroyed before this (TpuEncoder's Inner does).
        unsafe {
            sys::te_pjrt_destroy(self.handle)
        }
    }
}
