/* Small C API over the PJRT C API for the encoder-tpu Rust crate.
 *
 * One TePjrt handle owns a dlopen'ed PJRT plugin (libtpu.so on GCP TPU VMs),
 * a PJRT_Client, and its first addressable device. Executables and buffers
 * are opaque handles owned by the caller.
 *
 * Error convention: functions returning a handle return NULL on error;
 * functions returning int return 0 on success, nonzero on error. On error,
 * if `err` is non-NULL, *err is set to a malloc'ed message the caller must
 * release with te_pjrt_free_error(). On success *err is set to NULL.
 */
#ifndef TE_PJRT_SHIM_H
#define TE_PJRT_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TePjrt TePjrt;
typedef struct TePjrtExecutable TePjrtExecutable;
typedef struct TePjrtBuffer TePjrtBuffer;

/* dtype codes for te_pjrt_buffer_from_host */
enum {
  TE_DTYPE_F32 = 0,  /* float32, 4 bytes/elem */
  TE_DTYPE_BF16 = 1, /* bfloat16 bits in uint16, 2 bytes/elem */
  TE_DTYPE_I32 = 2   /* int32, 4 bytes/elem */
};

/* dlopen plugin_path, GetPjrtApi, PJRT_Plugin_Initialize (once per
 * process), PJRT_Client_Create, pick first addressable device. */
TePjrt* te_pjrt_open(const char* plugin_path, char** err);

/* Compile a StableHLO MLIR program (text or bytecode) via
 * PJRT_Client_Compile with program format "mlir". */
TePjrtExecutable* te_pjrt_compile(TePjrt* h, const char* mlir_text,
                                  size_t mlir_len, char** err);

/* Upload a dense row-major host buffer to the device. Blocks until the
 * transfer is done, so `data` may be freed on return. */
TePjrtBuffer* te_pjrt_buffer_from_host(TePjrt* h, int dtype_code,
                                       const int64_t* dims, size_t ndims,
                                       const void* data, size_t len_bytes,
                                       char** err);

/* Execute on the single device. input_buffers has n_inputs entries;
 * output_buffers_out is caller-allocated with room for n_outputs entries,
 * filled with new buffer handles the caller owns. Inputs are marked
 * non-donatable (weight buffers are reused across executions). Blocks
 * until device execution completes. */
int te_pjrt_execute(TePjrt* h, TePjrtExecutable* exec,
                    TePjrtBuffer* const* input_buffers, size_t n_inputs,
                    TePjrtBuffer** output_buffers_out, size_t n_outputs,
                    char** err);

/* Copy an f32 device buffer to host `out` (n_floats). Blocks until done. */
int te_pjrt_buffer_to_host_f32(TePjrt* h, TePjrtBuffer* buffer, float* out,
                               size_t n_floats, char** err);

void te_pjrt_buffer_destroy(TePjrt* h, TePjrtBuffer* buffer);
void te_pjrt_executable_destroy(TePjrt* h, TePjrtExecutable* exec);
/* Destroys the client and frees the handle. The plugin library is
 * intentionally not dlclose'ed (libtpu is not safe to unload). */
void te_pjrt_destroy(TePjrt* h);
void te_pjrt_free_error(char* err);

#ifdef __cplusplus
}
#endif

#endif /* TE_PJRT_SHIM_H */
