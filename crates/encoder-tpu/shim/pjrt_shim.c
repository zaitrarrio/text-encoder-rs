/* PJRT C API shim. See pjrt_shim.h.
 *
 * Written against the vendored OpenXLA pjrt_c_api.h (vendor/, Apache-2.0).
 * Every args struct is zero-initialized with struct_size set to the
 * header's <Struct>_STRUCT_SIZE, per the PJRT ABI versioning rules.
 *
 * NOT runtime-tested: there is no TPU/libtpu on the dev VM. Correctness is
 * by adherence to the header; the first hardware gate is a parity check
 * against the CPU reference backend's embeddings.
 */
#define _POSIX_C_SOURCE 200809L
#include "pjrt_shim.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pjrt_c_api.h"

struct TePjrt {
  void* dl;
  const PJRT_Api* api;
  PJRT_Client* client;
  PJRT_Device* device; /* owned by client */
};

typedef const PJRT_Api* (*GetPjrtApiFn)(void);

/* ---------------- errors ---------------- */

static void set_err(char** err, const char* fmt, ...) {
  if (!err) return;
  va_list ap;
  va_start(ap, fmt);
  va_list ap2;
  va_copy(ap2, ap);
  int n = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);
  if (n < 0) {
    va_end(ap2);
    *err = strdup("pjrt shim: unknown error");
    return;
  }
  char* buf = (char*)malloc((size_t)n + 1);
  if (buf) vsnprintf(buf, (size_t)n + 1, fmt, ap2);
  va_end(ap2);
  *err = buf;
}

/* Convert a PJRT_Error* (may be NULL) into *err, destroying the error.
 * Returns 1 if there was an error. */
static int take_pjrt_error(const PJRT_Api* api, PJRT_Error* error, char** err,
                           const char* what) {
  if (!error) return 0;
  const char* message = NULL;
  size_t message_size = 0;
  if (api && api->PJRT_Error_Message) {
    PJRT_Error_Message_Args args;
    memset(&args, 0, sizeof(args));
    args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
    args.error = error;
    api->PJRT_Error_Message(&args);
    message = args.message;
    message_size = args.message_size;
  }
  if (message && message_size > 0) {
    set_err(err, "%s: %.*s", what, (int)message_size, message);
  } else {
    set_err(err, "%s: unknown PJRT error", what);
  }
  if (api && api->PJRT_Error_Destroy) {
    PJRT_Error_Destroy_Args args;
    memset(&args, 0, sizeof(args));
    args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    args.error = error;
    api->PJRT_Error_Destroy(&args);
  }
  return 1;
}

void te_pjrt_free_error(char* err) { free(err); }

/* ---------------- open / destroy ---------------- */

/* PJRT_Plugin_Initialize is one-time per process. */
static pthread_mutex_t g_init_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_initialized = 0;

TePjrt* te_pjrt_open(const char* plugin_path, char** err) {
  if (err) *err = NULL;
  if (!plugin_path || !*plugin_path) {
    set_err(err, "te_pjrt_open: empty plugin path");
    return NULL;
  }
  dlerror(); /* clear */
  void* dl = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
  if (!dl) {
    const char* e = dlerror();
    set_err(err, "dlopen(%s): %s", plugin_path, e ? e : "unknown error");
    return NULL;
  }
  dlerror();
  GetPjrtApiFn get_api = (GetPjrtApiFn)dlsym(dl, "GetPjrtApi");
  if (!get_api) {
    const char* e = dlerror();
    set_err(err, "dlsym(GetPjrtApi) in %s: %s", plugin_path,
            e ? e : "symbol not found");
    return NULL; /* leak dl deliberately; see te_pjrt_destroy */
  }
  const PJRT_Api* api = get_api();
  if (!api) {
    set_err(err, "GetPjrtApi() in %s returned NULL", plugin_path);
    return NULL;
  }
  if (api->pjrt_api_version.major_version != PJRT_API_MAJOR) {
    set_err(err, "PJRT API major version %d, shim compiled for %d",
            api->pjrt_api_version.major_version, PJRT_API_MAJOR);
    return NULL;
  }
  /* All function-table fields this shim calls must be present in the
   * plugin's struct_size (older plugins may have a shorter table). */
  size_t need = PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Buffer_ToHostBuffer);
  if (api->struct_size < need) {
    set_err(err, "PJRT_Api struct_size %zu < required %zu (plugin too old)",
            api->struct_size, need);
    return NULL;
  }

  pthread_mutex_lock(&g_init_mu);
  if (!g_initialized) {
    PJRT_Plugin_Initialize_Args args;
    memset(&args, 0, sizeof(args));
    args.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
    PJRT_Error* error = api->PJRT_Plugin_Initialize(&args);
    if (take_pjrt_error(api, error, err, "PJRT_Plugin_Initialize")) {
      pthread_mutex_unlock(&g_init_mu);
      return NULL;
    }
    g_initialized = 1;
  }
  pthread_mutex_unlock(&g_init_mu);

  PJRT_Client_Create_Args create;
  memset(&create, 0, sizeof(create));
  create.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  /* No create_options, no KV callbacks: single-process TPU VM. */
  if (take_pjrt_error(api, api->PJRT_Client_Create(&create), err,
                      "PJRT_Client_Create")) {
    return NULL;
  }
  if (!create.client) {
    set_err(err, "PJRT_Client_Create returned no client");
    return NULL;
  }

  PJRT_Client_AddressableDevices_Args devs;
  memset(&devs, 0, sizeof(devs));
  devs.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
  devs.client = create.client;
  if (take_pjrt_error(api, api->PJRT_Client_AddressableDevices(&devs), err,
                      "PJRT_Client_AddressableDevices")) {
    PJRT_Client_Destroy_Args destroy;
    memset(&destroy, 0, sizeof(destroy));
    destroy.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
    destroy.client = create.client;
    PJRT_Error* e = api->PJRT_Client_Destroy(&destroy);
    take_pjrt_error(api, e, NULL, "PJRT_Client_Destroy");
    return NULL;
  }
  if (devs.num_addressable_devices == 0 || !devs.addressable_devices) {
    set_err(err, "PJRT client reports no addressable devices (no TPU?)");
    PJRT_Client_Destroy_Args destroy;
    memset(&destroy, 0, sizeof(destroy));
    destroy.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
    destroy.client = create.client;
    PJRT_Error* e = api->PJRT_Client_Destroy(&destroy);
    take_pjrt_error(api, e, NULL, "PJRT_Client_Destroy");
    return NULL;
  }

  TePjrt* h = (TePjrt*)calloc(1, sizeof(TePjrt));
  if (!h) {
    set_err(err, "out of memory");
    return NULL;
  }
  h->dl = dl;
  h->api = api;
  h->client = create.client;
  h->device = devs.addressable_devices[0];
  return h;
}

void te_pjrt_destroy(TePjrt* h) {
  if (!h) return;
  if (h->api && h->client) {
    PJRT_Client_Destroy_Args args;
    memset(&args, 0, sizeof(args));
    args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
    args.client = h->client;
    PJRT_Error* e = h->api->PJRT_Client_Destroy(&args);
    take_pjrt_error(h->api, e, NULL, "PJRT_Client_Destroy");
  }
  /* Intentionally no dlclose: libtpu is not safe to unload, and the
   * process is expected to hold one encoder for its lifetime. */
  free(h);
}

/* ---------------- compile ---------------- */

TePjrtExecutable* te_pjrt_compile(TePjrt* h, const char* mlir_text,
                                  size_t mlir_len, char** err) {
  if (err) *err = NULL;
  if (!h || !mlir_text || mlir_len == 0) {
    set_err(err, "te_pjrt_compile: bad argument");
    return NULL;
  }
  PJRT_Program program;
  memset(&program, 0, sizeof(program));
  program.struct_size = PJRT_Program_STRUCT_SIZE;
  program.code = (char*)mlir_text; /* caller-owned, lives for the call */
  program.code_size = mlir_len;
  program.format = "mlir";
  program.format_size = 4;

  PJRT_Client_Compile_Args args;
  memset(&args, 0, sizeof(args));
  args.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
  args.client = h->client;
  args.program = &program;
  /* compile_options: NULL/0 = plugin defaults. Some plugins require a
   * serialized CompileOptionsProto (num_replicas/num_partitions); if the
   * TPU plugin rejects empty options this is the first thing to revisit
   * on hardware. */
  args.compile_options = NULL;
  args.compile_options_size = 0;
  if (take_pjrt_error(h->api, h->api->PJRT_Client_Compile(&args), err,
                      "PJRT_Client_Compile")) {
    return NULL;
  }
  if (!args.executable) {
    set_err(err, "PJRT_Client_Compile returned no executable");
    return NULL;
  }
  return (TePjrtExecutable*)args.executable;
}

void te_pjrt_executable_destroy(TePjrt* h, TePjrtExecutable* exec) {
  if (!h || !exec) return;
  PJRT_LoadedExecutable_Destroy_Args args;
  memset(&args, 0, sizeof(args));
  args.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
  args.executable = (PJRT_LoadedExecutable*)exec;
  PJRT_Error* e = h->api->PJRT_LoadedExecutable_Destroy(&args);
  take_pjrt_error(h->api, e, NULL, "PJRT_LoadedExecutable_Destroy");
}

/* ---------------- buffers ---------------- */

static PJRT_Buffer_Type pjrt_type(int dtype_code, size_t* elem_size) {
  switch (dtype_code) {
    case TE_DTYPE_F32:
      *elem_size = 4;
      return PJRT_Buffer_Type_F32;
    case TE_DTYPE_BF16:
      *elem_size = 2;
      return PJRT_Buffer_Type_BF16;
    case TE_DTYPE_I32:
      *elem_size = 4;
      return PJRT_Buffer_Type_S32;
    default:
      *elem_size = 0;
      return PJRT_Buffer_Type_INVALID;
  }
}

/* Await + destroy an event if non-NULL. Returns 1 on error. */
static int await_event(TePjrt* h, PJRT_Event* event, char** err,
                       const char* what) {
  if (!event) return 0;
  PJRT_Event_Await_Args await_args;
  memset(&await_args, 0, sizeof(await_args));
  await_args.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  await_args.event = event;
  PJRT_Error* error = h->api->PJRT_Event_Await(&await_args);

  PJRT_Event_Destroy_Args destroy_args;
  memset(&destroy_args, 0, sizeof(destroy_args));
  destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  destroy_args.event = event;
  PJRT_Error* destroy_error = h->api->PJRT_Event_Destroy(&destroy_args);
  take_pjrt_error(h->api, destroy_error, NULL, "PJRT_Event_Destroy");

  return take_pjrt_error(h->api, error, err, what);
}

TePjrtBuffer* te_pjrt_buffer_from_host(TePjrt* h, int dtype_code,
                                       const int64_t* dims, size_t ndims,
                                       const void* data, size_t len_bytes,
                                       char** err) {
  if (err) *err = NULL;
  if (!h || !data || (ndims > 0 && !dims)) {
    set_err(err, "te_pjrt_buffer_from_host: bad argument");
    return NULL;
  }
  size_t elem_size = 0;
  PJRT_Buffer_Type type = pjrt_type(dtype_code, &elem_size);
  if (type == PJRT_Buffer_Type_INVALID) {
    set_err(err, "te_pjrt_buffer_from_host: unknown dtype code %d",
            dtype_code);
    return NULL;
  }
  size_t elems = 1;
  for (size_t i = 0; i < ndims; i++) {
    if (dims[i] < 0) {
      set_err(err, "te_pjrt_buffer_from_host: negative dim");
      return NULL;
    }
    elems *= (size_t)dims[i];
  }
  if (elems * elem_size != len_bytes) {
    set_err(err,
            "te_pjrt_buffer_from_host: len_bytes %zu != shape elems %zu * "
            "elem size %zu",
            len_bytes, elems, elem_size);
    return NULL;
  }

  PJRT_Client_BufferFromHostBuffer_Args args;
  memset(&args, 0, sizeof(args));
  args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  args.client = h->client;
  args.data = data;
  args.type = type;
  args.dims = dims;
  args.num_dims = ndims;
  args.byte_strides = NULL; /* dense major-to-minor */
  args.num_byte_strides = 0;
  args.host_buffer_semantics =
      PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
  args.device = h->device;
  args.memory = NULL;
  args.device_layout = NULL;
  if (take_pjrt_error(h->api, h->api->PJRT_Client_BufferFromHostBuffer(&args),
                      err, "PJRT_Client_BufferFromHostBuffer")) {
    return NULL;
  }
  if (!args.buffer) {
    set_err(err, "PJRT_Client_BufferFromHostBuffer returned no buffer");
    return NULL;
  }
  /* Even with kImmutableOnlyDuringCall a done event may be returned;
   * await it so the caller can free `data` immediately. */
  if (await_event(h, args.done_with_host_buffer, err,
                  "host-to-device transfer")) {
    te_pjrt_buffer_destroy(h, (TePjrtBuffer*)args.buffer);
    return NULL;
  }
  return (TePjrtBuffer*)args.buffer;
}

void te_pjrt_buffer_destroy(TePjrt* h, TePjrtBuffer* buffer) {
  if (!h || !buffer) return;
  PJRT_Buffer_Destroy_Args args;
  memset(&args, 0, sizeof(args));
  args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  args.buffer = (PJRT_Buffer*)buffer;
  PJRT_Error* e = h->api->PJRT_Buffer_Destroy(&args);
  take_pjrt_error(h->api, e, NULL, "PJRT_Buffer_Destroy");
}

int te_pjrt_buffer_to_host_f32(TePjrt* h, TePjrtBuffer* buffer, float* out,
                               size_t n_floats, char** err) {
  if (err) *err = NULL;
  if (!h || !buffer || !out) {
    set_err(err, "te_pjrt_buffer_to_host_f32: bad argument");
    return 1;
  }
  PJRT_Buffer_ToHostBuffer_Args args;
  memset(&args, 0, sizeof(args));
  args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  args.src = (PJRT_Buffer*)buffer;
  args.host_layout = NULL; /* dense major-to-minor, matching the program */
  args.dst = out;
  args.dst_size = n_floats * sizeof(float);
  if (take_pjrt_error(h->api, h->api->PJRT_Buffer_ToHostBuffer(&args), err,
                      "PJRT_Buffer_ToHostBuffer")) {
    return 1;
  }
  if (await_event(h, args.event, err, "device-to-host transfer")) return 1;
  return 0;
}

/* ---------------- execute ---------------- */

int te_pjrt_execute(TePjrt* h, TePjrtExecutable* exec,
                    TePjrtBuffer* const* input_buffers, size_t n_inputs,
                    TePjrtBuffer** output_buffers_out, size_t n_outputs,
                    char** err) {
  if (err) *err = NULL;
  if (!h || !exec || !input_buffers || !output_buffers_out) {
    set_err(err, "te_pjrt_execute: bad argument");
    return 1;
  }

  /* Mark every input non-donatable: weight buffers live across executions
   * and must never be aliased/donated by the runtime. */
  int64_t* non_donatable = NULL;
  if (n_inputs > 0) {
    non_donatable = (int64_t*)malloc(n_inputs * sizeof(int64_t));
    if (!non_donatable) {
      set_err(err, "out of memory");
      return 1;
    }
    for (size_t i = 0; i < n_inputs; i++) non_donatable[i] = (int64_t)i;
  }

  PJRT_ExecuteOptions options;
  memset(&options, 0, sizeof(options));
  options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  options.non_donatable_input_indices = non_donatable;
  options.num_non_donatable_input_indices = n_inputs;

  /* Single device: argument_lists[0] = inputs, output_lists[0] = outputs. */
  PJRT_Buffer* const* argument_lists[1];
  argument_lists[0] = (PJRT_Buffer* const*)input_buffers;
  PJRT_Buffer** output_lists[1];
  output_lists[0] = (PJRT_Buffer**)output_buffers_out;
  for (size_t i = 0; i < n_outputs; i++) output_buffers_out[i] = NULL;
  PJRT_Event* device_complete_events[1] = {NULL};

  PJRT_LoadedExecutable_Execute_Args args;
  memset(&args, 0, sizeof(args));
  args.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  args.executable = (PJRT_LoadedExecutable*)exec;
  args.options = &options;
  args.argument_lists = argument_lists;
  args.num_devices = 1;
  args.num_args = n_inputs;
  args.output_lists = output_lists;
  args.device_complete_events = device_complete_events;
  args.execute_device = NULL; /* compile-time device assignment */

  PJRT_Error* error = h->api->PJRT_LoadedExecutable_Execute(&args);
  free(non_donatable);
  if (take_pjrt_error(h->api, error, err, "PJRT_LoadedExecutable_Execute")) {
    /* Output buffers are not populated on error per the header. */
    return 1;
  }
  if (await_event(h, device_complete_events[0], err, "execution")) {
    for (size_t i = 0; i < n_outputs; i++) {
      te_pjrt_buffer_destroy(h, output_buffers_out[i]);
      output_buffers_out[i] = NULL;
    }
    return 1;
  }
  for (size_t i = 0; i < n_outputs; i++) {
    if (!output_buffers_out[i]) {
      set_err(err, "execute returned NULL output buffer %zu", i);
      for (size_t j = 0; j < n_outputs; j++) {
        te_pjrt_buffer_destroy(h, output_buffers_out[j]);
        output_buffers_out[j] = NULL;
      }
      return 1;
    }
  }
  return 0;
}
