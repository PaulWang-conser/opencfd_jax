/* WENO7 面重构手写 FP64 核的 typed XLA FFI handler（见 src/weno7_ffi.py）。
 *
 * XLA 调进来时给的是 XLA 自己的 CUDA stream、输入输出缓冲区的指针和属性；这里只做一件事：
 * 按 Python 侧事先配好的 cubin 和函数名，用 CUDA Driver API 把核启动到那条 stream 上。
 * 不做同步、不分配显存、不碰 Python。
 *
 * 签名：XLA_FFI_Error* handler(XLA_FFI_CallFrame*)
 *   输入 2 个（正、负分裂通量 g，各 (rows, nx+2*LAP) 行主序），输出 2 个（各自的面通量）。
 *   属性：rows(int) nx(int) eps(double)
 *
 * 注册时 XLA 会带着 metadata 扩展调一次 handler，要 handler 自己报 API 版本和 traits；
 * 不报的话版本是 0.0，注册直接被拒（报错还是 nanobind 翻译不了的那种）。
 */
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xla/ffi/api/c_api.h"

/* 和核里的 FPT、启动的 block 尺寸必须一致，由 Python 侧编译时用 -D 传进来。 */
#ifndef WENO7_FFI_FPT
#define WENO7_FFI_FPT 4
#endif
#ifndef WENO7_FFI_BLOCK
#define WENO7_FFI_BLOCK 128
#endif

typedef int CUresult;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;

static void *g_lib = NULL;
static CUresult (*p_cuModuleLoadData)(CUmodule *, const void *) = NULL;
static CUresult (*p_cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = NULL;
static CUresult (*p_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                    unsigned, unsigned, unsigned, unsigned,
                                    CUstream, void **, void **) = NULL;
static CUfunction g_func = NULL;
static char g_cubin[4096] = {0};
static char g_function[256] = {0};

static XLA_FFI_Error *err(const XLA_FFI_CallFrame *frame, const char *msg) {
    XLA_FFI_Error_Create_Args args;
    args.struct_size = XLA_FFI_Error_Create_Args_STRUCT_SIZE;
    args.extension_start = NULL;
    args.message = msg;
    args.errc = XLA_FFI_Error_Code_INTERNAL;
    return frame->api->XLA_FFI_Error_Create(&args);
}

static int fill_metadata(XLA_FFI_CallFrame *frame) {
    XLA_FFI_InternalExtension *ext = frame->extension_start;
    while (ext) {
        if (ext->type == XLA_FFI_Extension_Metadata) {
            XLA_FFI_Metadata_Extension *mext = (XLA_FFI_Metadata_Extension *)ext;
            XLA_FFI_Metadata *md = mext->metadata;
            md->api_version.major_version = XLA_FFI_API_MAJOR;
            md->api_version.minor_version = XLA_FFI_API_MINOR;
            md->traits = 0;
            md->state_type_id.type_id = 0;
            return 1;
        }
        ext = ext->next;
    }
    return 0;
}

/* Python 侧在注册 target 之前调一次：告诉 handler 核在哪个 cubin 里、叫什么名字。
 * 返回 0 表示成功。cubin 第一次用到时才真正载入（那时已经在 XLA 的线程上，context 是对的）。 */
int weno7_ffi_set_kernel(const char *cubin_path, const char *function_name) {
    if (!cubin_path || !function_name) return -1;
    if (strlen(cubin_path) >= sizeof g_cubin) return -2;
    if (strlen(function_name) >= sizeof g_function) return -3;
    snprintf(g_cubin, sizeof g_cubin, "%s", cubin_path);
    snprintf(g_function, sizeof g_function, "%s", function_name);
    g_func = NULL;                      /* 换核了，下次调用重新载入 */
    return 0;
}

static int ensure_loaded(void) {
    if (g_func) return 0;
    if (!g_cubin[0] || !g_function[0]) return -1;
    if (!g_lib) {
        g_lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!g_lib) return -2;
        p_cuModuleLoadData = (CUresult (*)(CUmodule *, const void *))dlsym(g_lib, "cuModuleLoadData");
        p_cuModuleGetFunction = (CUresult (*)(CUfunction *, CUmodule, const char *))dlsym(g_lib, "cuModuleGetFunction");
        p_cuLaunchKernel = (CUresult (*)(CUfunction, unsigned, unsigned, unsigned,
                                        unsigned, unsigned, unsigned, unsigned,
                                        CUstream, void **, void **))dlsym(g_lib, "cuLaunchKernel");
        if (!p_cuModuleLoadData || !p_cuModuleGetFunction || !p_cuLaunchKernel) return -3;
    }
    FILE *f = fopen(g_cubin, "rb");
    if (!f) return -4;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(buf);
        return -5;
    }
    fclose(f);
    CUmodule mod = NULL;
    int rc = p_cuModuleLoadData(&mod, buf);
    free(buf);
    if (rc) return -6;
    rc = p_cuModuleGetFunction(&g_func, mod, g_function);
    if (rc) return -7;
    return 0;
}

static int attr_is(const XLA_FFI_ByteSpan *name, const char *want) {
    size_t n = strlen(want);
    return name->len == n && memcmp(name->ptr, want, n) == 0;
}

static int64_t scalar_int(const void *attr) {
    const XLA_FFI_Scalar *s = (const XLA_FFI_Scalar *)attr;
    switch (s->dtype) {
        case XLA_FFI_DataType_S32: return *(const int32_t *)s->value;
        case XLA_FFI_DataType_S64: return *(const int64_t *)s->value;
        case XLA_FFI_DataType_U32: return *(const uint32_t *)s->value;
        case XLA_FFI_DataType_U64: return (int64_t)*(const uint64_t *)s->value;
        default: return -1;
    }
}

static double scalar_double(const void *attr) {
    const XLA_FFI_Scalar *s = (const XLA_FFI_Scalar *)attr;
    switch (s->dtype) {
        case XLA_FFI_DataType_F64: return *(const double *)s->value;
        case XLA_FFI_DataType_F32: return (double)*(const float *)s->value;
        default: return 0.0;
    }
}

XLA_FFI_Error *weno7_ffi_handler(XLA_FFI_CallFrame *frame) {
    if (fill_metadata(frame)) return NULL;
    if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (frame->args.size != 2 || frame->rets.size != 2)
        return err(frame, "weno7_ffi: 期望 2 个输入 2 个输出");
    const XLA_FFI_Buffer *gp = (const XLA_FFI_Buffer *)frame->args.args[0];
    const XLA_FFI_Buffer *gm = (const XLA_FFI_Buffer *)frame->args.args[1];
    const XLA_FFI_Buffer *op = (const XLA_FFI_Buffer *)frame->rets.rets[0];
    const XLA_FFI_Buffer *om = (const XLA_FFI_Buffer *)frame->rets.rets[1];

    int64_t rows = -1, nx = -1;
    double eps = 0.0;
    for (int64_t i = 0; i < frame->attrs.size; ++i) {
        const XLA_FFI_ByteSpan *name = frame->attrs.names[i];
        const void *attr = frame->attrs.attrs[i];
        if (attr_is(name, "rows")) rows = scalar_int(attr);
        else if (attr_is(name, "nx")) nx = scalar_int(attr);
        else if (attr_is(name, "eps")) eps = scalar_double(attr);
    }
    if (rows < 1 || nx < 1) return err(frame, "weno7_ffi: 缺 rows / nx 属性");

    XLA_FFI_Stream_Get_Args sargs;
    sargs.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
    sargs.extension_start = NULL;
    sargs.ctx = frame->ctx;
    sargs.stream = NULL;
    XLA_FFI_Error *serr = frame->api->XLA_FFI_Stream_Get(&sargs);
    if (serr) return serr;

    int rc = ensure_loaded();
    if (rc) return err(frame, "weno7_ffi: 载入 cubin 失败");

    int irows = (int)rows, inx = (int)nx;
    long faces = (long)nx + 1;
    long groups = (faces + WENO7_FFI_FPT - 1) / WENO7_FFI_FPT;   /* 每个线程算 FPT 个面 */
    long total = (long)rows * groups;
    unsigned grid = (unsigned)((total + WENO7_FFI_BLOCK - 1) / WENO7_FFI_BLOCK);
    void *params[7];
    params[0] = (void *)&gp->data;
    params[1] = (void *)&gm->data;
    params[2] = (void *)&op->data;
    params[3] = (void *)&om->data;
    params[4] = &eps;
    params[5] = &irows;
    params[6] = &inx;
    rc = p_cuLaunchKernel(g_func, grid, 1, 1, WENO7_FFI_BLOCK, 1, 1, 0,
                          (CUstream)sargs.stream, params, NULL);
    if (rc) return err(frame, "weno7_ffi: cuLaunchKernel 失败");
    return NULL;
}
