/* WENO7 面重构手写 FP64 核的 typed XLA FFI handler（见 src/weno7_ffi.py）。
 *
 * XLA 调进来时给的是 XLA 自己的 CUDA stream、输入输出缓冲区的指针和属性；这里只做一件事：
 * 按 Python 侧事先配好的 cubin 和函数名，用 CUDA Driver API 把核启动到那条 stream 上。
 * 不做同步、不分配显存、不碰 Python。
 *
 * 签名：XLA_FFI_Error* handler(XLA_FFI_CallFrame*)
 *   输入 2 个（正、负分裂通量 g，各 (rows, nx+2*LAP) 行主序），输出 2 个（各自的面通量，
 *   各 (rows, nx+1)）。属性：rows(int) nx(int) eps(double)。
 *
 * launch 以前逐项核对：两入两出的 dtype 和元素数、三个属性都在且类型对、eps 有限且为正、
 * 核里的 int 索引放得下。哪一项不对就返回 FFI 错误，不启动核。
 *
 * 注册时 XLA 会带着 metadata 扩展调一次 handler，要 handler 自己报 API 版本和 traits；
 * 不报的话版本是 0.0，注册直接被拒（报错还是 nanobind 翻译不了的那种）。
 */
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xla/ffi/api/c_api.h"

/* 和核里的 FPT、LAP、启动的 block 尺寸必须一致，由 Python 侧编译时用 -D 传进来。 */
#ifndef WENO7_FFI_FPT
#define WENO7_FFI_FPT 4
#endif
#ifndef WENO7_FFI_LAP
#define WENO7_FFI_LAP 4
#endif
#ifndef WENO7_FFI_BLOCK
#define WENO7_FFI_BLOCK 128
#endif

typedef int CUresult;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUcontext;

static void *g_lib = NULL;
static CUresult (*p_cuModuleLoadData)(CUmodule *, const void *) = NULL;
static CUresult (*p_cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = NULL;
static CUresult (*p_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                    unsigned, unsigned, unsigned, unsigned,
                                    CUstream, void **, void **) = NULL;
static CUresult (*p_cuCtxGetCurrent)(CUcontext *) = NULL;
static CUresult (*p_cuModuleUnload)(CUmodule) = NULL;
static CUfunction g_func = NULL;
static CUcontext g_ctx = NULL;                 /* 载入 g_func 时的 context */
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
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
 * 配置只定一次：同一份配置再调放行（重试），换核拒绝——launch 那一侧只读 g_func，
 * 配置定死以后两边不会再抢。返回 0 表示成功。 */
int weno7_ffi_set_kernel(const char *cubin_path, const char *function_name) {
    if (!cubin_path || !function_name) return -1;
    if (strlen(cubin_path) >= sizeof g_cubin) return -2;
    if (strlen(function_name) >= sizeof g_function) return -3;
    pthread_mutex_lock(&g_mu);
    if (g_cubin[0]) {
        int same = strcmp(g_cubin, cubin_path) == 0 && strcmp(g_function, function_name) == 0;
        pthread_mutex_unlock(&g_mu);
        return same ? 0 : -20;
    }
    snprintf(g_cubin, sizeof g_cubin, "%s", cubin_path);
    snprintf(g_function, sizeof g_function, "%s", function_name);
    pthread_mutex_unlock(&g_mu);
    return 0;
}

/* 载入 cubin 并取函数；已经为当前 context 载入过就直接返回 0。
 * 整个过程持锁：两个线程同时冷启动也只载入一次。返回非 0 时 why 里写失败的那一步。 */
static int ensure_loaded(char *why, size_t why_len) {
    pthread_mutex_lock(&g_mu);
    int rc = 0;
    if (!g_lib) {
        void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!lib) {
            snprintf(why, why_len, "weno7_ffi: dlopen libcuda.so.1 失败");
            pthread_mutex_unlock(&g_mu);
            return -12;
        }
        /* 符号先解到局部变量，全部解出来才发布：中途失败时 g_lib 仍是 NULL，下次调用会重新解析，
         * 不会拿着空函数指针去调。 */
        CUresult (*load)(CUmodule *, const void *) =
            (CUresult (*)(CUmodule *, const void *))dlsym(lib, "cuModuleLoadData");
        CUresult (*getfn)(CUfunction *, CUmodule, const char *) =
            (CUresult (*)(CUfunction *, CUmodule, const char *))dlsym(lib, "cuModuleGetFunction");
        CUresult (*launch)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,
                           unsigned, unsigned, CUstream, void **, void **) =
            (CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,
                          unsigned, unsigned, CUstream, void **, void **))dlsym(lib, "cuLaunchKernel");
        CUresult (*getctx)(CUcontext *) = (CUresult (*)(CUcontext *))dlsym(lib, "cuCtxGetCurrent");
        CUresult (*unload)(CUmodule) = (CUresult (*)(CUmodule))dlsym(lib, "cuModuleUnload");
        if (!load || !getfn || !launch || !getctx || !unload) {
            dlclose(lib);                      /* 缺符号就放掉，免得重试时越攒越多 */
            snprintf(why, why_len, "weno7_ffi: libcuda.so.1 里缺符号");
            pthread_mutex_unlock(&g_mu);
            return -13;
        }
        p_cuModuleLoadData = load;
        p_cuModuleGetFunction = getfn;
        p_cuLaunchKernel = launch;
        p_cuCtxGetCurrent = getctx;
        p_cuModuleUnload = unload;
        g_lib = lib;
    }
    CUcontext ctx = NULL;
    rc = p_cuCtxGetCurrent(&ctx);
    if (rc || !ctx) {
        snprintf(why, why_len, "weno7_ffi: 当前线程没有 CUDA context（rc=%d）", rc);
        pthread_mutex_unlock(&g_mu);
        return -18;
    }
    if (g_func && g_ctx == ctx) {
        pthread_mutex_unlock(&g_mu);
        return 0;
    }
    if (g_func && g_ctx != ctx) {
        snprintf(why, why_len, "weno7_ffi: 换了一个 CUDA context（第一刀只支持一个）");
        pthread_mutex_unlock(&g_mu);
        return -10;
    }
    if (!g_cubin[0] || !g_function[0]) {
        snprintf(why, why_len, "weno7_ffi: 还没配核（先调 weno7_ffi_set_kernel）");
        pthread_mutex_unlock(&g_mu);
        return -11;
    }
    FILE *f = fopen(g_cubin, "rb");
    if (!f) {
        snprintf(why, why_len, "weno7_ffi: 打不开 cubin %s", g_cubin);
        pthread_mutex_unlock(&g_mu);
        return -14;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) {
        fclose(f);
        snprintf(why, why_len, "weno7_ffi: cubin %s 是空的", g_cubin);
        pthread_mutex_unlock(&g_mu);
        return -15;
    }
    void *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(buf);
        snprintf(why, why_len, "weno7_ffi: 读 cubin %s 失败", g_cubin);
        pthread_mutex_unlock(&g_mu);
        return -15;
    }
    fclose(f);
    CUmodule mod = NULL;
    rc = p_cuModuleLoadData(&mod, buf);
    free(buf);
    if (rc) {
        snprintf(why, why_len, "weno7_ffi: cuModuleLoadData 失败（rc=%d）", rc);
        pthread_mutex_unlock(&g_mu);
        return -16;
    }
    rc = p_cuModuleGetFunction(&g_func, mod, g_function);
    if (rc) {
        p_cuModuleUnload(mod);              /* 取不到函数就把模块卸掉，免得重试时越攒越多 */
        snprintf(why, why_len, "weno7_ffi: cuModuleGetFunction(%s) 失败（rc=%d）", g_function, rc);
        g_func = NULL;
        pthread_mutex_unlock(&g_mu);
        return -17;
    }
    g_ctx = ctx;
    pthread_mutex_unlock(&g_mu);
    return 0;
}

static int attr_is(const XLA_FFI_ByteSpan *name, const char *want) {
    size_t n = strlen(want);
    return name->len == n && memcmp(name->ptr, want, n) == 0;
}

/* 整数属性：类型不是 32/64 位有符号或无符号就返回 0（调用方报错，不当 0 用）。 */
static int scalar_int(const void *attr, int64_t *out) {
    const XLA_FFI_Scalar *s = (const XLA_FFI_Scalar *)attr;
    switch (s->dtype) {
        case XLA_FFI_DataType_S32: *out = *(const int32_t *)s->value; return 1;
        case XLA_FFI_DataType_S64: *out = *(const int64_t *)s->value; return 1;
        case XLA_FFI_DataType_U32: *out = *(const uint32_t *)s->value; return 1;
        case XLA_FFI_DataType_U64: *out = (int64_t)*(const uint64_t *)s->value; return 1;
        default: return 0;
    }
}

/* 浮点属性：只认 F64 和 F32。 */
static int scalar_double(const void *attr, double *out) {
    const XLA_FFI_Scalar *s = (const XLA_FFI_Scalar *)attr;
    switch (s->dtype) {
        case XLA_FFI_DataType_F64: *out = *(const double *)s->value; return 1;
        case XLA_FFI_DataType_F32: *out = (double)*(const float *)s->value; return 1;
        default: return 0;
    }
}

/* 形状对不对：秩至少 1，前导维的乘积等于 rows，末轴等于 last。
 * 只比元素总数不够——(28, 4) 和 (4, 28) 的元素数相同，末轴错位时核会把行读错。 */
static int shape_is(const XLA_FFI_Buffer *b, int64_t rows, int64_t last) {
    if (b->rank < 1 || !b->dims) return 0;
    if (b->dims[b->rank - 1] != last) return 0;
    int64_t lead = 1;
    for (int64_t i = 0; i < b->rank - 1; ++i) {
        int64_t dim = b->dims[i];
        if (dim < 1 || dim > rows / lead) return 0;   /* 先用除法限界，免得乘积溢出 */
        lead *= dim;
    }
    return lead == rows;
}

static int is_f64(const XLA_FFI_Buffer *b) {
    return b->dtype == XLA_FFI_DataType_F64;
}

XLA_FFI_Error *weno7_ffi_handler(XLA_FFI_CallFrame *frame) {
    if (fill_metadata(frame)) return NULL;
    if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (frame->args.size != 2 || frame->rets.size != 2)
        return err(frame, "weno7_ffi: 期望 2 个输入 2 个输出");
    /* 先核类别再解读指针：参数和返回值都必须是缓冲区 */
    if (frame->args.types[0] != XLA_FFI_ArgType_BUFFER
        || frame->args.types[1] != XLA_FFI_ArgType_BUFFER
        || frame->rets.types[0] != XLA_FFI_RetType_BUFFER
        || frame->rets.types[1] != XLA_FFI_RetType_BUFFER)
        return err(frame, "weno7_ffi: 参数和返回值都必须是缓冲区");
    const XLA_FFI_Buffer *gp = (const XLA_FFI_Buffer *)frame->args.args[0];
    const XLA_FFI_Buffer *gm = (const XLA_FFI_Buffer *)frame->args.args[1];
    const XLA_FFI_Buffer *op = (const XLA_FFI_Buffer *)frame->rets.rets[0];
    const XLA_FFI_Buffer *om = (const XLA_FFI_Buffer *)frame->rets.rets[1];

    int64_t rows = 0, nx = 0;
    double eps = 0.0;
    int got_rows = 0, got_nx = 0, got_eps = 0, bad = 0;
    for (int64_t i = 0; i < frame->attrs.size; ++i) {
        const XLA_FFI_ByteSpan *name = frame->attrs.names[i];
        if (!attr_is(name, "rows") && !attr_is(name, "nx") && !attr_is(name, "eps"))
            continue;
        /* 先确认类别是标量，再按 XLA_FFI_Scalar 解读：数组、字典、字符串的内存布局不是那样 */
        if (frame->attrs.types[i] != XLA_FFI_AttrType_SCALAR)
            return err(frame, "weno7_ffi: rows / nx / eps 必须是标量属性");
        const void *attr = frame->attrs.attrs[i];
        if (attr_is(name, "rows")) { got_rows = 1; bad |= !scalar_int(attr, &rows); }
        else if (attr_is(name, "nx")) { got_nx = 1; bad |= !scalar_int(attr, &nx); }
        else { got_eps = 1; bad |= !scalar_double(attr, &eps); }
    }
    if (!got_rows || !got_nx || !got_eps)
        return err(frame, "weno7_ffi: 缺 rows / nx / eps 属性");
    if (bad)
        return err(frame, "weno7_ffi: rows / nx 要整数、eps 要浮点");
    if (rows < 1 || nx < 1)
        return err(frame, "weno7_ffi: rows 和 nx 必须为正");
    if (!isfinite(eps) || !(eps > 0.0))
        return err(frame, "weno7_ffi: eps 必须有限且为正");
    /* 先把单个量约束住，后面算乘积才不会溢出 */
    if (rows > INT_MAX || nx > INT_MAX - 2 * WENO7_FFI_LAP)
        return err(frame, "weno7_ffi: rows / nx 超出核里 int 索引的范围");

    long faces = (long)nx + 1;
    long groups = (faces + WENO7_FFI_FPT - 1) / WENO7_FFI_FPT;   /* 每个线程算 FPT 个面 */
    long total = (long)rows * groups;
    if (total > INT_MAX)
        return err(frame, "weno7_ffi: rows × 组数 超出核里 int 索引的范围");

    if (!is_f64(gp) || !is_f64(gm) || !is_f64(op) || !is_f64(om))
        return err(frame, "weno7_ffi: 输入输出都必须是 float64");
    /* 形状按秩、前导维和末轴核：元素总数相同但末轴错位的缓冲区（比如 (28, 4) 和 (4, 28)）不能放过 */
    if (!shape_is(gp, rows, nx + 2 * WENO7_FFI_LAP) || !shape_is(gm, rows, nx + 2 * WENO7_FFI_LAP))
        return err(frame, "weno7_ffi: 输入的形状和 rows × (nx + 2*LAP) 对不上");
    if (!shape_is(op, rows, nx + 1) || !shape_is(om, rows, nx + 1))
        return err(frame, "weno7_ffi: 输出的形状和 rows × (nx + 1) 对不上");

    XLA_FFI_Stream_Get_Args sargs;
    sargs.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
    sargs.extension_start = NULL;
    sargs.ctx = frame->ctx;
    sargs.stream = NULL;
    XLA_FFI_Error *serr = frame->api->XLA_FFI_Stream_Get(&sargs);
    if (serr) return serr;

    char why[512];
    int rc = ensure_loaded(why, sizeof why);
    if (rc) return err(frame, why);

    int irows = (int)rows, inx = (int)nx;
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
    if (rc) {
        snprintf(why, sizeof why, "weno7_ffi: cuLaunchKernel 失败（rc=%d）", rc);
        return err(frame, why);
    }
    return NULL;
}
