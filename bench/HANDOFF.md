# Handoff: ANE Training Framework Improvements

**For:** AI agent tasked with implementing PR fixes  
**Repo:** `/Users/alvarogpt/Code/ANE` (fork of maderix/ANE)  
**Upstream:** https://github.com/maderix/ANE  
**Date:** 2026-03-02  
**Hardware tested on:** Apple M3 Ultra (32-core dual-die ANE, 96 GB RAM, macOS 26.3)

## Context

This is a community-contributed PR to improve the maderix/ANE framework — a reverse-engineered
Apple Neural Engine training system for Stories110M (Llama2-architecture, 109M params).
The framework uses private `AppleNeuralEngine.framework` APIs in Objective-C.

We benchmarked 100 training steps on M3 Ultra and found:
- **99.5 ms/step** steady-state, **0.93 ANE TFLOPS** (5.9% of chip capacity)
- **47% of step time spent on CPU** (elementwise ops, not ANE)  
- **32% overhead from exec() restart** every 10 steps (ANE has ~119 compile limit per process)
- Multiple correctness/safety issues that could cause silent data corruption

Benchmark data is in `bench/results/`. Probe programs in `bench/probes/`.

---

## PR 1: Correctness & Safety

These fixes prevent silent failures and data corruption. Small, reviewable.

### Fix 1.1: Return errors from ane_compile()

**File:** `training/ane_runtime.h`  
**Line ~77-79:** Compile failure does `fprintf(stderr, ...)` + returns NULL, but callers don't check.  
**Line ~105-108:** IOSurfaces allocated BEFORE compile — leaked if compile fails.

**Current pattern:**
```c
// ~line 77
if (error) {
    fprintf(stderr, "Compile error: %s\n", [[error description] UTF8String]);
    return NULL;  // caller doesn't check
}
// ~line 105-108
IOSurfaceRef ioI = IOSurfaceCreate(...);  // allocated before compile, leaked on error
IOSurfaceRef ioO = IOSurfaceCreate(...);
```

**Fix:**
1. Move IOSurface allocation AFTER successful compile
2. Make callers check return value (in forward.h, tiny_train.m)
3. On compile error, return NULL and log which kernel failed

### Fix 1.2: Check ane_eval() errors

**File:** `training/forward.h`  
**Lines ~12-13:** `ane_eval()` called, return value ignored. If ANE evaluation fails (driver error, resource exhaustion), training continues with garbage data.

**Fix:** Check return value. On failure, log which layer + kernel failed and abort step (not process — allow checkpoint save first).

### Fix 1.3: Thread-safe RMSNorm buffer

**File:** `training/stories_cpu_ops.h`  
**Line 4:** `static float g_rms_tmp[2048] __attribute__((aligned(64)));` — global mutable state.  
**Lines 6-18:** `rmsnorm()` reads/writes g_rms_tmp.

**Fix:** Replace global with stack allocation:
```c
void rmsnorm(float *out, float *x, float *w, int D, int S) {
    float rms_tmp[D];  // VLA, safe for D ≤ 2048 (8 KB stack)
    // ... rest unchanged ...
}
```
Or use `_Thread_local` if VLA is undesirable.

### Fix 1.4: Bounds-check token indices

**File:** `training/stories_cpu_ops.h`  
**Line ~101:** `targets[t]` used as array index into logits without bounds check.  
**Lines ~117-124:** `embed_lookup()` uses token as index into embedding table.

**Fix:**
```c
// In cross_entropy_loss, before use:
assert(targets[t] >= 0 && targets[t] < V && "target token ID out of vocab range");

// In embed_lookup:
assert(token >= 0 && token < vocab_size && "token ID out of embedding range");
```

### Fix 1.5: Validate fread() returns

**File:** `training/model.h`  
**Lines ~91, 100-108:** Multiple `fread()` calls with no return value check. A truncated weight file would silently produce garbage.

**Fix:**
```c
size_t n = fread(buffer, sizeof(float), count, fp);
if (n != count) {
    fprintf(stderr, "ERROR: fread short read: got %zu, expected %zu (file truncated?)\n", n, count);
    fclose(fp);
    return -1;  // or exit
}
```

### Fix 1.6: Atomic checkpoint writes

**File:** `training/tiny_train.m`  
**Lines ~213-220:** `save_checkpoint()` writes directly to target file. If killed mid-write, checkpoint is corrupted.

**Fix:**
```c
void save_checkpoint(const char *path, ...) {
    char tmp_path[256];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    FILE *fp = fopen(tmp_path, "wb");
    // ... write all data ...
    fclose(fp);
    rename(tmp_path, path);  // atomic on POSIX
}
```

### Fix 1.7: Non-destructive recompile

**File:** `training/model.h`  
**Lines ~165-173:** `model_recompile_kernels()` frees ALL old kernels first, then compiles new ones. If any new compile fails, model is in broken state.

**Fix:** Compile new kernels into temporary array. Only after ALL succeed, swap pointers and free old kernels.

---

## PR 2: CPU Performance

CPU elementwise ops take 47% of step time (21.6 ms out of 99.5 ms). These fixes target the 3 biggest CPU bottlenecks using Apple's Accelerate framework.

### Fix 2.1: Vectorize Adam optimizer

**File:** `training/tiny_train.m` (or `training/stories_cpu_ops.h` if Adam is there)  
**Current:** Scalar for-loop over ~2.4M parameters:
```c
for (int i = 0; i < n; i++) {
    m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
    v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
    param[i] -= lr * m[i] / (sqrtf(v[i]) + eps);
}
```

**Fix:** Replace with vDSP batch ops from `<Accelerate/Accelerate.h>`:
```c
#include <Accelerate/Accelerate.h>

// m = beta1 * m + (1-beta1) * grad
float one_minus_b1 = 1.0f - beta1;
vDSP_vsmul(m, 1, &beta1, m, 1, n);        // m *= beta1
vDSP_vsma(grad, 1, &one_minus_b1, m, 1, m, 1, n);  // m += (1-b1)*grad

// v = beta2 * v + (1-beta2) * grad^2
vDSP_vsq(grad, 1, tmp, 1, n);              // tmp = grad^2
float one_minus_b2 = 1.0f - beta2;
vDSP_vsmul(v, 1, &beta2, v, 1, n);         // v *= beta2
vDSP_vsma(tmp, 1, &one_minus_b2, v, 1, v, 1, n);   // v += (1-b2)*tmp

// param -= lr * m_hat / (sqrt(v_hat) + eps)
vDSP_vsqrt(v_hat, 1, sqrt_v, 1, n);        // sqrt(v_hat)
vDSP_vsadd(sqrt_v, 1, &eps, sqrt_v, 1, n); // + eps
vDSP_vdiv(sqrt_v, 1, m_hat, 1, update, 1, n);  // m_hat / (sqrt_v + eps)
vDSP_vsma(update, 1, &neg_lr, param, 1, param, 1, n);  // param -= lr * update
```

**Expected:** ~3-4x faster → saves ~2.5 ms/step.  
**Note:** Allocate `tmp`, `sqrt_v`, `update` buffers ONCE at init, not per call.

### Fix 2.2: Cache-friendly RMSNorm

**File:** `training/stories_cpu_ops.h`  
**Lines 6-18:** Current `rmsnorm()` accesses `x[i*S + pos]` with stride S. For S=256, this causes L2/L3 cache misses on the inner loop.

**Fix option A** (simpler): Use `vDSP_svesq` with stride parameter:
```c
float ss;
vDSP_svesq(x + pos, S, &ss, D);  // sum of squares with stride S
ss = 1.0f / sqrtf(ss / D + 1e-5f);
vDSP_vsmul(x + pos, S, &ss, out + pos, S, D);  // scale with stride
// Then elementwise multiply with w:
vDSP_vmul(out + pos, S, w, 1, out + pos, S, D);
```

**Fix option B** (faster but more code): Transpose to contiguous layout, process, transpose back. Use `vDSP_mtrans()`.

**Expected:** ~2-3x faster RMSNorm → saves ~1-3 ms/step.

### Fix 2.3: Eliminate cross-entropy transpose

**File:** `training/stories_cpu_ops.h`  
**Lines ~74-115:** `cross_entropy_loss()` transposes the 32K×256 logits matrix twice.

**Fix:** Compute softmax directly in column-major layout using strided vDSP operations. The key operations (max, subtract, exp, sum, log) all support stride parameters.

### Fix 2.4: Save attention softmax from forward

**Files:** `training/forward.h` (lines ~62-73), `training/backward.h` (lines ~51-60)  
**Current:** Forward computes softmax scores in attention, discards them. Backward recomputes from scratch.

**Fix:** 
1. In `forward.h`, save softmax output to a per-layer buffer (add parameter to function signature).
2. In `backward.h`, accept saved softmax as input instead of recomputing.
3. Memory cost: 12 layers × heads × S×S × sizeof(float) = 12 × 12 × 256×256 × 4 = ~38 MB. Manageable on 96 GB machine.

### Fix 2.5: Use cblas_sgemm for dW

**File:** `training/backward.h`  
**Lines ~6-9:** `cpu_accum_dW()` computes weight gradient with nested loops.

**Fix:**
```c
// dW += x^T @ dout  (both are [S, D] or similar)
cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
            D, D, S, 1.0f, x, D, dout, D, 1.0f, dW, D);
```

**Expected:** 5-10x faster for this operation.

---

## PR 3: Compile & IO Overhead

### Fix 3.1: Increase ACCUM_STEPS

**File:** `training/stories_config.h` line 19 (or `tiny_train.m` line 268)  
**Current:** ACCUM_STEPS = 10  
**Fix:** Change to 20 (or make configurable via env var).

With 72 kernels per step × 20 steps = 1440 compiles. But it's 72 kernels compiled once, evaluated 20 times. Check: does the compile limit apply to evaluations or compilations? If it's per-compile, ACCUM_STEPS = 20 should be safe since we compile 72 once per batch.

**Impact:** Effective throughput from 562 → ~320 ms/step (1.76x improvement for free).

### Fix 3.2: IOSurface pooling

**File:** `training/ane_runtime.h`  
**Current:** IOSurfaces created fresh for each kernel compile.

**Fix:** Create a simple pool:
```c
typedef struct {
    IOSurfaceRef surfaces[MAX_POOL_SIZE];
    int count;
    int sizes[MAX_POOL_SIZE];  // to match by size
} IOSurfacePool;

IOSurfaceRef pool_get(IOSurfacePool *pool, int width, int height) {
    for (int i = 0; i < pool->count; i++) {
        if (pool->sizes[i] == width * height) {
            IOSurfaceRef s = pool->surfaces[i];
            pool->surfaces[i] = pool->surfaces[--pool->count];  // swap-remove
            return s;
        }
    }
    return IOSurfaceCreate(...);  // fallback: create new
}

void pool_return(IOSurfacePool *pool, IOSurfaceRef s, int size) {
    pool->surfaces[pool->count] = s;
    pool->sizes[pool->count] = size;
    pool->count++;
}
```

### Fix 3.3: Configurable MAX_COMPILES

**File:** `training/stories_config.h` line 19  
**Current:** `#define MAX_COMPILES 100`

**Fix:**
```c
static inline int get_max_compiles(void) {
    const char *env = getenv("ANE_MAX_COMPILES");
    return env ? atoi(env) : 100;
}
```

### Fix 3.4: Parallel kernel compilation

**File:** `training/model.h` lines ~175-182  
**Current:** Sequential compile loop.

**Fix:**
```c
dispatch_queue_t compile_q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
__block _Atomic(int) errors = 0;
dispatch_apply(n_kernels, compile_q, ^(size_t i) {
    NSError *err = nil;
    if (![kernels[i] compileWithQoS:21 options:nil error:&err]) {
        atomic_fetch_add(&errors, 1);
        fprintf(stderr, "Kernel %zu compile failed: %s\n", i, [[err description] UTF8String]);
    }
});
if (errors > 0) { /* handle */ }
```

**Note:** The ANE compiler may serialize internally. Worth trying — measure before/after.

---

## Research Findings (For Context, Not PR)

These findings are documented in `bench/` for the community but should NOT be part of the PRs.

### Dual-Die ANE Routing
- M3 Ultra has 2 ANE dies (16 cores each), confirmed via `_ANEDeviceInfo.numANEs`
- Routing is **automatic** via `aned` daemon — no API needed
- At 256ch: near-perfect 2x scaling. At training-relevant 768ch: only 8% gain
- Memory bandwidth contention between dies is the bottleneck
- Full investigation: `bench/results/dual_die_results.json`

### Kernel Tiling: PROVEN DEAD END
- Hypothesis: split 768×768 conv into smaller tiles to hit the dual-die sweet spot
- Result: 4-12x SLOWER than baseline single kernel
- Root cause: per-kernel launch overhead (~0.17 ms) dominates small tile compute
- Benchmark: `bench/results/tiling_results.json`, source: `bench/probes/ane_tile_bench.m`
- **Do not attempt kernel tiling for dual-die utilization.**

### ANE vs GPU Reality
- ANE peak (dual-die, best case): ~1.01 TFLOPS
- MLX GPU on same M3 Ultra: ~14.2 TFLOPS
- **ANE is 14x slower than GPU for this workload**
- ANE training is a research curiosity, not a production path

---

## File Quick Reference

| File | Purpose | Key Lines |
|------|---------|-----------|
| `training/ane_runtime.h` | ANE compile/eval wrappers | compile: L45, eval: L136, IOSurface alloc: L105-108 |
| `training/stories_cpu_ops.h` | CPU ops (RMSNorm, CE, embedding) | g_rms_tmp: L4, rmsnorm: L6-18, CE: L74-115, embed: L117-124 |
| `training/forward.h` | Forward pass | ane_eval calls: L12-13, attention softmax: L62-73 |
| `training/backward.h` | Backward pass | softmax recompute: L51-60, rmsnorm_bwd: L23-32, dW: L6-9 |
| `training/tiny_train.m` | Main training loop | ACCUM_STEPS: L268, execl: L357/L450, checkpoint: L213-220 |
| `training/model.h` | Model load/compile/recompile | fread: L91/L100-108, recompile: L162-184, compile loop: L175-182 |
| `training/stories_config.h` | Constants | MAX_COMPILES: L19, DIM: L11, HIDDEN: L12, HEADS: L13 |
| `training/ane_mil_gen.h` | MIL code generation | blob format: L14-25, QKV offsets: L131-167, fp16 conv: L23 |
| `training/stories_mil.h` | MIL program strings | Full MIL program templates for all kernel types |

---

## Implementation Order

Recommended sequence for the implementing agent:

1. **PR 1 first** — safety/correctness. Create branch `fix/safety-correctness`.
   - Start with Fix 1.5 (fread validation) — simplest, mechanical, good warm-up.
   - Then Fix 1.1 (error propagation) — touches ane_runtime.h + forward.h.
   - Then remaining fixes in any order.
   - Verify: `make train` should still compile and produce same training output.

2. **PR 2 second** — CPU perf. Branch `perf/cpu-vectorization`.
   - Start with Fix 2.1 (Adam vDSP) — highest impact, self-contained.
   - Then Fix 2.2 (RMSNorm cache) — second highest impact.
   - Measure: run 100 steps, compare ms/step before/after.

3. **PR 3 third** — compile overhead. Branch `perf/compile-io`.
   - Fix 3.1 (ACCUM_STEPS) first — trivial, biggest effective win.
   - Rest in any order.

## Build & Test

```bash
cd training/
make train          # compiles tiny_train
make train_large    # compiles train_large.m (multi-layer)
./train             # needs: model weights in expected path, or use random init
```

The main training binary needs Stories110M weights. For testing compilation only, `make train` is sufficient. The test programs (`test_ane_*.m`) can verify specific ANE operations.
