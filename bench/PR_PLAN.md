# PR Plan: ANE Training Framework Improvements

**Target repo:** maderix/ANE  
**Fork:** alvgeppetto-debug/ANE  
**Based on:** Source audit + M3 Ultra benchmarking (100 steps, Stories110M)

## Strategy

Split into **3 focused PRs** to keep review manageable:

| PR | Title | Scope | Effort |
|----|-------|-------|--------|
| **PR 1** | Correctness & Safety | Error handling, thread safety, validation | Small |
| **PR 2** | Performance: CPU Bottlenecks | vDSP/cblas vectorization, cache-friendly RMSNorm | Medium |
| **PR 3** | Performance: Compile Overhead | Larger ACCUM_STEPS, IOSurface pooling, atomic checkpoints | Medium |

A fourth PR with benchmark infrastructure (`bench/`) can accompany PR 1.

---

## PR 1: Correctness & Safety Fixes

### 1a. Error propagation from ANE compile/eval (HIGH)
**Files:** `ane_runtime.h`, `forward.h`  
- `ane_compile()` / `ane_eval()` silently discard errors (only NSLog).  
- If compile fails, training continues with garbage weights.  
- **Fix:** Return `bool` or error code from `ane_compile`, `ane_eval`, `ane_conv_eval`. Callers must check.

### 1b. IOSurface leak on compile failure (HIGH)
**File:** `ane_runtime.h`  
- `ane_compile()` allocates IOSurfaces before compiling. If compile fails (`compileWithQoS:` returns error), surfaces are never freed.  
- **Fix:** Free surfaces in the error path before returning.

### 1c. Thread-unsafe global RMSNorm buffer (HIGH)
**File:** `stories_cpu_ops.h`  
- `g_rms_tmp` is a `__attribute__((aligned(64)))` global used by `rmsnorm()`.  
- If called from multiple threads (e.g., future data parallelism), data race.  
- **Fix:** Use stack-allocated VLA or `alloca()` (dim ≤ 2048, safe for stack). Or `_Thread_local`.

### 1d. Token bounds checking (HIGH)
**File:** `stories_cpu_ops.h`  
- `cross_entropy_loss()`: `targets[t]` used as index into logits with no bounds check. If `targets[t] >= V`, reads OOB.  
- `embedding_forward()`: Same — `tokens[t]` indexes into embedding table.  
- **Fix:** `assert(targets[t] < V)` / `assert(tokens[t] < vocab_size)` at minimum. Better: clamp + error log.

### 1e. fread() validation (HIGH)
**File:** `model.h`  
- `load_weights()` calls `fread()` but doesn't check return value. Truncated weight files produce silent garbage.  
- **Fix:** Check `fread()` return == expected count. Print file path + expected vs actual bytes on failure.

### 1f. Checkpoint atomicity (MEDIUM)
**File:** `tiny_train.m`  
- Checkpoint writes with `fopen("checkpoint.bin", "wb")` — if process killed mid-write, checkpoint is corrupted with no recovery.  
- **Fix:** Write to `checkpoint.bin.tmp`, then `rename()` (atomic on POSIX).

### 1g. Destructive recompile (MEDIUM)
**File:** `model.h`  
- `recompile_model()` unloads ALL kernels before recompiling. If error occurs mid-recompile, model is in broken state (some kernels missing).  
- **Fix:** Compile new kernels first, then swap + unload old ones.

---

## PR 2: CPU Performance (the 47% bottleneck)

### 2a. Vectorize Adam with vDSP (EASY — saves ~2.5 ms/step)
**File:** `stories_cpu_ops.h` or `tiny_train.m` (wherever Adam loop lives)  
- Current: scalar for-loop over 2.4M params with per-element `sqrtf()`.  
- **Fix:** Use Accelerate framework:
  ```c
  vDSP_vsmsa(grad, 1, &one_minus_beta1, m, 1, m, 1, n);  // m = beta1*m + (1-beta1)*grad
  vDSP_vsq(grad, 1, tmp, 1, n);                            // tmp = grad^2
  vDSP_vsmsa(tmp, 1, &one_minus_beta2, v, 1, v, 1, n);    // v = beta2*v + (1-beta2)*tmp
  vDSP_vsqrt(v_hat, 1, sqrt_v, 1, n);                      // batch sqrt
  ```
- **Impact:** 3-4x faster Adam → ~2.5 ms/step saved.

### 2b. Cache-friendly RMSNorm (EASY — saves ~3 ms)
**File:** `stories_cpu_ops.h`  
- Current: iterates `x[i*S + pos]` with stride S (cache-hostile for large S).  
- **Fix:** Temporary transpose to [S, D] layout, use `vDSP_svesq` per contiguous row, transpose back. Or restructure to process contiguous memory.
- Also: pre-allocate temp buffer once instead of malloc per call.

### 2c. Eliminate cross-entropy transpose (EASY — saves ~2 ms)
**File:** `stories_cpu_ops.h`  
- Transposes 32K×256 logits matrix twice per step.  
- **Fix:** Compute softmax in column-major layout using strided `vDSP_maxv`/`vDSP_vexp`.

### 2d. Vectorize dW accumulation (MEDIUM — saves ~1 ms)
**File:** `backward.h`  
- Weight gradient: O(S×D²) with manual nested loops.  
- **Fix:** Use `cblas_sgemm` — it's literally a matrix multiply.

### 2e. Save softmax from forward, reuse in backward (MEDIUM)
**File:** `forward.h`, `backward.h`  
- Forward computes attention softmax scores, then discards them.  
- Backward recomputes them from scratch (2x waste).  
- **Fix:** Save attention weights in a buffer during forward. Pass to backward.

**Projected impact of PR 2:** ~89.5 ms/step (from 99.5), plus better effective throughput.

---

## PR 3: Compile & IO Overhead

### 3a. Increase ACCUM_STEPS (TRIVIAL — biggest effective throughput win)
**File:** `tiny_train.m`, `stories_config.h`  
- Current: ACCUM_STEPS=10, exec() restart every 10 steps. Compile = 4.6s → **32% overhead**.  
- **Fix:** ACCUM_STEPS=20 (still under the ~119 compile limit for 72 kernels).  
- **Impact:** Effective throughput from 562 → ~320 ms/step (1.76x).

### 3b. IOSurface pooling (MEDIUM — saves ~1 ms/step)
**File:** `ane_runtime.h`, `tiny_train.m`  
- IOSurfaces are created/freed every batch (and sometimes every step in some paths).  
- **Fix:** Pre-allocate a pool of IOSurfaces at startup. Reuse across batches. Only ane_compile() should create new surfaces (for new kernel shapes).

### 3c. Make MAX_COMPILES configurable (EASY)
**File:** `stories_config.h`  
- Hardcoded `#define MAX_COMPILES 100`.  
- **Fix:** Allow override via environment variable or command-line arg: `MAX_COMPILES = getenv("ANE_MAX_COMPILES") ? atoi(...) : 100`.

### 3d. Parallel kernel compilation (MEDIUM)
**File:** `model.h`  
- Kernels compiled sequentially in a loop. Each compile takes ~65 ms (4.6s / 72 kernels).  
- **Fix:** `dispatch_apply(n_kernels, queue, ^(size_t i) { compile_kernel(i); })`. ANE compiler _may_ serialize internally, but worth trying.

---

## What NOT to Include

These are interesting but too invasive for a PR:

- **MIL kernel fusion** — requires rewriting `stories_mil.h` and `ane_mil_gen.h`. Too large.
- **Dual-die dispatch** — our research shows it's automatic via `aned` daemon. At training-relevant sizes (768ch), only ~8% speedup. Not worth the complexity.
- **Kernel tiling** — PROVEN NEGATIVE. Our benchmark shows 4-12x *slower* than single kernel (see `bench/results/tiling_results.json`). Do not attempt.
- **Mixed precision (fp8/int8)** — ANE hardware supports it but MIL API for quantized training doesn't exist.
- **Dynamic shapes** — Would require fundamental architecture change.

---

## Benchmark PR (Optional)

Add `bench/` directory with:
- M3 Ultra training benchmark results
- Dual-die scaling investigation + data
- Tiling benchmark (negative result — saves others from trying)
- Probe programs for hardware investigation
- This PR plan as contributor documentation

This gives the community reproducible benchmarks and saves future contributors from dead ends.
