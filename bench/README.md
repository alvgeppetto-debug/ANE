# bench/ — M3 Ultra ANE Benchmarks & Research

Independent benchmarking and analysis of the ANE training framework on Apple M3 Ultra.

## Results

| File | Description |
|------|-------------|
| `results/m3ultra_results.json` | 100-step training benchmark (Stories110M, 12 layers) |
| `results/dual_die_results.json` | Dual-die ANE scaling investigation (5 model sizes) |
| `results/tiling_results.json` | Kernel tiling benchmark (**negative result** — 4-12x slower) |

### Key Numbers

- **99.5 ms/step** steady-state on M3 Ultra (vs 107 ms on M4 — repo baseline)
- **0.93 ANE TFLOPS** — 5.9% of chip's 15.8 TFLOPS per die
- **47% of step time on CPU** — elementwise ops dominate
- **32% overhead** from exec() restart every 10 steps
- **Dual-die automatic routing** works (1.96x at 256ch) but only 8% gain at 768ch
- **Kernel tiling is not viable** — launch overhead dominates small tile compute

## Probe Programs

Custom Objective-C programs that reverse-engineer ANE hardware behavior:

| File | What it does |
|------|-------------|
| `probes/ane_probe.m` | Dumps all ANE private framework classes/methods |
| `probes/ane_device_probe.m` | Reads `_ANEDeviceInfo` — numANEs, cores, arch type |
| `probes/ane_conn_probe.m` | Maps `_ANEDaemonConnection` topology |
| `probes/ane_model_probe.m` | Inspects `_ANEInMemoryModel` attributes after compile |
| `probes/ane_multidie_probe.m` | First attempt at multi-die parallel dispatch |
| `probes/ane_multidie2.m` | Working dual-die parallel proof (1.96x at 256ch) |
| `probes/ane_device_routing.m` | Full 4-way parallel test, device routing analysis |
| `probes/ane_dual_die_bench.m` | Scaling sweep — 5 sizes, sequential vs parallel |
| `probes/ane_tile_bench.m` | Kernel tiling benchmark (conclusive negative) |

### Building probes (macOS only)

```bash
clang -framework Foundation -framework IOSurface \
  -F/System/Library/PrivateFrameworks \
  -framework AppleNeuralEngine \
  -Wno-deprecated-declarations -O2 \
  -o probe probes/ane_device_probe.m
./probe
```

## Documents

| File | Description |
|------|-------------|
| `PR_PLAN.md` | Structured plan for 3 focused PRs |
| `HANDOFF.md` | Implementation guide with exact file:line references |

## Hardware

- Apple M3 Ultra — 28 CPU cores, 60 GPU cores, 32-core dual-die ANE
- 96 GB unified memory
- macOS 26.3 (Build 25D125)
- ANE architecture: h15g, h15 subtype, 2 ANE units
