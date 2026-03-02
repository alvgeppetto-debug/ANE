// ANE Kernel Tiling Benchmark
// Splits 768×768 conv into smaller tiles to hit dual-die sweet spot.
// Tests: baseline 768ch vs 4×384ch tiles vs 9×256ch tiles
// with sequential and parallel (dual-die) dispatch.
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>
#import <mach/mach_time.h>
#import <dispatch/dispatch.h>

static mach_timebase_info_data_t g_tb;
static double tb_ms(uint64_t t) { return (double)t * g_tb.numer / g_tb.denom / 1e6; }

static Class g_D, g_I, g_AR, g_AIO;

static void ane_init(void) {
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/"
           "AppleNeuralEngine", RTLD_NOW);
    g_D   = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_I   = NSClassFromString(@"_ANEInMemoryModel");
    g_AR  = NSClassFromString(@"_ANERequest");
    g_AIO = NSClassFromString(@"_ANEIOSurfaceObject");
}

/* ---------- weight blob builder ---------- */
static NSData *build_weight_blob(_Float16 *w, int rows, int cols) {
    int ws = rows * cols * 2, tot = 128 + ws;
    uint8_t *b = (uint8_t *)calloc(tot, 1);
    b[0] = 1; b[4] = 2;
    b[64] = 0xEF; b[65] = 0xBE; b[66] = 0xAD; b[67] = 0xDE; b[68] = 1;
    *(uint32_t *)(b + 72) = ws;
    *(uint32_t *)(b + 80) = 128;
    memcpy(b + 128, w, ws);
    return [NSData dataWithBytesNoCopy:b length:tot freeWhenDone:YES];
}

/* ---------- MIL generator ---------- */
static NSString *gen_mil(int in_ch, int out_ch, int sp) {
    // conv: [out_ch, in_ch, 1, 1] weight, input [1, in_ch, 1, sp], output
    // [1, out_ch, 1, sp]
    return [NSString stringWithFormat:
        @"program(1.3)\n"
         "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", "
         "\"3510.2.1\"}, "
         "{\"coremlc-version\", \"3505.4.1\"}, "
         "{\"coremltools-component-milinternalfb\", \"\"}, "
         "{\"coremltools-version\", \"9.0\"}})]\n"
         "{\n"
         "    func main<ios18>(tensor<fp32, [1, %d, 1, %d]> x) {\n"
         "        string pt = const()[name=string(\"pt\"), "
         "val=string(\"valid\")];\n"
         "        tensor<int32, [2]> st = const()[name=string(\"st\"), "
         "val=tensor<int32, [2]>([1,1])];\n"
         "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), "
         "val=tensor<int32, [4]>([0,0,0,0])];\n"
         "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), "
         "val=tensor<int32, [2]>([1,1])];\n"
         "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
         "        string to16 = const()[name=string(\"to16\"), "
         "val=string(\"fp16\")];\n"
         "        tensor<fp16, [1,%d,1,%d]> x16 = "
         "cast(dtype=to16,x=x)[name=string(\"cin\")];\n"
         "        tensor<fp16, [%d,%d,1,1]> W = const()[name=string(\"W\"), "
         "val=tensor<fp16, [%d,%d,1,1]>(BLOBFILE("
         "path=string(\"@model_path/weights/weight.bin\"), "
         "offset=uint64(64)))];\n"
         "        tensor<fp16, [1,%d,1,%d]> y16 = "
         "conv(dilations=dl,groups=gr,pad=pd,pad_type=pt,"
         "strides=st,weight=W,x=x16)[name=string(\"conv\")];\n"
         "        string to32 = const()[name=string(\"to32\"), "
         "val=string(\"fp32\")];\n"
         "        tensor<fp32, [1,%d,1,%d]> y = "
         "cast(dtype=to32,x=y16)[name=string(\"cout\")];\n"
         "    } -> (y);\n"
         "}\n",
        in_ch, sp, in_ch, sp, out_ch, in_ch, out_ch, in_ch, out_ch, sp,
        out_ch, sp];
}

/* ---------- IOSurface helper ---------- */
static IOSurfaceRef mk_surf(size_t bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth : @(bytes),
        (id)kIOSurfaceHeight : @1,
        (id)kIOSurfaceBytesPerElement : @1,
        (id)kIOSurfaceBytesPerRow : @(bytes),
        (id)kIOSurfaceAllocSize : @(bytes),
        (id)kIOSurfacePixelFormat : @0
    });
}

/* ---------- compiled kernel ---------- */
typedef struct {
    id model;
    IOSurfaceRef ioIn, ioOut;
    id request;
    int in_ch, out_ch, sp;
} Kernel;

static Kernel make_kernel(int in_ch, int out_ch, int sp, _Float16 *weights) {
    Kernel k = {0};
    k.in_ch = in_ch;
    k.out_ch = out_ch;
    k.sp = sp;

    NSData *wdata = build_weight_blob(weights, out_ch, in_ch);
    NSString *mil = gen_mil(in_ch, out_ch, sp);
    NSDictionary *wd = @{
        @"@model_path/weights/weight.bin" : @{@"offset" : @0, @"data" : wdata}
    };
    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];

    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
        g_D, @selector(modelWithMILText:weights:optionsPlist:), milData, wd, nil);
    if (!desc) return k;

    k.model = ((id(*)(Class, SEL, id))objc_msgSend)(
        g_I, @selector(inMemoryModelWithDescriptor:), desc);

    id hx =
        ((id(*)(id, SEL))objc_msgSend)(k.model, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES
                         attributes:nil
                              error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"]
              atomically:YES];
    [wdata writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"]
            atomically:YES];

    NSError *e = nil;
    if (!((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            k.model, @selector(compileWithQoS:options:error:), 21, @{}, &e)) {
        fprintf(stderr, "compile fail %dx%d: %s\n", out_ch, in_ch,
                [[e description] UTF8String]);
        k.model = nil;
        return k;
    }
    if (!((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            k.model, @selector(loadWithQoS:options:error:), 21, @{}, &e)) {
        fprintf(stderr, "load fail %dx%d: %s\n", out_ch, in_ch,
                [[e description] UTF8String]);
        k.model = nil;
        return k;
    }

    size_t inB = (size_t)in_ch * sp * 4;
    size_t outB = (size_t)out_ch * sp * 4;
    k.ioIn = mk_surf(inB);
    k.ioOut = mk_surf(outB);

    id wI = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
        g_AIO, @selector(objectWithIOSurface:), k.ioIn);
    id wO = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
        g_AIO, @selector(objectWithIOSurface:), k.ioOut);
    k.request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
        g_AR,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:
                      weightsBuffer:perfStats:procedureIndex:),
        @[ wI ], @[ @0 ], @[ wO ], @[ @0 ], nil, nil, @0);
    return k;
}

static void kernel_write_input(Kernel *k, const float *data) {
    IOSurfaceLock(k->ioIn, 0, NULL);
    memcpy(IOSurfaceGetBaseAddress(k->ioIn), data,
           (size_t)k->in_ch * k->sp * 4);
    IOSurfaceUnlock(k->ioIn, 0, NULL);
}

static void kernel_read_output(Kernel *k, float *dst) {
    IOSurfaceLock(k->ioOut, kIOSurfaceLockReadOnly, NULL);
    memcpy(dst, IOSurfaceGetBaseAddress(k->ioOut),
           (size_t)k->out_ch * k->sp * 4);
    IOSurfaceUnlock(k->ioOut, kIOSurfaceLockReadOnly, NULL);
}

static bool kernel_eval(Kernel *k) {
    NSError *e = nil;
    return ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
        k->model, @selector(evaluateWithQoS:options:request:error:), 21, @{},
        k->request, &e);
}

static void kernel_free(Kernel *k) {
    if (!k->model) return;
    NSError *e = nil;
    ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
        k->model, @selector(unloadWithQoS:error:), 21, &e);
    if (k->ioIn) CFRelease(k->ioIn);
    if (k->ioOut) CFRelease(k->ioOut);
}

/* ================================================================
   Tiled matmul: split [out, in] into (out/tile)×(in/tile) blocks
   For each output block o_blk:
     partial[o_blk] = sum over i_blk of conv(x_slice[i_blk], W[o_blk, i_blk])
   ================================================================ */

typedef struct {
    int full_in, full_out, tile_in, tile_out, sp;
    int n_in_tiles, n_out_tiles, n_tiles;
    Kernel *tiles;  // [n_out_tiles * n_in_tiles]
    float *input;   // [full_in * sp] — full input (fp32)
    float *output;  // [full_out * sp] — accumulated output (fp32)
    float **partials; // [n_tiles] — per-tile output buffers
} TiledConv;

static TiledConv make_tiled(int full_in, int full_out, int tile_in, int tile_out,
                            int sp, _Float16 *full_weights) {
    TiledConv tc = {0};
    tc.full_in = full_in;
    tc.full_out = full_out;
    tc.tile_in = tile_in;
    tc.tile_out = tile_out;
    tc.sp = sp;
    tc.n_in_tiles = full_in / tile_in;
    tc.n_out_tiles = full_out / tile_out;
    tc.n_tiles = tc.n_in_tiles * tc.n_out_tiles;

    tc.tiles = (Kernel *)calloc(tc.n_tiles, sizeof(Kernel));
    tc.input = (float *)calloc((size_t)full_in * sp, sizeof(float));
    tc.output = (float *)calloc((size_t)full_out * sp, sizeof(float));
    tc.partials =
        (float **)calloc(tc.n_tiles, sizeof(float *));

    for (int o = 0; o < tc.n_out_tiles; o++) {
        for (int i = 0; i < tc.n_in_tiles; i++) {
            int idx = o * tc.n_in_tiles + i;
            // Extract tile weight block: W[o*tile_out..(o+1)*tile_out,
            // i*tile_in..(i+1)*tile_in]
            _Float16 *tw =
                (_Float16 *)calloc((size_t)tile_out * tile_in, sizeof(_Float16));
            for (int r = 0; r < tile_out; r++) {
                for (int c = 0; c < tile_in; c++) {
                    tw[r * tile_in + c] =
                        full_weights[(o * tile_out + r) * full_in +
                                     (i * tile_in + c)];
                }
            }
            tc.tiles[idx] = make_kernel(tile_in, tile_out, sp, tw);
            tc.partials[idx] =
                (float *)calloc((size_t)tile_out * sp, sizeof(float));
            free(tw);
            if (!tc.tiles[idx].model) {
                fprintf(stderr, "TILE %d FAIL\n", idx);
            }
        }
    }
    return tc;
}

/* Sequential tiled eval: all tiles one-by-one, then CPU accumulate */
static void tiled_eval_seq(TiledConv *tc) {
    for (int o = 0; o < tc->n_out_tiles; o++) {
        for (int i = 0; i < tc->n_in_tiles; i++) {
            int idx = o * tc->n_in_tiles + i;
            Kernel *k = &tc->tiles[idx];
            // Write input slice for this in_ch tile
            kernel_write_input(k, tc->input + i * tc->tile_in * tc->sp);
            kernel_eval(k);
            kernel_read_output(k, tc->partials[idx]);
        }
    }
    // Accumulate
    memset(tc->output, 0, (size_t)tc->full_out * tc->sp * sizeof(float));
    for (int o = 0; o < tc->n_out_tiles; o++) {
        float *out_base = tc->output + o * tc->tile_out * tc->sp;
        for (int i = 0; i < tc->n_in_tiles; i++) {
            int idx = o * tc->n_in_tiles + i;
            float *p = tc->partials[idx];
            int sz = tc->tile_out * tc->sp;
            for (int j = 0; j < sz; j++) out_base[j] += p[j];
        }
    }
}

/* Parallel tiled eval: dispatch tiles 2-at-a-time across dies */
static void tiled_eval_par(TiledConv *tc) {
    // Pre-write all tile inputs
    for (int i = 0; i < tc->n_in_tiles; i++) {
        for (int o = 0; o < tc->n_out_tiles; o++) {
            int idx = o * tc->n_in_tiles + i;
            kernel_write_input(&tc->tiles[idx],
                               tc->input + i * tc->tile_in * tc->sp);
        }
    }

    // Dispatch tiles in pairs
    dispatch_queue_t q0 = dispatch_queue_create("die0", DISPATCH_QUEUE_SERIAL);
    dispatch_queue_t q1 = dispatch_queue_create("die1", DISPATCH_QUEUE_SERIAL);
    dispatch_group_t grp = dispatch_group_create();

    for (int idx = 0; idx < tc->n_tiles; idx += 2) {
        int a = idx, b = idx + 1;
        dispatch_group_async(grp, q0, ^{
            kernel_eval(&tc->tiles[a]);
            kernel_read_output(&tc->tiles[a], tc->partials[a]);
        });
        if (b < tc->n_tiles) {
            dispatch_group_async(grp, q1, ^{
                kernel_eval(&tc->tiles[b]);
                kernel_read_output(&tc->tiles[b], tc->partials[b]);
            });
        }
        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    }

    // Accumulate (same as sequential)
    memset(tc->output, 0, (size_t)tc->full_out * tc->sp * sizeof(float));
    for (int o = 0; o < tc->n_out_tiles; o++) {
        float *out_base = tc->output + o * tc->tile_out * tc->sp;
        for (int i = 0; i < tc->n_in_tiles; i++) {
            int idx = o * tc->n_in_tiles + i;
            float *p = tc->partials[idx];
            int sz = tc->tile_out * tc->sp;
            for (int j = 0; j < sz; j++) out_base[j] += p[j];
        }
    }
}

/* Fully parallel: fire ALL tiles at once, let daemon route to dies */
static void tiled_eval_full_par(TiledConv *tc) {
    for (int i = 0; i < tc->n_in_tiles; i++) {
        for (int o = 0; o < tc->n_out_tiles; o++) {
            int idx = o * tc->n_in_tiles + i;
            kernel_write_input(&tc->tiles[idx],
                               tc->input + i * tc->tile_in * tc->sp);
        }
    }

    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t q =
        dispatch_queue_create("tiles", DISPATCH_QUEUE_CONCURRENT);

    for (int idx = 0; idx < tc->n_tiles; idx++) {
        dispatch_group_async(grp, q, ^{
            kernel_eval(&tc->tiles[idx]);
            kernel_read_output(&tc->tiles[idx], tc->partials[idx]);
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);

    memset(tc->output, 0, (size_t)tc->full_out * tc->sp * sizeof(float));
    for (int o = 0; o < tc->n_out_tiles; o++) {
        float *out_base = tc->output + o * tc->tile_out * tc->sp;
        for (int i = 0; i < tc->n_in_tiles; i++) {
            int idx = o * tc->n_in_tiles + i;
            float *p = tc->partials[idx];
            int sz = tc->tile_out * tc->sp;
            for (int j = 0; j < sz; j++) out_base[j] += p[j];
        }
    }
}

static void tiled_free(TiledConv *tc) {
    for (int i = 0; i < tc->n_tiles; i++) {
        kernel_free(&tc->tiles[i]);
        free(tc->partials[i]);
    }
    free(tc->tiles);
    free(tc->partials);
    free(tc->input);
    free(tc->output);
}

/* ================================================================ */

int main(void) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        mach_timebase_info(&g_tb);
        ane_init();

        const int CH = 768, SP = 128;
        const int ITERS = 30;

        printf("=== ANE Kernel Tiling Benchmark ===\n");
        printf("Matrix: %dx%d conv, spatial=%d\n", CH, CH, SP);
        printf("Iters: %d per config\n\n", ITERS);

        // Build a random-ish weight matrix (deterministic)
        int wsize = CH * CH;
        _Float16 *W = (_Float16 *)malloc(wsize * sizeof(_Float16));
        for (int i = 0; i < wsize; i++)
            W[i] = (_Float16)((float)(i % 997 - 498) * 0.001f);
        // diagonal dominance for identity-like behavior
        for (int i = 0; i < CH; i++) W[i * CH + i] += (_Float16)1.0f;

        // Random input
        float *input = (float *)malloc((size_t)CH * SP * sizeof(float));
        for (int i = 0; i < CH * SP; i++)
            input[i] = (float)(i % 503 - 251) * 0.01f;

        /* ---- Baseline: single 768×768 kernel ---- */
        printf("--- Baseline: single %dx%d conv ---\n", CH, CH);
        Kernel base = make_kernel(CH, CH, SP, W);
        if (!base.model) {
            printf("BASELINE FAILED\n");
            return 1;
        }

        kernel_write_input(&base, input);
        for (int i = 0; i < 3; i++) kernel_eval(&base);  // warmup

        uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) {
            kernel_write_input(&base, input);
            kernel_eval(&base);
        }
        double base_ms = tb_ms(mach_absolute_time() - t0);
        printf("  Total: %.1f ms  (%.3f ms/eval)\n", base_ms,
               base_ms / ITERS);

        // Read baseline output for correctness check
        float *base_out = (float *)malloc((size_t)CH * SP * sizeof(float));
        kernel_read_output(&base, base_out);
        printf("  Output[0..3]: %.4f %.4f %.4f %.4f\n", base_out[0],
               base_out[1], base_out[2], base_out[3]);

        double base_flops =
            2.0 * CH * CH * SP * ITERS;
        printf("  Throughput: %.3f TFLOPS\n",
               base_flops / (base_ms / 1000.0) / 1e12);

        /* ---- Tiled 2×2 = 4 tiles of 384×384 ---- */
        printf("\n--- Tiled 2x2: 4× %dx%d tiles ---\n", CH / 2, CH / 2);
        printf("  Weight/tile: %.0f KB (fp16)\n",
               (CH / 2.0) * (CH / 2.0) * 2 / 1024);
        TiledConv tc4 = make_tiled(CH, CH, CH / 2, CH / 2, SP, W);
        memcpy(tc4.input, input, (size_t)CH * SP * sizeof(float));

        // Warmup
        for (int i = 0; i < 3; i++) tiled_eval_seq(&tc4);

        // Sequential
        t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) tiled_eval_seq(&tc4);
        double t4_seq = tb_ms(mach_absolute_time() - t0);
        printf("  Sequential: %.1f ms  (%.3f ms/eval)\n", t4_seq,
               t4_seq / ITERS);

        // Paired parallel
        for (int i = 0; i < 3; i++) tiled_eval_par(&tc4);
        t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) tiled_eval_par(&tc4);
        double t4_par = tb_ms(mach_absolute_time() - t0);
        printf("  Paired-par: %.1f ms  (%.3f ms/eval)  speedup: %.2fx\n",
               t4_par, t4_par / ITERS, t4_seq / t4_par);

        // Full parallel
        for (int i = 0; i < 3; i++) tiled_eval_full_par(&tc4);
        t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) tiled_eval_full_par(&tc4);
        double t4_fpar = tb_ms(mach_absolute_time() - t0);
        printf("  Full-par:   %.1f ms  (%.3f ms/eval)  speedup: %.2fx\n",
               t4_fpar, t4_fpar / ITERS, t4_seq / t4_fpar);
        printf("  vs baseline: %.2fx (full-par) %.2fx (seq)\n",
               base_ms / t4_fpar, base_ms / t4_seq);

        // Correctness
        float maxerr = 0;
        for (int i = 0; i < CH * SP; i++) {
            float e = fabsf(tc4.output[i] - base_out[i]);
            if (e > maxerr) maxerr = e;
        }
        printf("  Max error vs baseline: %.6f\n", maxerr);

        /* ---- Tiled 3×3 = 9 tiles of 256×256 ---- */
        printf("\n--- Tiled 3x3: 9× %dx%d tiles ---\n", CH / 3, CH / 3);
        printf("  Weight/tile: %.0f KB (fp16) — SWEET SPOT\n",
               (CH / 3.0) * (CH / 3.0) * 2 / 1024);
        TiledConv tc9 = make_tiled(CH, CH, CH / 3, CH / 3, SP, W);
        memcpy(tc9.input, input, (size_t)CH * SP * sizeof(float));

        for (int i = 0; i < 3; i++) tiled_eval_seq(&tc9);
        t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) tiled_eval_seq(&tc9);
        double t9_seq = tb_ms(mach_absolute_time() - t0);
        printf("  Sequential: %.1f ms  (%.3f ms/eval)\n", t9_seq,
               t9_seq / ITERS);

        for (int i = 0; i < 3; i++) tiled_eval_par(&tc9);
        t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) tiled_eval_par(&tc9);
        double t9_par = tb_ms(mach_absolute_time() - t0);
        printf("  Paired-par: %.1f ms  (%.3f ms/eval)  speedup: %.2fx\n",
               t9_par, t9_par / ITERS, t9_seq / t9_par);

        for (int i = 0; i < 3; i++) tiled_eval_full_par(&tc9);
        t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) tiled_eval_full_par(&tc9);
        double t9_fpar = tb_ms(mach_absolute_time() - t0);
        printf("  Full-par:   %.1f ms  (%.3f ms/eval)  speedup: %.2fx\n",
               t9_fpar, t9_fpar / ITERS, t9_seq / t9_fpar);
        printf("  vs baseline: %.2fx (full-par) %.2fx (seq)\n",
               base_ms / t9_fpar, base_ms / t9_seq);

        maxerr = 0;
        for (int i = 0; i < CH * SP; i++) {
            float e = fabsf(tc9.output[i] - base_out[i]);
            if (e > maxerr) maxerr = e;
        }
        printf("  Max error vs baseline: %.6f\n", maxerr);

        /* ---- Summary ---- */
        printf("\n========== SUMMARY ==========\n");
        printf("%-20s %8s %8s %8s\n", "Config", "ms/eval", "vs base",
               "TFLOPS");
        printf("%-20s %8.3f %8s %8.3f\n", "Baseline 768×768",
               base_ms / ITERS, "1.00x",
               base_flops / (base_ms / 1000.0) / 1e12);
        printf("%-20s %8.3f %8.2fx %8.3f\n", "4-tile seq",
               t4_seq / ITERS, base_ms / t4_seq,
               base_flops / (t4_seq / 1000.0) / 1e12);
        printf("%-20s %8.3f %8.2fx %8.3f\n", "4-tile paired",
               t4_par / ITERS, base_ms / t4_par,
               base_flops / (t4_par / 1000.0) / 1e12);
        printf("%-20s %8.3f %8.2fx %8.3f\n", "4-tile full-par",
               t4_fpar / ITERS, base_ms / t4_fpar,
               base_flops / (t4_fpar / 1000.0) / 1e12);
        printf("%-20s %8.3f %8.2fx %8.3f\n", "9-tile seq",
               t9_seq / ITERS, base_ms / t9_seq,
               base_flops / (t9_seq / 1000.0) / 1e12);
        printf("%-20s %8.3f %8.2fx %8.3f\n", "9-tile paired",
               t9_par / ITERS, base_ms / t9_par,
               base_flops / (t9_par / 1000.0) / 1e12);
        printf("%-20s %8.3f %8.2fx %8.3f\n", "9-tile full-par",
               t9_fpar / ITERS, base_ms / t9_fpar,
               base_flops / (t9_fpar / 1000.0) / 1e12);

        /* Cleanup */
        kernel_free(&base);
        tiled_free(&tc4);
        tiled_free(&tc9);
        free(W);
        free(input);
        free(base_out);
        printf("\n=== Done ===\n");
    }
    return 0;
}
