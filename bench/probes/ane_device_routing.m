// Phase 2: Deep device routing probe — DeviceController + sessionHint + parallel eval
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>
#import <mach/mach_time.h>
#import <dispatch/dispatch.h>

static mach_timebase_info_data_t g_tb;
static double tb_ms(uint64_t t) { return (double)t * g_tb.numer / g_tb.denom / 1e6; }

static Class g_D, g_I, g_AR, g_AIO, g_C;

static void ane_init(void) {
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    g_D  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_I  = NSClassFromString(@"_ANEInMemoryModel");
    g_AR = NSClassFromString(@"_ANERequest");
    g_AIO= NSClassFromString(@"_ANEIOSurfaceObject");
    g_C  = NSClassFromString(@"_ANEClient");
}

static NSData *build_weight_blob(_Float16 *w, int rows, int cols) {
    int ws = rows * cols * 2;
    int tot = 128 + ws;
    uint8_t *b = (uint8_t*)calloc(tot, 1);
    b[0] = 1; b[4] = 2;
    b[64] = 0xEF; b[65] = 0xBE; b[66] = 0xAD; b[67] = 0xDE; b[68] = 1;
    *(uint32_t*)(b+72) = ws;
    *(uint32_t*)(b+80) = 128;
    memcpy(b + 128, w, ws);
    return [NSData dataWithBytesNoCopy:b length:tot freeWhenDone:YES];
}

static NSString *gen_mil(int ch, int sp) {
    return [NSString stringWithFormat:
        @"program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternalfb\", \"\"}, "
        "{\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "    func main<ios18>(tensor<fp32, [1, %d, 1, %d]> x) {\n"
        "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
        "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
        "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        "        string to16 = const()[name=string(\"to16\"), val=string(\"fp16\")];\n"
        "        tensor<fp16, [1,%d,1,%d]> x16 = cast(dtype=to16,x=x)[name=string(\"cin\")];\n"
        "        tensor<fp16, [%d,%d,1,1]> W = const()[name=string(\"W\"), "
        "val=tensor<fp16, [%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];\n"
        "        tensor<fp16, [1,%d,1,%d]> y16 = conv(dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=W,x=x16)"
        "[name=string(\"conv\")];\n"
        "        string to32 = const()[name=string(\"to32\"), val=string(\"fp32\")];\n"
        "        tensor<fp32, [1,%d,1,%d]> y = cast(dtype=to32,x=y16)[name=string(\"cout\")];\n"
        "    } -> (y);\n"
        "}\n", ch, sp, ch, sp, ch, ch, ch, ch, ch, sp, ch, sp];
}

typedef struct {
    id model;
    IOSurfaceRef ioIn, ioOut;
    id request;
    int ch, sp;
    NSString *tmpDir;
} Model;

static Model make_model(int ch, int sp) {
    Model m = {0};
    m.ch = ch; m.sp = sp;
    _Float16 *w = (_Float16*)calloc(ch*ch, sizeof(_Float16));
    for (int i = 0; i < ch; i++) w[i*ch+i] = (_Float16)1.0f;
    NSData *wdata = build_weight_blob(w, ch, ch);
    NSString *mil = gen_mil(ch, sp);
    NSDictionary *weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wdata}};
    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
    
    id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
        g_D, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
    m.model = ((id(*)(Class,SEL,id))objc_msgSend)(g_I, @selector(inMemoryModelWithDescriptor:), desc);
    
    id hx = ((id(*)(id,SEL))objc_msgSend)(m.model, @selector(hexStringIdentifier));
    m.tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    [[NSFileManager defaultManager] createDirectoryAtPath:[m.tmpDir stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[m.tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    [wdata writeToFile:[m.tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
    
    NSError *e = nil;
    ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        m.model, @selector(compileWithQoS:options:error:), 21, @{}, &e);
    ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        m.model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
    
    int bytes = ch * sp * 4;
    m.ioIn = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:@(bytes), (id)kIOSurfaceHeight:@1,
        (id)kIOSurfaceBytesPerElement:@1, (id)kIOSurfaceBytesPerRow:@(bytes),
        (id)kIOSurfaceAllocSize:@(bytes), (id)kIOSurfacePixelFormat:@0});
    m.ioOut = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:@(bytes), (id)kIOSurfaceHeight:@1,
        (id)kIOSurfaceBytesPerElement:@1, (id)kIOSurfaceBytesPerRow:@(bytes),
        (id)kIOSurfaceAllocSize:@(bytes), (id)kIOSurfacePixelFormat:@0});
    
    id wI = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), m.ioIn);
    id wO = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), m.ioOut);
    m.request = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(g_AR,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        @[wI], @[@0], @[wO], @[@0], nil, nil, @0);
    
    free(w);
    return m;
}

static bool eval_model(Model *__strong m) {
    IOSurfaceLock(m->ioIn, 0, NULL);
    float *p = (float*)IOSurfaceGetBaseAddress(m->ioIn);
    for (int i = 0; i < m->ch * m->sp; i++) p[i] = 0.1f;
    IOSurfaceUnlock(m->ioIn, 0, NULL);
    
    NSError *e = nil;
    return ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
        m->model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, m->request, &e);
}

int main(void) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        mach_timebase_info(&g_tb);
        ane_init();
        printf("=== ANE Device Controller + Parallel Eval Probe ===\n\n");
        
        // Create two models
        printf("--- Creating model A (256ch, sp=64) ---\n");
        Model A = make_model(256, 64);
        printf("A loaded: %s\n", A.model ? "OK" : "FAIL");
        
        printf("--- Creating model B (256ch, sp=64) ---\n");
        // Different weights = different hexId
        {
            // Use a different spatial to ensure different model
        }
        Model B = make_model(256, 32);
        printf("B loaded: %s\n", B.model ? "OK" : "FAIL");
        
        if (!A.model || !B.model) { printf("Models failed\n"); return 1; }
        
        // ========== Phase 1: DeviceController from programHandle ==========
        printf("\n--- Phase 1: DeviceController from programHandle ---\n");
        Class dcCls = NSClassFromString(@"_ANEDeviceController");
        
        id innerA = ((id(*)(id,SEL))objc_msgSend)(A.model, @selector(model));
        id innerB = ((id(*)(id,SEL))objc_msgSend)(B.model, @selector(model));
        
        NSNumber *phA = [innerA valueForKey:@"programHandle"];
        NSNumber *phB = [innerB valueForKey:@"programHandle"];
        printf("programHandle A: %lld\n", [phA longLongValue]);
        printf("programHandle B: %lld\n", [phB longLongValue]);
        
        @try {
            id dcA = ((id(*)(Class,SEL,id))objc_msgSend)(dcCls, @selector(controllerWithProgramHandle:), phA);
            printf("DeviceController(A): %s\n", dcA ? [[dcA description] UTF8String] : "nil");
            if (dcA) {
                @try {
                    id dev = [dcA valueForKey:@"device"];
                    printf("  device: %s\n", dev ? [[dev description] UTF8String] : "nil");
                } @catch(NSException *e) {
                    printf("  device access failed: %s\n", [[e reason] UTF8String]);
                }
                printf("  programHandle: %s\n", [[dcA valueForKey:@"programHandle"] description].UTF8String);
                printf("  usecount: %s\n", [[dcA valueForKey:@"usecount"] description].UTF8String);
                printf("  isPrivileged: %s\n", [[dcA valueForKey:@"isPrivileged"] description].UTF8String);
            }
        } @catch(NSException *e) {
            printf("DC(A) threw: %s\n", [[e reason] UTF8String]);
        }
        
        @try {
            id dcB = ((id(*)(Class,SEL,id))objc_msgSend)(dcCls, @selector(controllerWithProgramHandle:), phB);
            printf("DeviceController(B): %s\n", dcB ? [[dcB description] UTF8String] : "nil");
            if (dcB) {
                printf("  programHandle: %s\n", [[dcB valueForKey:@"programHandle"] description].UTF8String);
                printf("  usecount: %s\n", [[dcB valueForKey:@"usecount"] description].UTF8String);
            }
        } @catch(NSException *e) {
            printf("DC(B) threw: %s\n", [[e reason] UTF8String]);
        }
        
        // ========== Phase 2: Parallel eval throughput test ==========
        // If both models can eval simultaneously on 2 ANEs, throughput should be ~2x
        printf("\n--- Phase 2: Sequential vs Parallel eval timing ---\n");
        
        // Warmup
        for (int i = 0; i < 5; i++) {
            eval_model(&A);
            eval_model(&B);
        }
        
        // Sequential: A then B
        int ITERS = 100;
        uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) {
            eval_model(&A);
            eval_model(&B);
        }
        double seq_ms = tb_ms(mach_absolute_time() - t0);
        printf("Sequential (%d x A+B): %.1f ms (%.2f ms/pair)\n", ITERS, seq_ms, seq_ms/ITERS);
        
        // Parallel: A and B on different threads
        __block double par_a_ms = 0, par_b_ms = 0;
        t0 = mach_absolute_time();
        dispatch_group_t grp = dispatch_group_create();
        dispatch_queue_t qA = dispatch_queue_create("ane.A", DISPATCH_QUEUE_SERIAL);
        dispatch_queue_t qB = dispatch_queue_create("ane.B", DISPATCH_QUEUE_SERIAL);
        
        dispatch_group_async(grp, qA, ^{
            uint64_t ta = mach_absolute_time();
            for (int i = 0; i < ITERS; i++) eval_model(&A);
            par_a_ms = tb_ms(mach_absolute_time() - ta);
        });
        dispatch_group_async(grp, qB, ^{
            uint64_t tb = mach_absolute_time();
            for (int i = 0; i < ITERS; i++) eval_model(&B);
            par_b_ms = tb_ms(mach_absolute_time() - tb);
        });
        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
        double par_ms = tb_ms(mach_absolute_time() - t0);
        
        printf("Parallel (%d each): %.1f ms wall  (A: %.1f ms, B: %.1f ms)\n", 
               ITERS, par_ms, par_a_ms, par_b_ms);
        printf("Speedup: %.2fx\n", seq_ms / par_ms);
        printf("Parallel efficiency: %.0f%%\n", (seq_ms / par_ms / 2.0) * 100.0);
        
        // ========== Phase 3: More parallel models ==========
        printf("\n--- Phase 3: 4-way parallel eval ---\n");
        Model C = make_model(128, 64);
        Model D = make_model(128, 32);
        printf("C loaded: %s, D loaded: %s\n", C.model?"OK":"FAIL", D.model?"OK":"FAIL");
        
        // Warmup
        for (int i = 0; i < 5; i++) {
            eval_model(&C);
            eval_model(&D);
        }
        
        ITERS = 50;
        // Sequential: A, B, C, D
        t0 = mach_absolute_time();
        for (int i = 0; i < ITERS; i++) {
            eval_model(&A); eval_model(&B); eval_model(&C); eval_model(&D);
        }
        double seq4_ms = tb_ms(mach_absolute_time() - t0);
        printf("Sequential (%d x ABCD): %.1f ms (%.2f ms/quad)\n", ITERS, seq4_ms, seq4_ms/ITERS);
        
        // Parallel: 4 queues
        dispatch_queue_t qC = dispatch_queue_create("ane.C", DISPATCH_QUEUE_SERIAL);
        dispatch_queue_t qD = dispatch_queue_create("ane.D", DISPATCH_QUEUE_SERIAL);
        
        t0 = mach_absolute_time();
        dispatch_group_async(grp, qA, ^{ for (int i = 0; i < ITERS; i++) eval_model(&A); });
        dispatch_group_async(grp, qB, ^{ for (int i = 0; i < ITERS; i++) eval_model(&B); });
        dispatch_group_async(grp, qC, ^{ for (int i = 0; i < ITERS; i++) eval_model(&C); });
        dispatch_group_async(grp, qD, ^{ for (int i = 0; i < ITERS; i++) eval_model(&D); });
        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
        double par4_ms = tb_ms(mach_absolute_time() - t0);
        printf("Parallel 4-way: %.1f ms wall\n", par4_ms);
        printf("Speedup vs sequential: %.2fx\n", seq4_ms / par4_ms);
        
        // ========== Phase 4: sessionHint ==========
        printf("\n--- Phase 4: sessionHint exploration ---\n");
        Class vcCls = NSClassFromString(@"_ANEVirtualClient");
        if (vcCls) {
            @try {
                id vc = ((id(*)(Class,SEL))objc_msgSend)(vcCls, @selector(sharedConnection));
                printf("VirtualClient: %s\n", vc ? "OK" : "nil");
                
                if (vc) {
                    // getDeviceInfo
                    @try {
                        id di = ((id(*)(id,SEL))objc_msgSend)(vc, @selector(getDeviceInfo));
                        printf("getDeviceInfo: %s\n", di ? [[di description] UTF8String] : "nil");
                    } @catch(NSException *e) {
                        printf("getDeviceInfo threw: %s\n", [[e reason] UTF8String]);
                    }
                    
                    // getModelAttribute for loaded model A
                    @try {
                        id attr = ((id(*)(id,SEL,id))objc_msgSend)(vc, @selector(getModelAttribute:), A.model);
                        printf("getModelAttribute(A): %s\n", attr ? [[attr description] UTF8String] : "nil");
                    } @catch(NSException *e) {
                        printf("getModelAttribute threw: %s\n", [[e reason] UTF8String]);
                    }
                    
                    // sessionHint with model + hint dict
                    @try {
                        NSDictionary *hint = @{@"deviceIndex": @1, @"preferDie": @1};
                        NSDictionary *report = nil;
                        NSError *err = nil;
                        BOOL ok = ((BOOL(*)(id,SEL,id,id,id,id*,NSError**))objc_msgSend)(
                            vc, @selector(sessionHintWithModel:hint:options:report:error:),
                            A.model, hint, @{}, &report, &err);
                        printf("sessionHint: %s\n", ok ? "OK" : "FAILED");
                        if (report) printf("  report: %s\n", [[report description] UTF8String]);
                        if (err) printf("  error: %s\n", [[err description] UTF8String]);
                    } @catch(NSException *e) {
                        printf("sessionHint threw: %s\n", [[e reason] UTF8String]);
                    }
                    
                    // numANEs on virtual client
                    @try {
                        NSInteger n = ((NSInteger(*)(id,SEL))objc_msgSend)(vc, @selector(numANEs));
                        printf("VirtualClient.numANEs: %ld\n", (long)n);
                    } @catch(NSException *e) {
                        printf("numANEs threw: %s\n", [[e reason] UTF8String]);
                    }
                }
            } @catch(NSException *e) {
                printf("VirtualClient threw: %s\n", [[e reason] UTF8String]);
            }
        }
        
        // ========== Phase 5: ioreg power counters ==========
        printf("\n--- Phase 5: Check ioreg for per-die power activity ---\n");
        printf("(Run 'sudo powermetrics -s ane' externally to see per-die ANE power)\n");
        
        // Cleanup
        NSError *e = nil;
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(A.model, @selector(unloadWithQoS:error:), 21, &e);
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(B.model, @selector(unloadWithQoS:error:), 21, &e);
        if (C.model) ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(C.model, @selector(unloadWithQoS:error:), 21, &e);
        if (D.model) ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(D.model, @selector(unloadWithQoS:error:), 21, &e);
        
        printf("\n=== Done ===\n");
    }
    return 0;
}
