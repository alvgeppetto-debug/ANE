// Large-model parallel verification — do real-size models also get dual-die dispatch?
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
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    g_D  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_I  = NSClassFromString(@"_ANEInMemoryModel");
    g_AR = NSClassFromString(@"_ANERequest");
    g_AIO= NSClassFromString(@"_ANEIOSurfaceObject");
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
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    [[NSFileManager defaultManager] createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    [wdata writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
    
    NSError *e = nil;
    BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        m.model, @selector(compileWithQoS:options:error:), 21, @{}, &e);
    if (!ok) { printf("compile FAIL ch=%d sp=%d: %s\n", ch, sp, e?[[e description] UTF8String]:""); free(w); m.model=nil; return m; }
    ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        m.model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
    if (!ok) { printf("load FAIL ch=%d sp=%d: %s\n", ch, sp, e?[[e description] UTF8String]:""); free(w); m.model=nil; return m; }
    
    int bytes = ch * sp * 4;
    m.ioIn = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:@(bytes), (id)kIOSurfaceHeight:@1,
        (id)kIOSurfaceBytesPerElement:@1, (id)kIOSurfaceBytesPerRow:@(bytes),
        (id)kIOSurfaceAllocSize:@(bytes), (id)kIOSurfacePixelFormat:@0});
    m.ioOut = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:@(bytes), (id)kIOSurfaceHeight:@1,
        (id)kIOSurfaceBytesPerElement:@1, (id)kIOSurfaceBytesPerRow:@(bytes),
        (id)kIOSurfaceAllocSize:@(bytes), (id)kIOSurfacePixelFormat:@0});
    
    // Fill input
    IOSurfaceLock(m.ioIn, 0, NULL);
    float *p = (float*)IOSurfaceGetBaseAddress(m.ioIn);
    for (int i = 0; i < ch*sp; i++) p[i] = 0.01f * (i % 100);
    IOSurfaceUnlock(m.ioIn, 0, NULL);
    
    id wI = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), m.ioIn);
    id wO = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), m.ioOut);
    m.request = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(g_AR,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        @[wI], @[@0], @[wO], @[@0], nil, nil, @0);
    
    free(w);
    return m;
}

static bool eval_model(Model *m) {
    NSError *e = nil;
    return ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
        m->model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, m->request, &e);
}

static void bench_pair(const char *label, int ch, int sp, int iters) {
    printf("\n=== %s: ch=%d, sp=%d, iters=%d ===\n", label, ch, sp, iters);
    printf("  Weight matrix: %dx%d = %.1f KB (fp16)\n", ch, ch, ch*ch*2.0/1024);
    printf("  I/O tensor: [1,%d,1,%d] = %.1f KB (fp32)\n", ch, sp, ch*sp*4.0/1024);
    
    Model A = make_model(ch, sp);
    Model B = make_model(ch, sp/2 > 0 ? sp/2 : sp); // different sp for different hexId
    if (!A.model || !B.model) { printf("  MODEL CREATION FAILED\n"); return; }
    
    // Warmup
    for (int i = 0; i < 3; i++) { eval_model(&A); eval_model(&B); }
    
    // Sequential
    uint64_t t0 = mach_absolute_time();
    for (int i = 0; i < iters; i++) { eval_model(&A); eval_model(&B); }
    double seq = tb_ms(mach_absolute_time() - t0);
    
    // Parallel
    __block double pa=0, pb=0;
    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t qa = dispatch_queue_create("a", DISPATCH_QUEUE_SERIAL);
    dispatch_queue_t qb = dispatch_queue_create("b", DISPATCH_QUEUE_SERIAL);
    
    t0 = mach_absolute_time();
    dispatch_group_async(grp, qa, ^{ uint64_t s=mach_absolute_time(); for(int i=0;i<iters;i++) eval_model(&A); pa=tb_ms(mach_absolute_time()-s); });
    dispatch_group_async(grp, qb, ^{ uint64_t s=mach_absolute_time(); for(int i=0;i<iters;i++) eval_model(&B); pb=tb_ms(mach_absolute_time()-s); });
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    double par = tb_ms(mach_absolute_time() - t0);
    
    printf("  Sequential: %.1f ms  (%.3f ms/eval)\n", seq, seq/(iters*2));
    printf("  Parallel:   %.1f ms wall (A:%.1f B:%.1f)  (%.3f ms/eval per-thread)\n", 
           par, pa, pb, (pa+pb)/(iters*2));
    printf("  Speedup: %.2fx  Efficiency: %.0f%%\n", seq/par, (seq/par/2.0)*100);
    
    // Compute TFLOPS (2*ch*ch*sp FLOPs per conv eval, fp16)
    double flops_per_eval = 2.0 * ch * ch * sp;
    double seq_tflops = (iters * 2 * flops_per_eval) / (seq/1000.0) / 1e12;
    double par_tflops = (iters * 2 * flops_per_eval) / (par/1000.0) / 1e12;
    printf("  Sequential throughput: %.3f TFLOPS\n", seq_tflops);
    printf("  Parallel throughput:   %.3f TFLOPS\n", par_tflops);
    
    // Cleanup
    NSError *e = nil;
    ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(A.model, @selector(unloadWithQoS:error:), 21, &e);
    ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(B.model, @selector(unloadWithQoS:error:), 21, &e);
    CFRelease(A.ioIn); CFRelease(A.ioOut); CFRelease(B.ioIn); CFRelease(B.ioOut);
}

int main(void) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        mach_timebase_info(&g_tb);
        ane_init();
        printf("=== ANE Dual-Die Parallel Scaling Test ===\n");
        printf("Hardware: M3 Ultra, 2x ANE (32 cores total)\n\n");
        
        // Small model (should be fast, mostly overhead)
        bench_pair("Small", 64, 32, 200);
        
        // Medium model
        bench_pair("Medium", 256, 64, 100);
        
        // Large model (closer to real workload)
        bench_pair("Large", 512, 128, 50);
        
        // XL model (max that fits in ANE SRAM)
        bench_pair("XL", 768, 128, 30);
        
        // 2XL - pushing limits
        bench_pair("2XL", 1024, 64, 20);
        
        printf("\n=== Complete ===\n");
    }
    return 0;
}
