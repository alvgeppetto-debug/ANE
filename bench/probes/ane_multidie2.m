// Multi-die ANE probe — uses known-working conv MIL from test_weight_reload
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>

static Class g_D, g_I, g_AR, g_AIO, g_C;

static void ane_init(void) {
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    g_D  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_I  = NSClassFromString(@"_ANEInMemoryModel");
    g_AR = NSClassFromString(@"_ANERequest");
    g_AIO= NSClassFromString(@"_ANEIOSurfaceObject");
    g_C  = NSClassFromString(@"_ANEClient");
    printf("Classes: Desc=%p InMem=%p Req=%p IO=%p Client=%p\n",
           g_D, g_I, g_AR, g_AIO, g_C);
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

static void dump_props(id obj, const char *label) {
    if (!obj) { printf("%s: nil\n", label); return; }
    printf("%s <%s>:\n", label, object_getClassName(obj));
    unsigned int count = 0;
    objc_property_t *props = class_copyPropertyList([obj class], &count);
    for (unsigned int i = 0; i < count; i++) {
        const char *name = property_getName(props[i]);
        @try {
            id val = [obj valueForKey:[NSString stringWithUTF8String:name]];
            printf("  .%s = %s\n", name, val ? [[val description] UTF8String] : "nil");
        } @catch(NSException *e) {
            printf("  .%s = <exc: %s>\n", name, [[e reason] UTF8String]);
        }
    }
    free(props);
}

// Compile + load a conv model, return the _ANEInMemoryModel
static id make_model(int ch, int sp, const char *tag) {
    _Float16 *w = (_Float16*)calloc(ch*ch, sizeof(_Float16));
    for (int i = 0; i < ch; i++) w[i*ch+i] = (_Float16)1.0f;
    NSData *wdata = build_weight_blob(w, ch, ch);
    NSString *mil = gen_mil(ch, sp);
    NSDictionary *weights = @{
        @"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wdata}
    };
    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
    
    id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
        g_D, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
    if (!desc) { printf("[%s] desc: FAILED\n", tag); return nil; }
    
    id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
        g_I, @selector(inMemoryModelWithDescriptor:), desc);
    
    // Pre-populate temp dir
    id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    [[NSFileManager defaultManager] createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    [wdata writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
    
    printf("[%s] hexId: %s\n", tag, [hx UTF8String]);
    
    // modelAttributes pre-compile
    id attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
    printf("[%s] attrs(pre-compile): %s\n", tag, attrs ? [[attrs description] UTF8String] : "nil");
    
    // Compile
    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        mdl, @selector(compileWithQoS:options:error:), 21, @{}, &err);
    printf("[%s] compile: %s\n", tag, ok ? "OK" : "FAILED");
    if (err) printf("[%s]   error: %s\n", tag, [[err description] UTF8String]);
    if (!ok) { free(w); return nil; }
    
    // modelAttributes post-compile
    attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
    printf("[%s] attrs(post-compile): %s\n", tag, attrs ? [[attrs description] UTF8String] : "nil");
    
    // Load 
    err = nil;
    ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        mdl, @selector(loadWithQoS:options:error:), 21, @{}, &err);
    printf("[%s] load: %s\n", tag, ok ? "OK" : "FAILED");
    if (err) printf("[%s]   error: %s\n", tag, [[err description] UTF8String]);
    if (!ok) { free(w); return nil; }
    
    // modelAttributes post-load
    attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
    printf("[%s] attrs(post-load): %s\n", tag, attrs ? [[attrs description] UTF8String] : "nil");
    
    // Inner _ANEModel
    id inner = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(model));
    if (inner) {
        printf("[%s] inner _ANEModel:\n", tag);
        dump_props(inner, "  model");
    }
    
    free(w);
    return mdl;
}

int main(void) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        ane_init();
        printf("=== ANE Multi-Die Routing Probe ===\n\n");
        
        // Phase 1: Compile + load model A
        printf("--- Phase 1: Model A (64ch, sp=32) ---\n");
        id mdlA = make_model(64, 32, "A");
        if (!mdlA) { printf("Phase 1 failed\n"); return 1; }
        
        // Phase 2: Check client connections after first load
        printf("\n--- Phase 2: Client state after model A ---\n");
        id client = ((id(*)(Class,SEL))objc_msgSend)(g_C, @selector(sharedConnection));
        id conns = ((id(*)(id,SEL))objc_msgSend)(client, @selector(connections));
        printf("connections: %s\n", conns ? [[conns description] UTF8String] : "nil");
        id connsUsed = ((id(*)(id,SEL))objc_msgSend)(client, @selector(connectionsUsedForLoadingModels));
        printf("connectionsUsedForLoadingModels: %s\n", connsUsed ? [[connsUsed description] UTF8String] : "nil");
        
        @try {
            id conn = ((id(*)(id,SEL,id,id))objc_msgSend)(
                client, @selector(connectionForLoadingModel:options:), mdlA, @{});
            printf("connectionForLoadingModel(A): %s\n", conn ? [[conn description] UTF8String] : "nil");
            if (conn) dump_props(conn, "connA");
        } @catch(NSException *e) {
            printf("connForModel threw: %s\n", [[e reason] UTF8String]);
        }
        
        // Phase 3: Compile + load model B (different size → different hex)
        printf("\n--- Phase 3: Model B (128ch, sp=16) ---\n");
        id mdlB = make_model(128, 16, "B");
        
        // Phase 4: Check connections after both loaded
        printf("\n--- Phase 4: Client state after both models ---\n");
        conns = ((id(*)(id,SEL))objc_msgSend)(client, @selector(connections));
        printf("connections: %s\n", conns ? [[conns description] UTF8String] : "nil");
        connsUsed = ((id(*)(id,SEL))objc_msgSend)(client, @selector(connectionsUsedForLoadingModels));
        printf("connectionsUsedForLoadingModels: %s\n", connsUsed ? [[connsUsed description] UTF8String] : "nil");
        
        // Phase 5: Explore _ANEDeviceController
        printf("\n--- Phase 5: _ANEDeviceController ---\n");
        Class dcCls = NSClassFromString(@"_ANEDeviceController");
        if (dcCls) {
            unsigned int mc = 0;
            Method *ms = class_copyMethodList(object_getClass(dcCls), &mc);
            for (unsigned int i = 0; i < mc; i++)
                printf("  + %s\n", sel_getName(method_getName(ms[i])));
            free(ms);
            
            ms = class_copyMethodList(dcCls, &mc);
            for (unsigned int i = 0; i < mc; i++)
                printf("  - %s\n", sel_getName(method_getName(ms[i])));
            free(ms);
        }
        
        // Phase 6: Explore _ANEModelInstanceParameters
        printf("\n--- Phase 6: _ANEModelInstanceParameters ---\n");
        Class mipCls = NSClassFromString(@"_ANEModelInstanceParameters");
        if (mipCls) {
            @try {
                id mip = ((id(*)(Class,SEL))objc_msgSend)(mipCls, @selector(new));
                if (mip) dump_props(mip, "MIP(new)");
                else printf("MIP(new): nil\n");
            } @catch(NSException *e) {
                printf("MIP threw: %s\n", [[e reason] UTF8String]);
            }
        }
        
        // Phase 7: _ANEVirtualClient — does it expose device selection?
        printf("\n--- Phase 7: _ANEVirtualClient ---\n");
        Class vcCls = NSClassFromString(@"_ANEVirtualClient");
        if (vcCls) {
            unsigned int mc = 0;
            Method *ms = class_copyMethodList(vcCls, &mc);
            for (unsigned int i = 0; i < mc; i++)
                printf("  - %s\n", sel_getName(method_getName(ms[i])));
            free(ms);
            ms = class_copyMethodList(object_getClass(vcCls), &mc);
            for (unsigned int i = 0; i < mc; i++)
                printf("  + %s\n", sel_getName(method_getName(ms[i])));
            free(ms);
        }
        
        // Phase 8: Try setting modelAttributes with device hints before compile
        printf("\n--- Phase 8: Device hint experiment ---\n");
        {
            _Float16 *w = (_Float16*)calloc(32*32, sizeof(_Float16));
            for (int i = 0; i < 32; i++) w[i*32+i] = (_Float16)1.0f;
            NSData *wdata = build_weight_blob(w, 32, 32);
            NSString *mil = gen_mil(32, 8);
            NSDictionary *weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wdata}};
            NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
            
            id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
                g_D, @selector(modelWithMILText:weights:optionsPlist:), milData, weights, nil);
            id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
                g_I, @selector(inMemoryModelWithDescriptor:), desc);
            
            id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
            NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
            [[NSFileManager defaultManager] createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
                withIntermediateDirectories:YES attributes:nil error:nil];
            [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
            [wdata writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
            
            // Try setting modelAttributes with various device keys
            NSDictionary *devAttrs = @{
                @"deviceIndex": @1,
                @"aneIndex": @1,
                @"ANEDeviceIndex": @1,
                @"preferredDevice": @1,
                @"targetDevice": @1
            };
            @try {
                ((void(*)(id,SEL,id))objc_msgSend)(mdl, @selector(setModelAttributes:), devAttrs);
                id rb = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
                printf("setModelAttributes OK, readback: %s\n", rb ? [[rb description] UTF8String] : "nil");
            } @catch(NSException *e) {
                printf("setModelAttributes threw: %s\n", [[e reason] UTF8String]);
            }
            
            // Try compiling with options
            printf("Compiling with deviceIndex option...\n");
            NSError *err = nil;
            NSDictionary *opts = @{@"deviceIndex": @1};
            BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                mdl, @selector(compileWithQoS:options:error:), 21, opts, &err);
            printf("  compile: %s\n", ok ? "OK" : "FAILED");
            if (err) printf("  error: %s\n", [[err description] UTF8String]);
            
            if (ok) {
                err = nil;
                ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                    mdl, @selector(loadWithQoS:options:error:), 21, opts, &err);
                printf("  load: %s\n", ok ? "OK" : "FAILED");
                if (err) printf("  error: %s\n", [[err description] UTF8String]);
                
                // After load, check attrs
                id a = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
                printf("  attrs(post-load): %s\n", a ? [[a description] UTF8String] : "nil");
                
                ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
                    mdl, @selector(unloadWithQoS:error:), 21, &err);
            }
            free(w);
        }
        
        // Phase 9: Look for aned XPC protocol methods
        printf("\n--- Phase 9: _ANEDaemonConnection ---\n");
        Class dcnCls = NSClassFromString(@"_ANEDaemonConnection");
        if (dcnCls) {
            unsigned int mc = 0;
            Method *ms = class_copyMethodList(dcnCls, &mc);
            for (unsigned int i = 0; i < mc; i++)
                printf("  - %s\n", sel_getName(method_getName(ms[i])));
            free(ms);
        }
        
        // Cleanup
        NSError *e = nil;
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(mdlA, @selector(unloadWithQoS:error:), 21, &e);
        if (mdlB) ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(mdlB, @selector(unloadWithQoS:error:), 21, &e);
        
        printf("\n=== Done ===\n");
    }
    return 0;
}
