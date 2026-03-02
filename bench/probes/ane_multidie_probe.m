// Multi-die ANE probe: compile real model, inspect attributes + routing
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>

static Class g_ANEDesc, g_ANEInMem, g_ANEReq, g_ANEIO, g_ANEClient;

static void ane_init(void) {
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    g_ANEDesc   = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_ANEInMem  = NSClassFromString(@"_ANEInMemoryModel");
    g_ANEReq    = NSClassFromString(@"_ANERequest");
    g_ANEIO     = NSClassFromString(@"_ANEIOSurfaceObject");
    g_ANEClient = NSClassFromString(@"_ANEClient");
}

// Minimal matmul MIL: y = W @ x  (2 inputs, 1 output)
static NSData *gen_mil(int in_ch, int out_ch, int spatial) {
    NSString *mil = [NSString stringWithFormat:
        @"program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternalfb\", \"\"}, "
        "{\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "    func main<ios18>(tensor<fp32, [1, %d, %d]> x, tensor<fp32, [1, %d, %d]> W) {\n"
        "        string to_fp16 = const()[name = string(\"to_fp16\"), val = string(\"fp16\")];\n"
        "        tensor<fp16, [1, %d, %d]> x16 = cast(dtype = to_fp16, x = x)[name = string(\"cast_x\")];\n"
        "        tensor<fp16, [1, %d, %d]> W16 = cast(dtype = to_fp16, x = W)[name = string(\"cast_W\")];\n"
        "        bool tx = const()[name = string(\"tx\"), val = bool(false)];\n"
        "        bool ty = const()[name = string(\"ty\"), val = bool(false)];\n"
        "        tensor<fp16, [1, %d, %d]> y16 = matmul(transpose_x = tx, transpose_y = ty, x = W16, y = x16)"
        "[name = string(\"mm\")];\n"
        "        string to_fp32 = const()[name = string(\"to_fp32\"), val = string(\"fp32\")];\n"
        "        tensor<fp32, [1, %d, %d]> y = cast(dtype = to_fp32, x = y16)[name = string(\"cast_out\")];\n"
        "    } -> (y);\n"
        "}\n",
        in_ch, spatial,     // x
        out_ch, in_ch,      // W
        in_ch, spatial,     // x16
        out_ch, in_ch,      // W16
        out_ch, spatial,    // y16
        out_ch, spatial     // y
    ];
    return [mil dataUsingEncoding:NSUTF8StringEncoding];
}

static void dump_all_props(id obj, const char *label) {
    if (!obj) { printf("  %s: nil\n", label); return; }
    printf("  %s class: %s\n", label, object_getClassName(obj));
    
    unsigned int count = 0;
    objc_property_t *props = class_copyPropertyList([obj class], &count);
    for (unsigned int i = 0; i < count; i++) {
        const char *name = property_getName(props[i]);
        @try {
            id val = [obj valueForKey:[NSString stringWithUTF8String:name]];
            printf("    .%s = %s\n", name, val ? [[val description] UTF8String] : "nil");
        } @catch(NSException *e) {
            printf("    .%s = <exception: %s>\n", name, [[e reason] UTF8String]);
        }
    }
    free(props);
}

static id compile_and_load(NSData *milData, const char *tag) {
    id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
        g_ANEDesc, @selector(modelWithMILText:weights:optionsPlist:),
        milData, nil, nil);
    if (!desc) { printf("[%s] descriptor: FAILED\n", tag); return nil; }
    
    id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
        g_ANEInMem, @selector(inMemoryModelWithDescriptor:), desc);
    if (!mdl) { printf("[%s] model: FAILED\n", tag); return nil; }
    
    // Pre-populate temp dir
    id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    [[NSFileManager defaultManager] createDirectoryAtPath:td
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    
    printf("[%s] hexId: %s\n", tag, [hx UTF8String]);
    
    // Check modelAttributes pre-compile
    id attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
    printf("[%s] modelAttributes (pre-compile): %s\n", tag,
           attrs ? [[attrs description] UTF8String] : "nil");
    
    // Compile
    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        mdl, @selector(compileWithQoS:options:error:), 21, @{}, &err);
    printf("[%s] compile: %s\n", tag, ok ? "OK" : "FAILED");
    if (err) printf("[%s] compile error: %s\n", tag, [[err description] UTF8String]);
    if (!ok) return nil;
    
    // Check modelAttributes post-compile
    attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
    printf("[%s] modelAttributes (post-compile): %s\n", tag,
           attrs ? [[attrs description] UTF8String] : "nil");
    
    // Load
    err = nil;
    ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        mdl, @selector(loadWithQoS:options:error:), 21, @{}, &err);
    printf("[%s] load: %s\n", tag, ok ? "OK" : "FAILED");
    if (err) printf("[%s] load error: %s\n", tag, [[err description] UTF8String]);
    if (!ok) return nil;
    
    // Check modelAttributes post-load
    attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
    printf("[%s] modelAttributes (post-load): %s\n", tag,
           attrs ? [[attrs description] UTF8String] : "nil");
    
    // Check inner _ANEModel
    id innerModel = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(model));
    if (innerModel) {
        printf("[%s] inner _ANEModel:\n", tag);
        dump_all_props(innerModel, "  inner");
    }
    
    return mdl;
}

int main(void) {
    @autoreleasepool {
        ane_init();
        printf("=== ANE Multi-Die Routing Probe ===\n\n");
        
        // --- Phase 1: Compile and inspect a model ---
        printf("--- Phase 1: Single model compile + inspect ---\n");
        NSData *mil1 = gen_mil(64, 64, 8);  // small matmul
        id mdl1 = compile_and_load(mil1, "A");
        if (!mdl1) {
            printf("Phase 1 failed, exiting\n");
            return 1;
        }
        
        // Check client connections after first load
        printf("\n--- Phase 2: Client connection state after load ---\n");
        id client = ((id(*)(Class,SEL))objc_msgSend)(g_ANEClient, @selector(sharedConnection));
        printf("sharedClient: %s\n", client ? "OK" : "nil");
        
        id conns = ((id(*)(id,SEL))objc_msgSend)(client, @selector(connections));
        printf("connections: %s\n", conns ? [[conns description] UTF8String] : "nil");
        
        id connsUsed = ((id(*)(id,SEL))objc_msgSend)(client, @selector(connectionsUsedForLoadingModels));
        printf("connectionsUsedForLoadingModels: %s\n", connsUsed ? [[connsUsed description] UTF8String] : "nil");
        
        // Try connectionForLoadingModel:options:
        printf("\n--- Phase 3: connectionForLoadingModel exploration ---\n");
        @try {
            id conn = ((id(*)(id,SEL,id,id))objc_msgSend)(
                client, @selector(connectionForLoadingModel:options:), mdl1, @{});
            printf("connectionForLoadingModel (empty opts): %s\n", 
                   conn ? [[conn description] UTF8String] : "nil");
            if (conn) dump_all_props(conn, "connection");
        } @catch(NSException *e) {
            printf("connectionForLoadingModel threw: %s\n", [[e reason] UTF8String]);
        }
        
        // --- Phase 4: Load second model to see routing ---
        printf("\n--- Phase 4: Load second model ---\n");
        NSData *mil2 = gen_mil(128, 128, 8);  // different size
        id mdl2 = compile_and_load(mil2, "B");
        
        if (mdl2) {
            // Check connections after second load
            conns = ((id(*)(id,SEL))objc_msgSend)(client, @selector(connections));
            printf("\nconnections (after 2 loads): %s\n", 
                   conns ? [[conns description] UTF8String] : "nil");
            
            connsUsed = ((id(*)(id,SEL))objc_msgSend)(client, @selector(connectionsUsedForLoadingModels));
            printf("connectionsUsedForLoadingModels (after 2 loads): %s\n", 
                   connsUsed ? [[connsUsed description] UTF8String] : "nil");
        }
        
        // --- Phase 5: Try DeviceController ---
        printf("\n--- Phase 5: _ANEDeviceController exploration ---\n");
        Class dcCls = NSClassFromString(@"_ANEDeviceController");
        if (dcCls) {
            // List class methods
            unsigned int mcount = 0;
            Method *methods = class_copyMethodList(object_getClass(dcCls), &mcount);
            printf("_ANEDeviceController class methods:\n");
            for (unsigned int i = 0; i < mcount; i++) {
                printf("  + %s\n", sel_getName(method_getName(methods[i])));
            }
            free(methods);
            
            @try {
                id dc = ((id(*)(Class,SEL))objc_msgSend)(dcCls, @selector(new));
                if (dc) {
                    printf("DeviceController (new): %s\n", [[dc description] UTF8String]);
                    dump_all_props(dc, "dc");
                } else {
                    printf("DeviceController (new): nil\n");
                }
            } @catch(NSException *e) {
                printf("DeviceController threw: %s\n", [[e reason] UTF8String]);
            }
        }
        
        // --- Phase 6: Explore options keys ---
        printf("\n--- Phase 6: Try compile/load with device options ---\n");
        NSData *mil3 = gen_mil(32, 32, 4);
        id desc3 = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
            g_ANEDesc, @selector(modelWithMILText:weights:optionsPlist:),
            mil3, nil, nil);
        id mdl3 = ((id(*)(Class,SEL,id))objc_msgSend)(
            g_ANEInMem, @selector(inMemoryModelWithDescriptor:), desc3);
        
        if (mdl3) {
            id hx = ((id(*)(id,SEL))objc_msgSend)(mdl3, @selector(hexStringIdentifier));
            NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
            [[NSFileManager defaultManager] createDirectoryAtPath:td
                withIntermediateDirectories:YES attributes:nil error:nil];
            [mil3 writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
            
            // Try setting modelAttributes with device hints
            NSDictionary *deviceHints = @{
                @"deviceIndex": @1,
                @"aneIndex": @1,
                @"ANEDeviceIndex": @1,
                @"preferredDevice": @1
            };
            @try {
                ((void(*)(id,SEL,id))objc_msgSend)(mdl3, @selector(setModelAttributes:), deviceHints);
                printf("setModelAttributes succeeded with device hints\n");
                
                id readBack = ((id(*)(id,SEL))objc_msgSend)(mdl3, @selector(modelAttributes));
                printf("modelAttributes readback: %s\n", readBack ? [[readBack description] UTF8String] : "nil");
            } @catch(NSException *e) {
                printf("setModelAttributes threw: %s\n", [[e reason] UTF8String]);
            }
            
            // Compile with device options
            NSError *err = nil;
            NSDictionary *compileOpts = @{
                @"deviceIndex": @1,
                @"ANEDeviceIndex": @1
            };
            @try {
                BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                    mdl3, @selector(compileWithQoS:options:error:), 21, compileOpts, &err);
                printf("compile with deviceIndex=1: %s\n", ok ? "OK" : "FAILED");
                if (err) printf("  error: %s\n", [[err description] UTF8String]);
                
                if (ok) {
                    // Load with device options
                    err = nil;
                    NSDictionary *loadOpts = @{
                        @"deviceIndex": @1,
                        @"ANEDeviceIndex": @1
                    };
                    ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                        mdl3, @selector(loadWithQoS:options:error:), 21, loadOpts, &err);
                    printf("load with deviceIndex=1: %s\n", ok ? "OK" : "FAILED");
                    if (err) printf("  error: %s\n", [[err description] UTF8String]);
                }
            } @catch(NSException *e) {
                printf("compile/load with options threw: %s\n", [[e reason] UTF8String]);
            }
        }
        
        // --- Phase 7: Check _ANEModelInstanceParameters ---
        printf("\n--- Phase 7: _ANEModelInstanceParameters ---\n");
        Class mipCls = NSClassFromString(@"_ANEModelInstanceParameters");
        if (mipCls) {
            @try {
                id mip = ((id(*)(Class,SEL))objc_msgSend)(mipCls, @selector(new));
                if (mip) {
                    dump_all_props(mip, "ModelInstanceParameters");
                } else {
                    printf("ModelInstanceParameters (new): nil\n");
                }
            } @catch(NSException *e) {
                printf("MIP threw: %s\n", [[e reason] UTF8String]);
            }
        }
        
        // --- Phase 8: Check _ANEVirtualClient ---
        printf("\n--- Phase 8: _ANEVirtualClient ---\n");
        Class vcCls = NSClassFromString(@"_ANEVirtualClient");
        if (vcCls) {
            unsigned int mcount = 0;
            Method *methods = class_copyMethodList(vcCls, &mcount);
            printf("_ANEVirtualClient instance methods:\n");
            for (unsigned int i = 0; i < mcount; i++) {
                printf("  - %s\n", sel_getName(method_getName(methods[i])));
            }
            free(methods);
            
            methods = class_copyMethodList(object_getClass(vcCls), &mcount);
            printf("_ANEVirtualClient class methods:\n");
            for (unsigned int i = 0; i < mcount; i++) {
                printf("  + %s\n", sel_getName(method_getName(methods[i])));
            }
            free(methods);
        }
        
        // Cleanup
        NSError *e = nil;
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(mdl1, @selector(unloadWithQoS:error:), 21, &e);
        if (mdl2) ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(mdl2, @selector(unloadWithQoS:error:), 21, &e);
        
        printf("\n=== Probe complete ===\n");
    }
    return 0;
}
