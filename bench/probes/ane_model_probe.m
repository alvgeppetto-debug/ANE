// Probe: compile a tiny MIL model, check modelAttributes + load routing
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>

int main(void) {
    @autoreleasepool {
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        
        Class descCls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class inMemCls = NSClassFromString(@"_ANEInMemoryModel");
        Class clientCls = NSClassFromString(@"_ANEClient");
        
        // Minimal MIL: identity function y=x (simplest possible)
        NSString *mil = @"program ident(x) {\n"
            "  func main(%x: tensor<fp16, [1, 16, 1, 1]>) -> (tensor<fp16, [1, 16, 1, 1]>) {\n"
            "    return (%x);\n"
            "  }\n"
            "}\n";
        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        
        // Create descriptor 
        id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
            descCls, @selector(modelWithMILText:weights:optionsPlist:),
            milData, nil, nil);
        printf("descriptor: %s\n", desc ? "OK" : "FAILED");
        if (!desc) return 1;
        
        // Create InMemoryModel
        id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
            inMemCls, @selector(inMemoryModelWithDescriptor:), desc);
        printf("inMemModel: %s\n", mdl ? "OK" : "FAILED");
        if (!mdl) return 1;
        
        // Check modelAttributes before compile
        id attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
        printf("\nmodelAttributes (pre-compile): %s\n", attrs ? [[attrs description] UTF8String] : "nil");
        
        // Check program before compile
        id prog = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(program));
        printf("program (pre-compile): %s\n", prog ? [[prog description] UTF8String] : "nil");
        
        // Compile
        printf("\nCompiling...\n");
        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            mdl, @selector(compileWithQoS:options:error:), 21, @{}, &err);
        printf("compile: %s\n", ok ? "SUCCESS" : "FAILED");
        if (err) printf("  error: %s\n", [[err description] UTF8String]);
        if (!ok) return 1;
        
        // Check modelAttributes after compile
        attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
        printf("\nmodelAttributes (post-compile): %s\n", attrs ? [[attrs description] UTF8String] : "nil");
        
        // Check program after compile
        prog = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(program));
        printf("program (post-compile): %s\n", prog ? [[prog description] UTF8String] : "nil");
        
        // Load
        printf("\nLoading...\n");
        err = nil;
        ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            mdl, @selector(loadWithQoS:options:error:), 21, @{}, &err);
        printf("load: %s\n", ok ? "SUCCESS" : "FAILED");
        if (err) printf("  error: %s\n", [[err description] UTF8String]);
        
        // Check modelAttributes after load
        attrs = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(modelAttributes));
        printf("\nmodelAttributes (post-load): %s\n", attrs ? [[attrs description] UTF8String] : "nil");
        
        // Check program handle
        id programHandle = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(programHandle));
        printf("programHandle (post-load): %s\n", programHandle ? [[programHandle description] UTF8String] : "nil");
        
        // Check _ANEModel's model property
        id innerModel = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(model));
        if (innerModel) {
            printf("\n_ANEModel inner:\n");
            id modelAttrs = ((id(*)(id,SEL))objc_msgSend)(innerModel, @selector(modelAttributes));
            printf("  modelAttributes: %s\n", modelAttrs ? [[modelAttrs description] UTF8String] : "nil");
            
            NSInteger state = ((NSInteger(*)(id,SEL))objc_msgSend)(innerModel, @selector(state));
            printf("  state: %ld\n", (long)state);
            
            NSInteger qd = ((NSInteger(*)(id,SEL))objc_msgSend)(innerModel, @selector(queueDepth));
            printf("  queueDepth: %ld\n", (long)qd);
            
            id ph = ((id(*)(id,SEL))objc_msgSend)(innerModel, @selector(programHandle));
            printf("  programHandle: %s\n", ph ? [[ph description] UTF8String] : "nil");

            id ibh = ((id(*)(id,SEL))objc_msgSend)(innerModel, @selector(intermediateBufferHandle));
            printf("  intermediateBufferHandle: %s\n", ibh ? [[ibh description] UTF8String] : "nil");
        }
        
        // Now test: try loading the same model again via loadModelNewInstance
        printf("\n=== loadModelNewInstance experiment ===\n");
        id sharedClient = ((id(*)(Class,SEL))objc_msgSend)(clientCls, @selector(sharedConnection));
        
        // After load, check connectionsUsedForLoadingModels
        id connsUsed = ((id(*)(id,SEL))objc_msgSend)(sharedClient, @selector(connectionsUsedForLoadingModels));
        printf("connectionsUsedForLoadingModels: %s\n", connsUsed ? [[connsUsed description] UTF8String] : "nil");
        
        id conns = ((id(*)(id,SEL))objc_msgSend)(sharedClient, @selector(connections));
        printf("connections: %s\n", conns ? [[conns description] UTF8String] : "nil");
        
        // Unload
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
            mdl, @selector(unloadWithQoS:error:), 21, &err);
        printf("\nUnloaded.\n");
    }
    return 0;
}
