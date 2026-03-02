// Probe _ANEDeviceInfo for multi-die info + test dual _ANEClient
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>

int main(void) {
    @autoreleasepool {
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);

        Class deviceInfo = NSClassFromString(@"_ANEDeviceInfo");
        Class client = NSClassFromString(@"_ANEClient");
        Class virtualClient = NSClassFromString(@"_ANEVirtualClient");

        printf("=== _ANEDeviceInfo ===\n");
        printf("hasANE: %d\n", (int)((BOOL(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(hasANE)));
        printf("numANEs: %ld\n", (long)((NSInteger(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(numANEs)));
        printf("numANECores: %ld\n", (long)((NSInteger(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(numANECores)));
        
        NSString *archType = ((id(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(aneArchitectureType));
        printf("aneArchitectureType: %s\n", [archType UTF8String]);
        
        NSString *subType = ((id(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(aneSubType));
        printf("aneSubType: %s\n", subType ? [subType UTF8String] : "nil");
        
        NSString *boardType = ((id(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(aneBoardType));
        printf("aneBoardType: %s\n", boardType ? [boardType UTF8String] : "nil");
        
        NSString *buildVer = ((id(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(buildVersion));
        printf("buildVersion: %s\n", buildVer ? [buildVer UTF8String] : "nil");

        NSString *productName = ((id(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(productName));
        printf("productName: %s\n", productName ? [productName UTF8String] : "nil");

        printf("isVirtualMachine: %d\n", (int)((BOOL(*)(Class,SEL))objc_msgSend)(deviceInfo, @selector(isVirtualMachine)));

        printf("\n=== _ANEClient connections ===\n");
        id shared = ((id(*)(Class,SEL))objc_msgSend)(client, @selector(sharedConnection));
        printf("sharedConnection: %s\n", [[shared description] UTF8String]);
        
        id conns = ((id(*)(id,SEL))objc_msgSend)(shared, @selector(connections));
        printf("connections: %s\n", conns ? [[conns description] UTF8String] : "nil");

        id connsUsed = ((id(*)(id,SEL))objc_msgSend)(shared, @selector(connectionsUsedForLoadingModels));
        printf("connectionsUsedForLoadingModels: %s\n", connsUsed ? [[connsUsed description] UTF8String] : "nil");
        
        BOOL isVirtual = ((BOOL(*)(id,SEL))objc_msgSend)(shared, @selector(isVirtualClient));
        printf("isVirtualClient: %d\n", isVirtual);

        id priorityQ = ((id(*)(id,SEL))objc_msgSend)(shared, @selector(priorityQ));
        printf("priorityQ: %s\n", priorityQ ? [[priorityQ description] UTF8String] : "nil");

        // Try creating a second client and check if connections differ
        printf("\n=== Second _ANEClient ===\n");
        id client2 = ((id(*)(Class,SEL))objc_msgSend)(client, @selector(new));
        printf("client2: %s\n", [[client2 description] UTF8String]);
        id conns2 = ((id(*)(id,SEL))objc_msgSend)(client2, @selector(connections));
        printf("client2 connections: %s\n", conns2 ? [[conns2 description] UTF8String] : "nil");

        // Check VirtualClient for numANEs
        printf("\n=== _ANEVirtualClient ===\n");
        id vc = ((id(*)(Class,SEL))objc_msgSend)(virtualClient, @selector(new));
        if (vc) {
            NSInteger vcNumANEs = ((NSInteger(*)(id,SEL))objc_msgSend)(vc, @selector(numANEs));
            printf("VirtualClient numANEs: %ld\n", (long)vcNumANEs);
        }
    }
    return 0;
}
