// Probe _ANEClient connections and model loading per device
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>

int main(void) {
    @autoreleasepool {
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);

        Class client = NSClassFromString(@"_ANEClient");
        Class daemonConn = NSClassFromString(@"_ANEDaemonConnection");

        printf("=== _ANEDaemonConnection factory methods ===\n");
        id dc1 = ((id(*)(Class,SEL))objc_msgSend)(daemonConn, @selector(daemonConnection));
        printf("daemonConnection: %s\n", dc1 ? [[dc1 description] UTF8String] : "nil");
        
        id dc2 = ((id(*)(Class,SEL))objc_msgSend)(daemonConn, @selector(daemonConnectionRestricted));
        printf("daemonConnectionRestricted: %s\n", dc2 ? [[dc2 description] UTF8String] : "nil");
        
        id dc3 = ((id(*)(Class,SEL))objc_msgSend)(daemonConn, @selector(userDaemonConnection));
        printf("userDaemonConnection: %s\n", dc3 ? [[dc3 description] UTF8String] : "nil");

        printf("\n=== _ANEClient ===\n");
        // Use sharedConnection
        id shared = ((id(*)(Class,SEL))objc_msgSend)(client, @selector(sharedConnection));
        printf("sharedConnection class: %s\n", class_getName([shared class]));
        
        // Check connection
        id conn = ((id(*)(id,SEL))objc_msgSend)(shared, @selector(conn));
        printf("conn: %s\n", conn ? [[conn description] UTF8String] : "nil");
        
        // Check connections dictionary
        id connections = ((id(*)(id,SEL))objc_msgSend)(shared, @selector(connections));
        printf("connections dict: %s\n", connections ? [[connections description] UTF8String] : "nil");
        
        // Create fresh client
        id c2 = ((id(*)(id,SEL))objc_msgSend)(((id(*)(Class,SEL))objc_msgSend)(client, @selector(alloc)), @selector(init));
        printf("\nFresh client class: %s\n", class_getName([c2 class]));
        id c2conn = ((id(*)(id,SEL))objc_msgSend)(c2, @selector(conn));
        printf("Fresh client conn: %s\n", c2conn ? [[c2conn description] UTF8String] : "nil");
        id c2conns = ((id(*)(id,SEL))objc_msgSend)(c2, @selector(connections));
        printf("Fresh client connections: %s\n", c2conns ? [[c2conns description] UTF8String] : "nil");

        // Check DaemonConnection internals
        printf("\n=== DaemonConnection XPC ===\n");
        if (conn) {
            id xpc = ((id(*)(id,SEL))objc_msgSend)(conn, @selector(daemonConnection));
            printf("XPC connection: %s\n", xpc ? [[xpc description] UTF8String] : "nil");
        }

        // Check _ANEInMemoryModel for connection/model routing
        printf("\n=== _ANEInMemoryModel connection routing ===\n");
        Class inMemModel = NSClassFromString(@"_ANEInMemoryModel");
        unsigned int count;
        Method *methods = class_copyMethodList(inMemModel, &count);
        for (unsigned int i = 0; i < count; i++) {
            SEL sel = method_getName(methods[i]);
            const char *name = sel_getName(sel);
            if (strstr(name, "onnect") || strstr(name, "evice") || strstr(name, "lient") 
                || strstr(name, "rogram") || strstr(name, "odel") || strstr(name, "nstance")
                || strstr(name, "oad") || strstr(name, "ompile") || strstr(name, "val")
                || strstr(name, "hain") || strstr(name, "ttribute")) {
                printf("  - %s\n", name);
            }
        }
        free(methods);

        // Check model for modelAttributes 
        Class model = NSClassFromString(@"_ANEModel");
        printf("\n=== _ANEModel ===\n");
        methods = class_copyMethodList(model, &count);
        printf("Instance methods (%u):\n", count);
        for (unsigned int i = 0; i < count; i++) {
            SEL sel = method_getName(methods[i]);
            printf("  - %s\n", sel_getName(sel));
        }
        free(methods);
        Class metacls = object_getClass((id)model);
        methods = class_copyMethodList(metacls, &count);
        printf("Class methods (%u):\n", count);
        for (unsigned int i = 0; i < count; i++) {
            printf("  + %s\n", sel_getName(method_getName(methods[i])));
        }
        free(methods);
    }
    return 0;
}
