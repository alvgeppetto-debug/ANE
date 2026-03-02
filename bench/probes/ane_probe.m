// Probe ANE private API for multi-die selectors
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <dlfcn.h>

static void dump_class_methods(Class cls, const char *name) {
    printf("\n=== %s ===\n", name);
    unsigned int count;
    
    Method *methods = class_copyMethodList(cls, &count);
    printf("Instance methods (%u):\n", count);
    for (unsigned int i = 0; i < count; i++) {
        SEL sel = method_getName(methods[i]);
        printf("  - %s\n", sel_getName(sel));
    }
    free(methods);
    
    Class metacls = object_getClass((id)cls);
    methods = class_copyMethodList(metacls, &count);
    printf("Class methods (%u):\n", count);
    for (unsigned int i = 0; i < count; i++) {
        SEL sel = method_getName(methods[i]);
        printf("  + %s\n", sel_getName(sel));
    }
    free(methods);
    
    objc_property_t *props = class_copyPropertyList(cls, &count);
    printf("Properties (%u):\n", count);
    for (unsigned int i = 0; i < count; i++) {
        const char *propName = property_getName(props[i]);
        const char *propAttr = property_getAttributes(props[i]);
        printf("  @property %s  (%s)\n", propName, propAttr ? propAttr : "?");
    }
    free(props);
}

int main(void) {
    @autoreleasepool {
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        
        unsigned int count;
        Class *classes = objc_copyClassList(&count);
        for (unsigned int i = 0; i < count; i++) {
            const char *name = class_getName(classes[i]);
            if (name && (strstr(name, "ANE") || strstr(name, "Ane") || strstr(name, "ane"))) {
                dump_class_methods(classes[i], name);
            }
        }
        free(classes);
    }
    return 0;
}
