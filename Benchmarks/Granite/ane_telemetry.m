// Research-only, read-only IOReport sampler. Private telemetry APIs are not
// linked into STTCoreAI or Lexeme. Channel meanings must be checked per chip.
// API signatures cross-checked against vladkens/macmon src_lib/sources.rs.
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <unistd.h>

#define LOAD(ret, name, args) ret (*name) args = dlsym(lib, #name); if (!name) return 2
int main(int argc, const char **argv) { @autoreleasepool {
    void *lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
    if (!lib) return 2;
    LOAD(CFDictionaryRef, IOReportCopyAllChannels, (uint64_t,uint64_t));
    LOAD(void *, IOReportCreateSubscription, (void *,CFMutableDictionaryRef,CFMutableDictionaryRef *,uint64_t,CFTypeRef));
    LOAD(CFDictionaryRef, IOReportCreateSamples, (void *,CFMutableDictionaryRef,CFTypeRef));
    LOAD(CFDictionaryRef, IOReportCreateSamplesDelta, (CFDictionaryRef,CFDictionaryRef,CFTypeRef));
    LOAD(CFStringRef, IOReportChannelGetGroup, (CFDictionaryRef));
    LOAD(CFStringRef, IOReportChannelGetSubGroup, (CFDictionaryRef));
    LOAD(CFStringRef, IOReportChannelGetChannelName, (CFDictionaryRef));
    LOAD(CFStringRef, IOReportChannelGetUnitLabel, (CFDictionaryRef));
    LOAD(int64_t, IOReportSimpleGetIntegerValue, (CFDictionaryRef,int));
    LOAD(int, IOReportStateGetCount, (CFDictionaryRef));
    LOAD(CFStringRef, IOReportStateGetNameForIndex, (CFDictionaryRef,int));
    LOAD(int64_t, IOReportStateGetResidency, (CFDictionaryRef,int));
    NSDictionary *all = CFBridgingRelease(IOReportCopyAllChannels(0,0));
    NSMutableArray *selected = [NSMutableArray array];
    for (NSDictionary *channel in all[@"IOReportChannels"]) {
        NSString *name = (__bridge NSString *)IOReportChannelGetChannelName((__bridge CFDictionaryRef)channel);
        if ([name containsString:@"ANE"]) [selected addObject:channel];
    }
    NSMutableDictionary *channels = [all mutableCopy];
    channels[@"IOReportChannels"] = selected;
    CFMutableDictionaryRef subscribed = NULL;
    void *subscription = IOReportCreateSubscription(NULL,(__bridge CFMutableDictionaryRef)channels,&subscribed,0,NULL);
    if (!subscription || !subscribed) { fprintf(stderr,"No telemetry subscription\n"); return 3; }
    CFDictionaryRef before = IOReportCreateSamples(subscription,subscribed,NULL);
    int iterations = argc > 1 ? atoi(argv[1]) : 1;
    for (int i=0;i<iterations;i++) { @autoreleasepool {
        double start = NSProcessInfo.processInfo.systemUptime;
        usleep(500000);
        CFDictionaryRef after = IOReportCreateSamples(subscription,subscribed,NULL);
        CFDictionaryRef delta = IOReportCreateSamplesDelta(before,after,NULL);
        NSMutableArray *values = [NSMutableArray array];
        for (NSDictionary *item in ((__bridge NSDictionary *)delta)[@"IOReportChannels"]) {
            CFDictionaryRef ch = (__bridge CFDictionaryRef)item;
            NSMutableDictionary *v = [@{@"group": (__bridge NSString *)IOReportChannelGetGroup(ch) ?: @"",
                @"subgroup": (__bridge NSString *)IOReportChannelGetSubGroup(ch) ?: @"",
                @"name": (__bridge NSString *)IOReportChannelGetChannelName(ch) ?: @"",
                @"unit": (__bridge NSString *)IOReportChannelGetUnitLabel(ch) ?: @""} mutableCopy];
            NSString *unit = v[@"unit"];
            if ([unit isEqual:@"B"] || [unit isEqual:@"mJ"] || [unit isEqual:@"uJ"] || [unit isEqual:@"nJ"]) {
                v[@"value"] = @(IOReportSimpleGetIntegerValue(ch,0));
            } else {
                NSMutableArray *states = [NSMutableArray array];
                int count = IOReportStateGetCount(ch);
                for(int j=0;j<count && j<256;j++) [states addObject:@{
                    @"name": (__bridge NSString *)IOReportStateGetNameForIndex(ch,j) ?: @"",
                    @"residency": @(IOReportStateGetResidency(ch,j))}];
                v[@"states"] = states;
            }
            [values addObject:v];
        }
        NSData *data = [NSJSONSerialization dataWithJSONObject:@{@"uptime":@(start),@"seconds":@(NSProcessInfo.processInfo.systemUptime-start),@"channels":values} options:0 error:NULL];
        fwrite(data.bytes,1,data.length,stdout); putchar('\n'); fflush(stdout);
        CFRelease(delta); CFRelease(before); before=after;
    }}
    CFRelease(before); CFRelease(subscribed);
    return 0;
}}
