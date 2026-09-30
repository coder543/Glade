// Benchmark-only public task accounting and Metal allocation counters.
// xcrun clang -O2 -dynamiclib -fobjc-arc MemoryProbe.m \
//   -framework Foundation -framework Metal -o /tmp/phonon-memory.dylib
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <stdint.h>

int phonon_memory_snapshot(uint64_t *out, size_t count) {
    if (count != 13) return KERN_INVALID_ARGUMENT;
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t size = TASK_VM_INFO_COUNT;
    kern_return_t status = task_info(mach_task_self(), TASK_VM_INFO,
                                    (task_info_t)&info, &size);
    if (status != KERN_SUCCESS) return status;
    if (size < TASK_VM_INFO_REV7_COUNT) return KERN_NOT_SUPPORTED;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return KERN_NOT_SUPPORTED;
        out[0] = info.phys_footprint;
        out[1] = info.resident_size;
        out[2] = info.compressed;
        out[3] = MAX(0, info.ledger_tag_graphics_footprint);
        out[4] = MAX(0, info.ledger_tag_graphics_footprint_compressed);
        out[5] = MAX(0, info.ledger_tag_graphics_nofootprint);
        out[6] = MAX(0, info.ledger_tag_graphics_nofootprint_compressed);
        out[7] = MAX(0, info.ledger_tag_neural_footprint);
        out[8] = MAX(0, info.ledger_tag_neural_nofootprint_total);
        out[9] = info.device;
        out[10] = device.currentAllocatedSize;
        out[11] = out[0] + out[8];
        out[12] = out[11] + out[5] + out[6];
    }
    return KERN_SUCCESS;
}
