#include <mach/mach.h>
#include <stdint.h>

/* Public client-task ledgers, including neural allocations outside footprint. */
int kokoro_task_memory(uint64_t values[4]) {
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t result = task_info(mach_task_self(), TASK_VM_INFO,
                                    (task_info_t)&info, &count);
    if (result != KERN_SUCCESS) return result;
    uint64_t neural = info.ledger_tag_neural_nofootprint_total > 0
        ? (uint64_t)info.ledger_tag_neural_nofootprint_total : 0;
    values[0] = info.resident_size;
    values[1] = info.phys_footprint;
    values[2] = neural;
    values[3] = info.phys_footprint + neural;
    return 0;
}
