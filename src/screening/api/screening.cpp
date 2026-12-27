// ============================================================================
// Host-Side C-ABI Interface Wrappers
// ============================================================================

// C-ABI entry points for callers loading the pipeline as a shared library: releasing a K0
// result handle, and materializing the host-side descriptor arrays on demand. The K0-K3 schedules
// under src/screening/schedule and the descriptor-state lifecycle use the same opaque K0 handle.
#include "../types/pipeline_state.h"
#include "screening.h"

namespace screening {
void free_device(DeviceDescriptorArrays& device_descriptors);
}

extern "C" {

// ============================================================================
// K0 Free
// ============================================================================
// Releases device and host resources associated with a K0Result handle.
SCREENING_EXPORT void k0_free(void* handle) {
    K0Result* result = (K0Result*)handle;
    if (!result) return;
    screening::free_device(result->device_descriptors);
    delete result;
}

// ============================================================================
// K0 Materialize Host Descriptors
// ============================================================================
// Populates host_descriptors from the device tables. The pipeline never calls this itself,
// so an external caller must invoke it before reading any host-side descriptor field.
SCREENING_EXPORT void k0_materialize_host_desc(void* handle) {
    K0Result* result = (K0Result*)handle;
    if (!result) return;
    screening::copy_host_desc(result->device_descriptors, result->host_descriptors);
}

}  // extern "C"
