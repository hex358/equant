// ============================================================================
// Pipeline State Structures and POD Memory Containers
// ============================================================================

#pragma once

#include "descriptor.h"
#include "../../../third_party/vallado/SGP4.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

// ============================================================================
// PodArray - Uninitialized Memory Buffer
// ============================================================================
// Move-only array that allocates raw storage without value-initializing it, so large POD
// arrays are not written twice. Allocates pinned host memory when use_pinned_memory is set.
template <class T>
struct PodArray {
    T* storage = nullptr;
    size_t element_count = 0;
    bool uses_pinned_memory = false;

    PodArray() = default;
    explicit PodArray(size_t requested_element_count, bool use_pinned_memory = false)
        : element_count(requested_element_count), uses_pinned_memory(use_pinned_memory) {
        if (requested_element_count) {
            if (uses_pinned_memory) {
                cudaHostAlloc(&storage, requested_element_count * sizeof(T), cudaHostAllocDefault);
            } else {
                storage = static_cast<T*>(::operator new(requested_element_count * sizeof(T)));
            }
        }
    }
    PodArray(PodArray&& source) noexcept
        : storage(source.storage), element_count(source.element_count),
          uses_pinned_memory(source.uses_pinned_memory) {
        source.storage = nullptr;
        source.element_count = 0;
    }
    PodArray& operator=(PodArray&& source) noexcept {
        if (this != &source) {
            if (storage) {
                if (uses_pinned_memory) {
                    cudaFreeHost(storage);
                } else {
                    ::operator delete(storage);
                }
            }
            storage = source.storage;
            element_count = source.element_count;
            uses_pinned_memory = source.uses_pinned_memory;
            source.storage = nullptr;
            source.element_count = 0;
        }
        return *this;
    }
    PodArray(const PodArray&) = delete;
    PodArray& operator=(const PodArray&) = delete;
    ~PodArray() {
        if (storage) {
            if (uses_pinned_memory) {
                cudaFreeHost(storage);
            } else {
                ::operator delete(storage);
            }
        }
    }

    T& operator[](size_t index) { return storage[index]; }
    const T& operator[](size_t index) const { return storage[index]; }
    T* data() { return storage; }
    const T* data() const { return storage; }
    size_t size() const { return element_count; }
    bool empty() const { return element_count == 0; }
};

// ============================================================================
// K0Result - Stage K0 Ingestion Output State
// ============================================================================
// Everything k0_run_ex hands back, behind the opaque handle the C ABI exposes. The SGP4
// propagation contexts do not survive the call: they exist only to produce the RawInit records
// build_device_soa consumes, and are released with the rest of that call's scratch.
//
// The C API exposes this state as an opaque handle. The verifier and the implementations under
// src/screening/api and src/screening/schedule include this definition before decoding that handle.
struct K0Result {
    // Host mirror of the descriptor tables. Only n and norad_catalogue_ids are filled unless
    // the caller asked build_device_soa to retain the rest; see HostDescriptorArrays.
    screening::HostDescriptorArrays host_descriptors;
    // Near-earth object indices grouped by retained harmonic count K, one vector per K.
    std::vector<int> harmonic_bucket_object_indices[screening::K_MAX + 1];
    // Objects that left harmonic screening, named by catalogue ID rather than by index.
    std::vector<int> routed_norad_catalogue_ids;
    screening::DeviceDescriptorArrays device_descriptors;
    // Objects read from the catalogue, near-earth and routed together.
    int total_catalogue_object_count = 0;
    // Objects rejected by SGP4 initialization; these are included in the routed set.
    int failed_initialization_count = 0;
};
