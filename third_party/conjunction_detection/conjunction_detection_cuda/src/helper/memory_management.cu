
#include "conjunction_detection_cuda/memory_management.cuh"
#include <chrono>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <iostream>
#include <string>
#include <vector>
#include <exception>

SimpleCudaMemoryPool* MemoryInitAlloc(const unsigned long long maxSizeInMb) {
	cudaDeviceSetLimit(cudaLimitMallocHeapSize, 1 * 1024 * 1024); // Allow 1MB Heap

	auto memoryInfo = new SimpleCudaMemoryPool();
	
	size_t freeGpuMemory, totalGpuMemory;
	cudaMemGetInfo(&freeGpuMemory, &totalGpuMemory); // Get available global memory from GPU

	constexpr unsigned long long runtimeReserve = 512ull * 1024 * 1024;
	if (freeGpuMemory <= runtimeReserve)
		throw std::invalid_argument("Memory Management: Not enough gpu memory available!");
	freeGpuMemory -= runtimeReserve;

	if (maxSizeInMb > 0)
	{
		const unsigned long long maxSizeInBytes = maxSizeInMb * 1024 * 1024;
		if (maxSizeInBytes < freeGpuMemory)
			freeGpuMemory = maxSizeInBytes;		
	}

	const auto cudaStatus = cudaMalloc(reinterpret_cast<void**>(&memoryInfo->mainMemory), freeGpuMemory);
	if (cudaStatus != cudaSuccess) {
		cudaFree(memoryInfo->mainMemory);
		throw std::invalid_argument("Memory Management: Allocation of gpu memory failed!");
	}

	const unsigned long long offset = ((uintptr_t)(memoryInfo->start)) % 8;
	memoryInfo->mainMemorySize = freeGpuMemory - offset;
	memoryInfo->start = memoryInfo->mainMemory + offset;
	
	return memoryInfo;
}

char* MemoryAllocFromFront(SimpleCudaMemoryPool* memory, const unsigned long long size)
{
	const unsigned long long offset = size % 8;
	const unsigned long long totalSize = size + offset;
	
	if (memory->start + totalSize > memory->mainMemory + memory->mainMemorySize)
	{
		const auto available = memory->mainMemory + memory->mainMemorySize - memory->start;
		throw std::invalid_argument(
			"Memory Management: Requested " + std::to_string(totalSize) +
			" bytes with " + std::to_string(available) + " bytes available");
	}

	char* location = memory->start + offset;
	memory->start += totalSize;

#ifdef _DEBUG
	std::cout << "Memory Management: Alloc Bytes:" << totalSize << " Old Ptr:" << static_cast<void*>(location)
	<< " New Ptr: " << static_cast<void*>(memory->start) << std::endl;
#endif

	return location;
}

void MemoryReleaseFromBack(SimpleCudaMemoryPool* memory, const unsigned long long size)
{
	const unsigned long long offset = size % 8;
	const unsigned long long totalSize = size + offset;
		
#ifdef _DEBUG
	std::cout << "Memory Management: Free Bytes:" << size << " Old Ptr:" << static_cast<void*>(memory->start)
		<< " New Ptr: " << static_cast<void*>(memory->start - size) << std::endl;
#endif
	
	memory->start -= totalSize;
}

void MemoryReleaseAllFromBack(SimpleCudaMemoryPool* memory)
{
#ifdef _DEBUG
	std::cout << "Memory Management: Free all bytes: Old Ptr:" << static_cast<void*>(memory->start)
		<< " New Ptr: " << static_cast<void*>(memory->mainMemory) << std::endl;
#endif

	memory->start = memory->mainMemory;
}

void MemoryFree(SimpleCudaMemoryPool* memory)
{
	cudaFree(memory->mainMemory);
	memory->mainMemory = nullptr;
	memory->mainMemorySize = 0;
	memory->start = nullptr;
	delete memory;
}

void EnsureNoMemoryUsage(SimpleCudaMemoryPool* memory)
{
	if (memory->start != memory->mainMemory)
		throw std::invalid_argument("Memory object already used. May isn't released correctly or you try to call two functions with this object at the same time.");
}

long long GetFreeMemory(SimpleCudaMemoryPool* memory)
{
	const long long usedMemory = memory->start - memory->mainMemory;	
	return memory->mainMemorySize - usedMemory;
}
