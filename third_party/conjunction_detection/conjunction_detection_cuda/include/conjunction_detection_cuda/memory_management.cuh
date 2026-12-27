#ifndef CONJUNCTION_DETECTION_CUDA_MEMORY_MANAGEMENT_CUH
#define CONJUNCTION_DETECTION_CUDA_MEMORY_MANAGEMENT_CUH

/// <summary>
/// Represents a simple stack based memory pool by allocating a big chunk in the beginning
/// </summary>
struct SimpleCudaMemoryPool {
	/// <summary>
	// Initial memory pointer
	/// </summary>
	char* mainMemory;

	/// <summary>
	// Memory size in bytes
	/// </summary>
	unsigned long long mainMemorySize;

	/// <summary>
	// Latest memory pointer where a new allocation will start
	/// </summary>
	char* start;	
};

/// <summary>
/// Initalize the simle memory pool
/// </summary>
/// <param name="maxSizeInMb">Max memory size in mb. Use -1 for all</param>
/// <returns>Memory object pointer</returns>
SimpleCudaMemoryPool* MemoryInitAlloc(const unsigned long long maxSizeInMb = 0);

/// <summary>
/// Allocate a new chunk of memory from the pool. 
/// Works like a stack.
/// </summary>
/// <param name="memory">Memory object pointer</param>
/// <param name="size">Allocation size in bytes</param>
/// <returns>Memory area start pointer</returns>
char* MemoryAllocFromFront(SimpleCudaMemoryPool* memory, const unsigned long long size);

/// <summary>
/// Release the memory back to the pool 
/// Works like a stack.
/// </summary>
/// <param name="memory">Memory object pointer</param>
/// <param name="size">Allocation size in bytes</param>
void MemoryReleaseFromBack(SimpleCudaMemoryPool* memory, const unsigned long long size);

/// <summary>
/// Release all memory back to the pool
/// </summary>
/// <param name="memory">Memory object pointer</param>
void MemoryReleaseAllFromBack(SimpleCudaMemoryPool* memory);

/// <summary>
/// Free the gpu memory and destory the memory pool object
/// </summary>
/// <param name="memory">Memory object pointer</param>
void MemoryFree(SimpleCudaMemoryPool* memory);

/// <summary>
/// Ensure no memory from the pool is used. Otherwise throw exception.
/// </summary>
/// <param name="memory">Memory object pointer</param>
void EnsureNoMemoryUsage(SimpleCudaMemoryPool* memory);

/// <summary>
/// Returns the free memory in bytes
/// </summary>
/// <param name="memory">Memory object pointer</param>
/// <returns></returns>
long long GetFreeMemory(SimpleCudaMemoryPool* memory);

#endif
