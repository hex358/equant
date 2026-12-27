#ifndef CONJUNCTION_DETECTION_CUDA_COLLISION_DETECTION_CUH
#define CONJUNCTION_DETECTION_CUDA_COLLISION_DETECTION_CUH

#include "space_object_distance_pair.cuh"
#include "keplerian_coordinates.cuh"
#include <utility>
#include "memory_management.cuh"
#include <vector>
#include <string>
#include <tuple>

#define LOGLEVEL_ERROR 2
#define LOGLEVEL_INFO 1
#define LOGLEVEL_DEBUG 0

/// <summary>
/// Data for kernel parameter launches
/// </summary>
struct KernelLaunchParameters
{
	KernelLaunchParameters(
		const unsigned long long cudaBlocks,
		const unsigned long long cudaThreads,
		const unsigned long long usedThreads,
		const unsigned long long samplesPerThread)
		: CudaBlocks(cudaBlocks),
		CudaThreadsPerBlock(cudaThreads),
		UsedThreads(usedThreads),
		SamplesPerThread(samplesPerThread)
	{
	}

	/// <summary>
	/// Number of blocks
	/// </summary>
	const unsigned  long long CudaBlocks;

	/// <summary>
	/// Number of threads per block
	/// </summary>
	const unsigned  long long CudaThreadsPerBlock;

	/// <summary>
	/// Total number of realy used threads over all blocks
	/// </summary>
	const unsigned  long long UsedThreads;

	/// <summary>
	/// Number of samples per thread
	/// </summary>
	const unsigned  long long SamplesPerThread;
};

/// <summary>
/// Detect collisions
/// </summary>
/// <param name="mem">Cuda memory pool</param>
/// <param name="spaceObjects">Array of space objects</param>
/// <param name="numSpaceObjects">Number of elements in the array of space objects</param>
/// <param name="secondsToPropagate">Total seconds where the conjunction detection should start</param>
/// <param name="maxMissDistance">Screening threshold in km</param>
/// <returns>Pair. First: Array of conjunctions, second size of the array </returns>
std::pair<SpaceObjectConjunction*, int> DetectCollisions(
	SimpleCudaMemoryPool* mem,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numSpaceObjects,
	const unsigned int secondsToPropagate,
	const float maxMissDistance,
	const int logLevel = LOGLEVEL_INFO);

/// <summary>
/// Perform only propagation
/// </summary>
/// <param name="mem">Cuda memory pool</param>
/// <param name="spaceObjects">Array of space objects</param>
/// <param name="numSpaceObjects">Number of elements in the array of space objects</param>
/// <param name="secondsToPropagate">Total seconds where the conjunction detection should start</param>
/// <param name="samplesPerSecond">Number of samples per seconds</param>
/// <returns>Tuple. First: Array of true anomalies, second number of elements in array</returns>
std::tuple<double*, unsigned int, unsigned int> Propagate(
	SimpleCudaMemoryPool* mem,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numSpaceObjects,
	const unsigned int secondsToPropagate,
	const float samplesPerSecond);

std::tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>> DetectCollisionsWithTrace(
	SimpleCudaMemoryPool* mem,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numSpaceObjects,
	const unsigned int secondsToPropagate,
	const float maxMissDistance,
	const int logLevel);

/// <summary>
/// Analysis function to measure the growth of the conjunction hashtable
/// </summary>
/// <param name="mem">Cuda memory pool</param>
/// <param name="spaceObjects">Array of space objects</param>
/// <param name="numSpaceObjects">Number of elements in the array of space objects</param>
/// <param name="secondsToPropagate">Total seconds where the conjunction detection should start</param>
/// <param name="maxMissDistance">Screening threshold in km</param>
/// <param name="gridSeconds">Size of a grid cell in seconds</param>
/// <returns>Number of elements in conjunction hashmap</returns>
int InvestigateCollisionHashtableGrow(
	SimpleCudaMemoryPool* mem,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numSpaceObjects,
	const unsigned int secondsToPropagate,
	const unsigned int maxMissDistance,
	const unsigned int gridSeconds);

KernelLaunchParameters RefineKernelLaunchParameters(
	const unsigned long long blocks,
	const unsigned long long threads,
	const unsigned long long numSpaceObjects,
	const unsigned long long samplesPerSpaceObject);

std::vector<SpaceObjectConjunction> FilterRawConjunctions(std::pair<SpaceObjectConjunction*, int> rawCollisions);

#endif
