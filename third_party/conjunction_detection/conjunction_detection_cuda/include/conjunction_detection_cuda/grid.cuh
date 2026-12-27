#ifndef CONJUNCTION_DETECTION_CUDA_GRID_CUH
#define CONJUNCTION_DETECTION_CUDA_GRID_CUH

#include <cuda_runtime.h>

#include "cartesian_coordinates.cuh"
#include "propagator.cuh"


struct SpaceObjectOrbitInformation;


__device__ unsigned int max(unsigned int a, unsigned int b);
__device__ unsigned int min(unsigned int a, unsigned int b);
__device__ unsigned long long atomicCAS(unsigned long long* a, unsigned long long b, unsigned long long c);
__device__ unsigned int atomicCAS(unsigned int* a, int b, int c);
__device__ unsigned long long atomicExch(unsigned long long* a, unsigned long long b);
__device__ unsigned long long atomicMin(unsigned long long* address, unsigned long long val);
__device__ unsigned long long int atomicAnd(unsigned long long int* address, unsigned long long int val);
//__device__ unsigned int atomicMax(unsigned int* address, unsigned int val);
__device__ int atomicAdd(int* address, int val);
__device__ unsigned long long atomicAdd(unsigned long long* address, unsigned long long val);

/// <summary>
/// 
/// </summary>
struct GridBin
{
	/// <summary>
	/// Hashtable key
	/// </summary>
	unsigned long long BinKey;

	/// <summary>
	/// Id of the space object
	/// </summary>
	unsigned int SpaceObjectId;

	/// <summary>
	/// Slot of the hashmap
	/// </summary>
	unsigned int HashtableSlot;

	/// <summary>
	/// Pointer to the next grid bin to represent a singly linked list
	/// </summary>
	GridBin* Next;
};

/// <summary>
/// Item of the grid hashmap
/// </summary>
struct GridHashtableItem
{
	/// <summary>
	/// Pointer cased to long long - pointing to a GridBin instance
	/// </summary>
	unsigned long long GridBinPointer;
};

/// <summary>
/// Item of the conjunction hashmap
/// </summary>
struct CollisionHashtableItem
{
	/// <summary>
	/// Hashmap key
	/// </summary>
	unsigned long long Key;

	/// <summary>
	/// Bits indicating the timespans when the sats are close
	/// </summary>
	unsigned long long TimeBits;
};

/// <summary>
/// Parameters to specify the size of the grid
/// </summary>
struct SpaceSizeParameter
{
	SpaceSizeParameter(const unsigned int cubeSize) {
		CellSize = cubeSize;
		auto SpaceSize = LargestPossibleSpace - (LargestPossibleSpace % CellSize);
		HalfOfSpaceSize = SpaceSize / 2;
		CubesPerAxis = SpaceSize / CellSize;
	}

	/// <summary>
	/// Size of a cell
	/// </summary>
	unsigned int CellSize;  //KM

	/// <summary>
	/// Total space
	/// </summary>
	const unsigned int LargestPossibleSpace = 2097151; // 2^21 -1

	/// <summary>
	/// Half size of the total space
	/// </summary>
	unsigned int HalfOfSpaceSize;  //KM

	/// <summary>
	/// Number of cells per axis
	/// </summary>
	unsigned int CubesPerAxis; 
};


// 64 Bit / 3 Directions = 21 Bits for each direction
// X 111111111111111111111 000000000000000000000 000000000000000000000
// Y 000000000000000000000 111111111111111111111 000000000000000000000
// Z 000000000000000000000 000000000000000000000 111111111111111111111
const unsigned int XShift = 21 * 2;
const unsigned int YShift = 21;
const unsigned int ZShift = 0;
const unsigned long long XMask = 0x7FFFFC0000000000;
const unsigned long long YMask = 0x3FFFFE00000;
const unsigned long long ZMask = 0x1FFFFF;

// Empty memory definitions
const unsigned int KeyEmpty32 = 0xffffffff;
const unsigned long long KeyEmpty64 = 0xffffffffffffffff;
const unsigned long long ValueEmpty64 = 0xffffffffffffffff;

__global__ void SortIntoGridKernel(
	GridHashtableItem* globalHashtable,
	const unsigned int singleHashTableCapacity,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numberOfSpaceObjects,
	const unsigned long long samplesPerSpaceObject,
	const unsigned int samplesPerThread,
	const unsigned long long threads,
	const ContourKeplerSolver* keplerSolver,
	GridBin* listValues,
	const unsigned int globalTimeOffsetSample,
	const unsigned int totalSamplesPerSpaceObject,
	const SpaceSizeParameter spaceSize,
	const float secondsPerPropagationSample);

CollisionHashtableItem* CreateCollisionHashtable(unsigned int hashTableCapacity);

__global__ void CollisionDetectionKernel(
	GridHashtableItem* gridHashtable,
	const unsigned long long  singleGridHashTableCapacity,
	const GridBin* spaceObjectBins,
	const unsigned long long  numSpaceObjects,
	const unsigned long long  samplesPerThread,
	const unsigned long long  samplesPerSpaceObject,
	const unsigned long long  threads,
	CollisionHashtableItem* collisionsHashtable,
	const unsigned long long  collisionsHashtableSize,
	const unsigned long long  globalTimeOffsetSample,
	const unsigned long long  totalSamplesPerSpaceObject,
	const SpaceObjectOrbitInformation* spaceObjects,
	const SpaceSizeParameter spaceSize,
	const double totalSeconds,
	const double secondsPerSamples,
	unsigned long long* counter);

#endif