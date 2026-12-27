#include "conjunction_detection_cuda/grid.cuh"


#include <cmath>
#include <conjunction_detection_cuda/propagator.cuh>
#include <ctime>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <device_launch_parameters.h>
#include <sm_35_atomic_functions.h>
#include <cuda_runtime.h>
#include "conjunction_detection_cuda/keplerian_coordinates.cuh"
#include "stdio.h"
#include <assert.h>

#define BIG_CONSTANT(x) (x##LLU)

__device__ GridBin* valueEmpty64Ptr = reinterpret_cast<GridBin*>(ValueEmpty64);

/// <summary>
/// 64 bit Murmur3 hash
/// https://github.com/PeterScott/murmur3/blob/master/murmur3.c
/// </summary>
/// <param name="valueToHash">Value which should be hashed</param>
/// <param name="hashTableCapacity">Max numbers of hashtable items</param>
/// <returns>Hash</returns>
__device__ unsigned int hash64(unsigned long long valueToHash, const unsigned int hashTableCapacity)
{
	// 64 bit Murmur3 hash
	valueToHash ^= valueToHash >> 33;
	valueToHash *= 0xff51afd7ed558ccdLLU;
	valueToHash ^= valueToHash >> 33;
	valueToHash *= 0xc4ceb9fe1a85ec53LLU;
	valueToHash ^= valueToHash >> 33;

	// Take subset
	return valueToHash % hashTableCapacity;
}

/// <summary>
/// Add to conjunction hashmap
/// </summary>
/// <param name="conjunctionHashtable">Hashtable</param>
/// <param name="hashtableSize">Max elements of hashtable</param>
/// <param name="sat1Id">Id of satellite 1</param>
/// <param name="sat2Id">Id of satellite 2</param>
/// <param name="absoluteSample">Absolute sample</param>
/// <param name="secondsPerSample">Seconds per sample</param>
/// <param name="totalSeconds">Total simulation seconds</param>
/// <returns></returns>
__device__ void AddToConjunctionHashtable(
	CollisionHashtableItem* conjunctionHashtable,
	const unsigned int hashtableSize,
	const unsigned int sat1Id,
	const unsigned int sat2Id,
	const unsigned int absoluteSample,
	const double secondsPerSample,
	const double totalSeconds
)
{
	// Ensure ordering of sat ids
	const unsigned int minSatId = min(sat1Id, sat2Id);
	const unsigned int maxSatId = max(sat1Id, sat2Id);

	// Prepare bit indicator when sats come close 
	const unsigned int secondsCoveredByASingleBit = ceil(totalSeconds / 64);	// Calculate seconds that are covert by a single bit
	const unsigned int currentSecond = absoluteSample * secondsPerSample; // Calculate current second based on the current sample
	const unsigned int currentSecondBit = currentSecond / secondsCoveredByASingleBit; // Calculate bit position

	// Clear bit at the right second
	unsigned long long timestepBits = 0xffffffffffffffff;
	timestepBits &= ~(1UL << currentSecondBit);

	// Prepare hashmap
	// 64 Bit
	// 64-39 Bit SatId 1 (25 Bit) (Max 30 Mio IDs)
	// 39-14 Bit SatId 2 (25 Bit) (Max 30 Mio IDs)	
	unsigned long long key =
		static_cast<unsigned long long>(minSatId) << 39 |
		static_cast<unsigned long long>(maxSatId) << 14;


	// Update hashmap
	unsigned int slot = hash64(key, hashtableSize);
	for (unsigned int i = 0; i < hashtableSize; i++)
	{
		unsigned long long prev = atomicCAS(&conjunctionHashtable[slot].Key, KeyEmpty64, key);

		// Check if already in table
		if (prev == key || prev == KeyEmpty64)
		{
			// Then we may have a smaller/larger sample. Therefore swap it
			atomicAnd(&conjunctionHashtable[slot].TimeBits, timestepBits);
			return;
		}

		slot = (slot + 1) % hashtableSize;	
	}

	// If not slot could be found print warning
	printf("PANIC: Conjunction Hashmap full! Result will be incomplete \n");
	assert(false);
}


/// <summary>
/// Store the cell coordinates in a long long (21 bits each axis)
/// </summary>
/// <param name="cellSize">Cell size</param>
/// <param name="spaceObject">Space object</param>
/// <returns>Cell coordinates</returns>
__device__ unsigned long long CartesianToCellLongLong(const unsigned int cellSize, const CartesianCoordinates& spaceObject)
{
	return (static_cast<unsigned long long>(spaceObject.X / cellSize) << XShift) |
		(static_cast<unsigned long long>(spaceObject.Y / cellSize) << YShift) |
		(static_cast<unsigned long long>(spaceObject.Z / cellSize) << ZShift);
}

/// <summary>
/// Convert keplerian coordinates to cartesian
/// </summary>
/// <param name="halfOfSpaceSize">Half of the space size</param>
/// <param name="spaceObject">Space object</param>
/// <param name="trueAnomaly">True anomaly</param>
/// <returns></returns>
__device__ CartesianCoordinates KeplerianToCartesian(const unsigned int halfOfSpaceSize, const SpaceObjectOrbitInformation& spaceObject, const double trueAnomaly)
{
	const double p = spaceObject.Sma * (1 - spaceObject.Ecc * spaceObject.Ecc); // Orbit parameter
	const double u = trueAnomaly + spaceObject.ArgP; // Argument of lat
	const double r = p / (1 + spaceObject.Ecc * cos(trueAnomaly));

	const double cosRaan = cos(spaceObject.Raan);
	const double cosU = cos(u);
	const double sinRaan = sin(spaceObject.Raan);
	const double sinU = sin(u);
	const double cosI = cos(spaceObject.Inc);
	const double cosITimesSinU = cosI * sinU;

	const float x = r * (cosRaan * cosU - sinRaan * cosITimesSinU) + halfOfSpaceSize;
	const float y = r * (sinRaan * cosU + cosRaan * cosITimesSinU) + halfOfSpaceSize;
	const float z = r * sin(spaceObject.Inc) * sinU + halfOfSpaceSize;

	return CartesianCoordinates(x, y, z);
}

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
	const float secondsPerPropagationSample
)
{
	const unsigned long long threadId =
		static_cast<unsigned long long>(blockIdx.x) *
		static_cast<unsigned long long>(blockDim.x) +
		static_cast<unsigned long long>(threadIdx.x);
	
	if (threadId >= threads)
		return;

	for (unsigned long long i = 0; i < samplesPerThread; i++)
	{

		const unsigned long long offset = (threadId + i * threads);
		const unsigned long long spaceObjectIdx = offset % numberOfSpaceObjects;
		const unsigned long long sampleIdx = offset / numberOfSpaceObjects;
		const unsigned long long absoluteSample = (globalTimeOffsetSample + sampleIdx);

		if (sampleIdx >= samplesPerSpaceObject || absoluteSample >= totalSamplesPerSpaceObject)
			break;




		// Get data used fore propagation
		const SpaceObjectOrbitInformation& keplerData = spaceObjects[spaceObjectIdx];
		auto solver = keplerSolver[spaceObjectIdx];

		// Propagate space object
		const double futureSecond = absoluteSample * secondsPerPropagationSample;
		const double meanAnomaly = MeanAnomalyFromTime(solver, futureSecond) + keplerData.ConstellationMeanAnomalyOffset;
		const double trueAnomaly = TrueAnomalyFromMeanAnomaly(solver, meanAnomaly);

		// Convert the keplerian coordinates to cartesian
		const CartesianCoordinates& cartesianCoordinates = KeplerianToCartesian(spaceSize.HalfOfSpaceSize, keplerData, trueAnomaly);
		// Encode the grid cell in a single value used as key 
		const unsigned long long key = CartesianToCellLongLong(spaceSize.CellSize, cartesianCoordinates);
				
		const unsigned long long hashtableOffset = sampleIdx * singleHashTableCapacity;
		GridHashtableItem* hashtable = globalHashtable + hashtableOffset;
		
		// Hash to get hashmap slot
		unsigned int slot = hash64(key, singleHashTableCapacity);

		// Get singly linked list element
		const unsigned long long binIdx =
			static_cast<long long>(numberOfSpaceObjects) *
			static_cast<long long>(sampleIdx) +
			static_cast<long long>(spaceObjectIdx);

		GridBin* value = &listValues[binIdx];
		value->Next = valueEmpty64Ptr;
		value->SpaceObjectId = spaceObjectIdx;
		value->BinKey = key;

		// Cast the singly linked list element pointer to long long in order to use atomic instructions
		unsigned long long spaceObjectPtr = reinterpret_cast<unsigned long long>(value);

		// Insert into hashtable
		while (true)
		{
			value->HashtableSlot = slot;
			unsigned long long prevDataPtr = atomicCAS(&hashtable[slot].GridBinPointer, KeyEmpty64, spaceObjectPtr);

			if (prevDataPtr == KeyEmpty64)
			{
				//value->RootHolder = true;
				break;
			}

			// Resolve ptr to check for same key. If so append spaceobject
			GridBin* prevPtr = reinterpret_cast<GridBin*>(prevDataPtr);
			if (prevPtr->BinKey == key)
			{
				prevDataPtr = atomicExch(&hashtable[slot].GridBinPointer, spaceObjectPtr);
				value->Next = reinterpret_cast<GridBin*>(prevDataPtr);
				break;
			}

			slot = (slot + 1) % singleHashTableCapacity;
		}

	}
}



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
	unsigned long long* counter)
{
	const unsigned long long threadId =
		static_cast<unsigned long long>(blockIdx.x) *
		static_cast<unsigned long long>(blockDim.x) +
		static_cast<unsigned long long>(threadIdx.x);
	
	if (threadId >= threads)
		return;

	//atomicAdd(counter, 1);



	for (unsigned long long i = 0; i < samplesPerThread; i++)
	{		
		// Restore informations from thread id
		const unsigned long long threadCubeId = threadId % 27;
		const unsigned long long offset = ((threadId / 27) + i * threads);
		const unsigned long long spaceObjectIdx = offset % numSpaceObjects;
		const unsigned long long sampleIdx = offset / numSpaceObjects;
		const unsigned long long absoluteSample = (globalTimeOffsetSample + sampleIdx);

		if (sampleIdx >= samplesPerSpaceObject || absoluteSample >= totalSamplesPerSpaceObject)
			break;


	
		
		const unsigned long long hashtableOffset = sampleIdx * singleGridHashTableCapacity;
		GridHashtableItem* hashtable = gridHashtable + hashtableOffset;

		const unsigned long long binOffset =
			static_cast<long long>(numSpaceObjects) *
			static_cast<long long>(sampleIdx)
			+ static_cast<long long>(spaceObjectIdx);

		const GridBin* threadBin = &spaceObjectBins[binOffset];
		// Ensure next pointer is empty. If this is the case we know that only one thread works on this cell
		if (threadBin->Next != valueEmpty64Ptr)
			continue;

		unsigned int slotForThread = threadBin->HashtableSlot;
		GridHashtableItem* slotValue = &hashtable[slotForThread];
		GridBin* initialSlotValue = reinterpret_cast<GridBin*>(slotValue->GridBinPointer);

		// Calculate neighbor cell that is processed by this thread
		const unsigned int cx = (initialSlotValue->BinKey & XMask) >> XShift;
		const unsigned int cy = (initialSlotValue->BinKey & YMask) >> YShift;
		const unsigned int cz = (initialSlotValue->BinKey & ZMask) >> ZShift;

		const int nx = (threadCubeId % 3) - 1 + cx;
		if (nx < 0 || nx > spaceSize.CubesPerAxis)
			continue;

		const int ny = ((threadCubeId / 3) % 3) - 1 + cy;
		if (ny < 0 || ny > spaceSize.CubesPerAxis)
			continue;

		const int nz = ((threadCubeId / 9) % 3) - 1 + cz;
		if (nz < 0 || nz > spaceSize.CubesPerAxis)
			continue;

		// Restore the cube key based on the neigbour cell
		const unsigned long long cubeKey =
			(static_cast<unsigned long long>(nx) << XShift) |
			(static_cast<unsigned long long>(ny) << YShift) |
			(static_cast<unsigned long long>(nz) << ZShift);

		// Find slot in hashmap for this cell
		slotForThread = hash64(cubeKey, singleGridHashTableCapacity);
		GridHashtableItem* hashtableBucketValue = &hashtable[slotForThread];

		GridBin* spaceObject1 = initialSlotValue;
		GridBin* spaceObject2 = nullptr;
		while (hashtableBucketValue->GridBinPointer != KeyEmpty64)
		{
			spaceObject2 = reinterpret_cast<GridBin*>(hashtableBucketValue->GridBinPointer);
			if (spaceObject2->BinKey == cubeKey)
				break;

			slotForThread = (slotForThread + 1) % singleGridHashTableCapacity;
			hashtableBucketValue = &hashtable[slotForThread];
		}

		// If cell is empty we have nothing to do
		if (hashtableBucketValue->GridBinPointer == KeyEmpty64)
			continue;

		// Otherwise we compare each element of the root cell with each element of its neighbour cell
		GridBin* spaceObject2Temp = spaceObject2;
		while (spaceObject1 != valueEmpty64Ptr)
		{
			while (spaceObject2 != valueEmpty64Ptr)
			{
				// The ordering of the id ensures that no tuple is processed twice because of its order i.e (Sat 1, Sat 2), (Sat 2, Sat 1)
				if (spaceObject1->SpaceObjectId <= spaceObject2->SpaceObjectId)
				{
					spaceObject2 = spaceObject2->Next;
					continue;
				}

				// Add pair to conjunction hashtable
				AddToConjunctionHashtable(
					collisionsHashtable,
					collisionsHashtableSize,
					spaceObject1->SpaceObjectId,
					spaceObject2->SpaceObjectId,
					absoluteSample,
					secondsPerSamples,
					totalSeconds);
							
				// Traverse singly linked list of space object 2
				spaceObject2 = spaceObject2->Next;
			}

			spaceObject2 = spaceObject2Temp;
			// Traverse singly linked list of space object 1
			spaceObject1 = spaceObject1->Next;
		}

	}


}
