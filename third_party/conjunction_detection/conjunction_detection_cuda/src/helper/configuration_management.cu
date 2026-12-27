
#include "conjunction_detection_cuda/memory_management.cuh"
#include <chrono>
#include <conjunction_detection_cuda/grid.cuh>
#include <conjunction_detection_cuda/propagator.cuh>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <iostream>
#include <vector>
#include <exception>


void CreateConfiguration(SimpleCudaMemoryPool* memory, int numberOfObjects, int secondsToPropagate)
{
	// Total free GPU global memory storage
	const unsigned long long freeGpuMemory = memory->mainMemorySize;

	// Fixed needed memory
	const unsigned long long rsHashTableSize = sizeof(GridHashtableItem) * numberOfObjects * 2;
	const unsigned long long rsSpaceObjectsSize = sizeof(SpaceObjectOrbitInformation) * numberOfObjects;
	const unsigned long long rsHashTableSpaceObjectsSize = sizeof(GridBin) * numberOfObjects;
	const unsigned long long rsKeplerSolverBaseSize = sizeof(ContourKeplerSolver) * numberOfObjects;

	// Fixed costs of memory
	const unsigned long long neededFixedMemory = rsSpaceObjectsSize + rsKeplerSolverBaseSize + rsHashTableSpaceObjectsSize + rsHashTableSize;
	const unsigned long long remainingMemoryAfterFixedMemory = freeGpuMemory - neededFixedMemory;

	// Calculate the seconds to pass a grid block
	double secondsPerGridBlock = 234.152 * pow((remainingMemoryAfterFixedMemory / (2 * sizeof(CollisionHashtableItem) * pow(numberOfObjects, 2))), (3 / 5));
	// Ensure seconds to pass a grid block is not to large at least 1 
	secondsPerGridBlock = min(max(secondsPerGridBlock, 1.0), 1.0);

	// Calculate the final hashtable size
	secondsPerGridBlock = 1;
	unsigned long long singleCollisionsHashtableItems = 2 * 0.0001122904381886116 * pow(numberOfObjects, 2) * pow(secondsPerGridBlock, 5.0 / 3.0);
	const unsigned long long rsCollisionsHashtableSize = sizeof(CollisionHashtableItem) * singleCollisionsHashtableItems;
		
	// Calculate grid cell size
	const double samplesPerSecond = 1.0 / secondsPerGridBlock;
	const double secondsPerSample = 1.0 / samplesPerSecond;
	const int broadGridCellSize = 0.5 * 15 * secondsPerSample;
		
	// Calculate the number of time steps that can be performed in parallel
	const unsigned long long parallelisationFactor =
		(freeGpuMemory - rsSpaceObjectsSize - rsCollisionsHashtableSize - rsKeplerSolverBaseSize) /
		(rsHashTableSpaceObjectsSize + rsHashTableSize);
	
	if (parallelisationFactor <= 0)
		throw std::invalid_argument("Fatal Error: Not enough gpu memory to process a single timestep. Buy more g-ram");

	std::cout << "Kepler data MB:" << rsSpaceObjectsSize / 1024.0 / 1024.0 << std::endl;
	std::cout << "Kepler solver MB:" << rsKeplerSolverBaseSize / 1024.0 / 1024.0 << std::endl;
	std::cout << "CD Hashset MB:" << rsCollisionsHashtableSize / 1024.0 / 1024.0 << std::endl;
	std::cout << "Grid Bins MB:" << rsHashTableSpaceObjectsSize * parallelisationFactor / 1024.0 / 1024.0 << std::endl;
	std::cout << "Grid Hashset MB:" << rsHashTableSize * parallelisationFactor / 1024.0 / 1024.0 << std::endl;
	
	// Calculates the 
	const unsigned long long totalPropagationSamplesPerSpaceObject = secondsToPropagate * samplesPerSecond;
	const unsigned long long neededComputationRounds = std::max(
		std::ceil(
			static_cast<float>(totalPropagationSamplesPerSpaceObject) / static_cast<float>(parallelisationFactor)),
		1.0f);
	
}
