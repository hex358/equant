
#include "conjunction_detection_cuda/collision_detection.cuh"
#include <chrono>
#include <conjunction_detection_cuda/grid.cuh>
#include <conjunction_detection_cuda/keplerian_coordinates.cuh>
#include <conjunction_detection_cuda/memory_management.cuh>
#include <conjunction_detection_cuda/propagator.cuh>
#include <conjunction_detection_cuda/space_object_distance_pair.cuh>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "conjunction_detection_cuda/configuration_management.cuh"
#include "conjunction_detection_cuda/coplanar_conjunction.cuh"
#include "conjunction_detection_cuda/coplanar_pair_minima.cuh"
#include "conjunction_detection_cuda/filter.cuh"
#include "conjunction_detection_cuda/tca_search.cuh"


void ErrorPrint(std::string text)
{
	std::cout << "Error: " << text << std::endl;
}

void DebugPrint(const int logLevel, std::string text)
{
	if (logLevel > LOGLEVEL_DEBUG)
		return;

	std::cout << "Debug: " << text << std::endl;
}

void InfoPrint(const int logLevel, std::string text)
{
	if (logLevel > LOGLEVEL_INFO)
		return;

	std::cout << "Info: " << text << std::endl;
}


bool CheckForError(cudaError_t cudaStatus)
{
	if (cudaStatus == cudaSuccess)
		return true;

	const std::string errorMessage = cudaGetErrorString(cudaStatus);
	ErrorPrint("CUDA exception occourced: " + errorMessage);

	return false;
}

void PrintTime(std::string title, std::chrono::system_clock::time_point start)
{
	const auto end = std::chrono::system_clock::now();
	const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
	std::cout << title << " took: " << elapsed.count() << "ms" << std::endl;
}


KernelLaunchParameters RefineKernelLaunchParameters(
	const unsigned long long blocks,
	const unsigned long long threads,
	const unsigned long long numSpaceObjects,
	const unsigned long long samplesPerSpaceObject)
{
	const unsigned long long totalSamplesForAllSpaceObjects = numSpaceObjects * samplesPerSpaceObject;
	const unsigned long long maxBlocks = ceil(static_cast<double>(totalSamplesForAllSpaceObjects) / static_cast<double>(threads));

	const unsigned long long totalTempThreads = maxBlocks * threads;

	const unsigned long long samplesPerThread = std::max(
		ceil(totalSamplesForAllSpaceObjects / static_cast<double>(totalTempThreads)),
		1.0
	);

	const unsigned long long realUsedThreads = ceil(totalSamplesForAllSpaceObjects / static_cast<double>(samplesPerThread));
	const unsigned long long realUsedBlocks = ceil(realUsedThreads / static_cast<double>(threads));

	return KernelLaunchParameters(realUsedBlocks, threads, realUsedThreads, samplesPerThread);
}

int InvestigateCollisionHashtableGrow(
	SimpleCudaMemoryPool* mem,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numSpaceObjects,
	const unsigned int secondsToPropagate,
	const unsigned int maxMissDistance,
	const unsigned int gridSeconds)
{
	EnsureNoMemoryUsage(mem);


	//CreateConfiguration(mem, numSpaceObjects, secondsToPropagate);
	//return 0;
	// -- Settings --
	const unsigned int secondsToPropagatePerSpaceObject = secondsToPropagate;
	const int everyNSeconds = gridSeconds;  // Every 10 seconds
	const float samplesPerSecond = 1.0 / everyNSeconds;
	const float secondsPerSample = 1.0 / samplesPerSecond;
	const int broadGridCellSize = maxMissDistance + 0.5 * 15 * secondsPerSample;

	// -- Single round calculations --
	const unsigned long long singleGridHashtableSize = numSpaceObjects * 2;
	//unsigned int singleCollisionsHashtableSize = 2 * 0.001 * pow(numSpaceObjects, 2) * pow(everyNSeconds, 5.0 / 3.0); //CalculateOptimalHashTableCapacity(numSpaceObjects) * 200;

	const unsigned long long singleCollisionsHashtableSize = 1.2 * 1174768992ull;// std::max(2.32 * pow(10.0, -10) * pow(numSpaceObjects, 2) * pow(secondsPerSample, 4.0 / 3.0) * secondsToPropagate * pow(maxMissDistance, 7.0 / 4.0), 5648108.0);

	const unsigned long long rsCollisionsHashtableSize = sizeof(CollisionHashtableItem) * singleCollisionsHashtableSize;
	const unsigned long long rsGridTimestepHashTableSize = sizeof(GridHashtableItem) * singleGridHashtableSize;
	const unsigned long long rsSpaceObjectsSize = sizeof(SpaceObjectOrbitInformation) * numSpaceObjects;
	const unsigned long long rsHashTableSpaceObjectsSize = sizeof(GridBin) * numSpaceObjects;
	const unsigned long long rsKeplerSolverBase = sizeof(ContourKeplerSolver) * numSpaceObjects;

	std::cout << "CollisionHashtableItem MB:" << rsCollisionsHashtableSize / 1024.0 / 1024.0 << std::endl;
	std::cout << "GridHashtableItem MB:" << rsGridTimestepHashTableSize / 1024.0 / 1024.0 << std::endl;
	std::cout << "SpaceObjectOrbitInformation MB:" << rsSpaceObjectsSize / 1024.0 / 1024.0 << std::endl;
	std::cout << "GridBin MB:" << rsHashTableSpaceObjectsSize / 1024.0 / 1024.0 << std::endl;
	std::cout << "KeplerSolverBase MB:" << rsKeplerSolverBase / 1024.0 / 1024.0 << std::endl;

	if (rsCollisionsHashtableSize > static_cast<long long>(mem->mainMemorySize))
		return -1; //  throw std::invalid_argument("Fatal Error: Not enough gpu memory to process a single timestep. Buy more g-ram");

	// ParallelisationFactor = Samples that can be calculated in one pass
	const unsigned long long parallelisationFactor =
		(mem->mainMemorySize - rsSpaceObjectsSize - rsCollisionsHashtableSize - rsKeplerSolverBase) /
		(rsHashTableSpaceObjectsSize + rsGridTimestepHashTableSize);

	if (parallelisationFactor <= 0)
		return -1; //throw std::invalid_argument("Fatal Error: Not enough gpu memory to process a single timestep. Buy more g-ram");

	// Calculates the
	const unsigned long long totalPropagationSamplesPerSpaceObject = secondsToPropagatePerSpaceObject * samplesPerSecond;
	const unsigned long long neededComputationRounds = std::max(
		std::ceil(
			static_cast<float>(totalPropagationSamplesPerSpaceObject) / static_cast<float>(parallelisationFactor)),
		1.0f);

	// Allocation of cuda device data
	unsigned long long* devCounter = reinterpret_cast<unsigned long long*>(MemoryAllocFromFront(
		mem, sizeof(unsigned long long)));

	SpaceObjectOrbitInformation* devSpaceObjects = reinterpret_cast<SpaceObjectOrbitInformation*>(MemoryAllocFromFront(
		mem, numSpaceObjects * sizeof(SpaceObjectOrbitInformation)));
	ContourKeplerSolver* devKeplerSolvers = reinterpret_cast<ContourKeplerSolver*>(MemoryAllocFromFront(
		mem, numSpaceObjects * sizeof(ContourKeplerSolver)));
	CollisionHashtableItem* devCollisionHashtable = reinterpret_cast<CollisionHashtableItem*>(MemoryAllocFromFront(
		mem, sizeof(CollisionHashtableItem) * singleCollisionsHashtableSize));
	GridBin* devBinValues = reinterpret_cast<GridBin*>(MemoryAllocFromFront(
		mem, parallelisationFactor * numSpaceObjects * sizeof(GridBin)));
	GridHashtableItem* devGridHashtable = reinterpret_cast<GridHashtableItem*>(MemoryAllocFromFront(
		mem, singleGridHashtableSize * parallelisationFactor * sizeof(GridHashtableItem)));

	cudaMemset(devCollisionHashtable, 0xff, sizeof(CollisionHashtableItem) * singleCollisionsHashtableSize);
	cudaMemset(devGridHashtable, 0xff, singleGridHashtableSize * parallelisationFactor * sizeof(GridHashtableItem));

	// Copy space objects to gpu
	auto cudaStatus = cudaMemcpy(devSpaceObjects, spaceObjects, numSpaceObjects * sizeof(SpaceObjectOrbitInformation),
		cudaMemcpyHostToDevice);
	if (!CheckForError(cudaStatus))
	{
		MemoryReleaseAllFromBack(mem);
		return -1;
	}

	//	PrintTime("Allocation", start);

	// Solver
	int keplerSolversMinBlockSize;
	int keplerSolversThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(
		&keplerSolversMinBlockSize,
		&keplerSolversThreadBlockSize,
		CreateKeplerSolverBasesKernel,
		0,
		0);

	keplerSolversMinBlockSize = std::ceil(static_cast<float>(numSpaceObjects) / keplerSolversThreadBlockSize);

	CreateKeplerSolverBasesKernel << < keplerSolversMinBlockSize, keplerSolversThreadBlockSize >> > (
		devSpaceObjects,
		numSpaceObjects,
		devKeplerSolvers);

	if (!CheckForError(cudaDeviceSynchronize()))
	{
		MemoryReleaseAllFromBack(mem);
		return -1;
	}

	const unsigned long long samplesPerSpaceObject = ceil(static_cast<double>(totalPropagationSamplesPerSpaceObject) / static_cast<double>(neededComputationRounds));

	// -- Sort to bins --
	int gridInsertMinBlockSize;
	int gridInsertThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(&gridInsertMinBlockSize, &gridInsertThreadBlockSize, SortIntoGridKernel, 0, 0);
	auto gridInsertStats = RefineKernelLaunchParameters(gridInsertMinBlockSize, gridInsertThreadBlockSize, numSpaceObjects, samplesPerSpaceObject);

	// -- Collision detection --
	int gridCollisionDetectionMinBlockSize;
	int gridCollisionDetectionThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(&gridCollisionDetectionMinBlockSize, &gridCollisionDetectionThreadBlockSize,
		CollisionDetectionKernel, 0, 0);
	auto gridCollisionDetectionStats = RefineKernelLaunchParameters(gridCollisionDetectionMinBlockSize,
		gridCollisionDetectionThreadBlockSize, numSpaceObjects,
		samplesPerSpaceObject * 27);


	std::cout << "Parallelisation factor: " << parallelisationFactor << std::endl;
	auto start = std::chrono::system_clock::now();

	std::unordered_set<unsigned long long> ids;


	// Begin calculations
	const SpaceSizeParameter ssp(broadGridCellSize);
	for (int i = 0; i < neededComputationRounds; i++)
	{
		const unsigned int globalTimeOffsetSample = i * samplesPerSpaceObject;
		std::cout << "Process chunk: " << i + 1 << "/" << neededComputationRounds << std::endl;


		SortIntoGridKernel << <gridInsertStats.CudaBlocks, gridInsertStats.CudaThreadsPerBlock >> > (
			devGridHashtable,
			singleGridHashtableSize,
			devSpaceObjects,
			numSpaceObjects,
			samplesPerSpaceObject,
			gridInsertStats.SamplesPerThread,
			gridInsertStats.UsedThreads,
			devKeplerSolvers,
			devBinValues,
			globalTimeOffsetSample,
			totalPropagationSamplesPerSpaceObject,
			ssp,
			secondsPerSample
			);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			MemoryReleaseAllFromBack(mem);
			return -1;
		}

		CollisionDetectionKernel << <gridCollisionDetectionStats.CudaBlocks, gridCollisionDetectionStats.CudaThreadsPerBlock >>
		> (
			devGridHashtable,
			singleGridHashtableSize,
			devBinValues,
			numSpaceObjects,
			gridCollisionDetectionStats.SamplesPerThread,
			samplesPerSpaceObject,
			gridCollisionDetectionStats.UsedThreads,
			devCollisionHashtable,
			singleCollisionsHashtableSize,
			globalTimeOffsetSample,
			totalPropagationSamplesPerSpaceObject,
			devSpaceObjects,
			ssp,
			secondsToPropagate,
			secondsPerSample,
			devCounter
		);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			MemoryReleaseAllFromBack(mem);
			return -1;
		}


		cudaMemset(devGridHashtable, 0xff, sizeof(GridHashtableItem) * singleGridHashtableSize * parallelisationFactor);
	}

	unsigned long long* counterPtr = reinterpret_cast<unsigned long long*>(malloc(sizeof(unsigned long long) ));
	cudaMemcpy(counterPtr, devCounter, sizeof(unsigned long long),	cudaMemcpyDeviceToHost);
	unsigned long long val = *counterPtr;
	std::cout << val << std::endl;

	CollisionHashtableItem* gridCollisions = reinterpret_cast<CollisionHashtableItem*>(malloc(
	        sizeof(CollisionHashtableItem) * singleCollisionsHashtableSize));
	cudaMemcpy(gridCollisions, devCollisionHashtable, sizeof(CollisionHashtableItem) * singleCollisionsHashtableSize,
	           cudaMemcpyDeviceToHost);

	unsigned long long numberOfItemsInCollisionHashtable = 0;
	for (unsigned long long i = 0; i < singleCollisionsHashtableSize; i++)
	{
	    if (gridCollisions[i].Key == KeyEmpty64)
	    {
	        continue;
	    }

		/*const unsigned int SatId2 = (gridCollisions[i].Key & 0x7FFFFFC000) >> 14;
		const unsigned int SatId1 = gridCollisions[i].Key >> (25 + 14);

		std::cout << SatId1 << " " << SatId2 << std::endl;*/

	    numberOfItemsInCollisionHashtable += 1;
	}

	MemoryReleaseAllFromBack(mem);
	free(gridCollisions);

	return numberOfItemsInCollisionHashtable;
}

std::tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>> DetectCollisionsWithTrace(
	SimpleCudaMemoryPool* mem,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numSpaceObjects,
	const unsigned int secondsToPropagate,
	const float maxMissDistance,
	const int logLevel)
{
	auto totalTimeStart = std::chrono::system_clock::now();
	EnsureNoMemoryUsage(mem);

	InfoPrint(logLevel, "Process " + std::to_string(numSpaceObjects) + " satellites");
	std::vector<std::pair<std::string, unsigned long long>> trace;
	trace.reserve(100);

	trace.push_back(std::make_pair("Number of Satellites", numSpaceObjects));
	trace.push_back(std::make_pair("Seconds to Propagate", secondsToPropagate));
	trace.push_back(std::make_pair("Threshold (KM)", maxMissDistance));

	// -- Single round calculations --
	const unsigned int singleGridHashtableSize = numSpaceObjects * 2;
	const long long rsGridTimestepHashTableSize = sizeof(GridHashtableItem) * singleGridHashtableSize;
	const long long rsSpaceObjectsSize = sizeof(SpaceObjectOrbitInformation) * numSpaceObjects;
	const long long rsHashTableSpaceObjectsSize = sizeof(GridBin) * numSpaceObjects;
	const long long rsKeplerSolverBase = sizeof(ContourKeplerSolver) * numSpaceObjects;

	float everyNSeconds = 10;  // Every 10 seconds
	float samplesPerSecond = 1.0 / everyNSeconds;
	float secondsPerSample = 1.0 / samplesPerSecond;
	int broadGridCellSize = maxMissDistance + 0.5 * 15 * secondsPerSample;

	unsigned long long numGridHashtableConjunctions = 0;
	unsigned long long rsCollisionsHashtableSize = 0;
	long long parallelisationFactor = 0;

	for (int i = 9; i > 0; i--)
	{
		everyNSeconds = i;  // Every 10 seconds
		secondsPerSample = everyNSeconds;
		samplesPerSecond = 1.0 / everyNSeconds;
		broadGridCellSize = maxMissDistance + 0.5 * 15 * secondsPerSample;

		numGridHashtableConjunctions = 4 *  std::max(100000.0,  2.14e-9 * pow(numSpaceObjects, 2) * pow(secondsPerSample, 5.0/3.0) * std::max(secondsToPropagate, 2*60*60u) * std::max(maxMissDistance, 2.0f));

		rsCollisionsHashtableSize = sizeof(CollisionHashtableItem) * numGridHashtableConjunctions;
		if (rsCollisionsHashtableSize > static_cast<long long>(mem->mainMemorySize) ||
			rsSpaceObjectsSize + rsCollisionsHashtableSize + rsKeplerSolverBase > static_cast<long long>(mem->mainMemorySize))
			continue;

		// ParallelisationFactor = Samples that can be calculated in one pass
		parallelisationFactor =
			(static_cast<long long>(mem->mainMemorySize) - rsSpaceObjectsSize - rsCollisionsHashtableSize - rsKeplerSolverBase) /
			(rsHashTableSpaceObjectsSize + rsGridTimestepHashTableSize);

		if (parallelisationFactor >= 512)
			break;

		InfoPrint(logLevel, "The conjunction hashmap will take to much space. Therefore the cell size is reduced to " + std::to_string(broadGridCellSize) + "km");
	}

	trace.push_back(std::make_pair("Conjunction Hashtable (B)", rsCollisionsHashtableSize));
	trace.push_back(std::make_pair("Satellites (B)", rsSpaceObjectsSize));
	trace.push_back(std::make_pair("Kepler Solver Base (B)", rsKeplerSolverBase));
	trace.push_back(std::make_pair("Grid Hashtable (B)", rsGridTimestepHashTableSize));
	trace.push_back(std::make_pair("Grid Items (B)", rsHashTableSpaceObjectsSize));

	if (parallelisationFactor <= 0)
		throw std::invalid_argument("Fatal Error: Not enough gpu memory to process a single timestep. Buy more g-ram");

	trace.push_back(std::make_pair("Samples per Second", samplesPerSecond));
	trace.push_back(std::make_pair("Seconds per Sample", secondsPerSample));
	trace.push_back(std::make_pair("Parallelisation Factor", parallelisationFactor));

	// Calculates the
	const long long totalPropagationSamplesPerSpaceObject = secondsToPropagate * samplesPerSecond;
	const long long neededComputationRounds = std::max(
		std::ceil(
			static_cast<float>(totalPropagationSamplesPerSpaceObject) / static_cast<float>(parallelisationFactor)),
		1.0f);

	if (neededComputationRounds > 1)
	{
		InfoPrint(logLevel, "To many spacecrafts to process in a single computation round");
		InfoPrint(logLevel, "Performing multiple computation rounds");
	}

	// Allocation of cuda device data
	SpaceObjectOrbitInformation* devSpaceObjects = reinterpret_cast<SpaceObjectOrbitInformation*>(MemoryAllocFromFront(
		mem, numSpaceObjects * sizeof(SpaceObjectOrbitInformation)));
	ContourKeplerSolver* devKeplerSolvers = reinterpret_cast<ContourKeplerSolver*>(MemoryAllocFromFront(
		mem, numSpaceObjects * sizeof(ContourKeplerSolver)));
	CollisionHashtableItem* devCollisionHashtable = reinterpret_cast<CollisionHashtableItem*>(MemoryAllocFromFront(
		mem, sizeof(CollisionHashtableItem) * numGridHashtableConjunctions));
	GridBin* devBinValues = reinterpret_cast<GridBin*>(MemoryAllocFromFront(
		mem, parallelisationFactor * numSpaceObjects * sizeof(GridBin)));
	GridHashtableItem* devGridHashtable = reinterpret_cast<GridHashtableItem*>(MemoryAllocFromFront(
		mem, singleGridHashtableSize * parallelisationFactor * sizeof(GridHashtableItem)));

	cudaMemset(devCollisionHashtable, 0xff, sizeof(CollisionHashtableItem) * numGridHashtableConjunctions);
	cudaMemset(devGridHashtable, 0xff, singleGridHashtableSize * parallelisationFactor * sizeof(GridHashtableItem));

	// Copy space objects to gpu
	auto start = std::chrono::system_clock::now();
	auto cudaStatus = cudaMemcpy(devSpaceObjects, spaceObjects, numSpaceObjects * sizeof(SpaceObjectOrbitInformation),
		cudaMemcpyHostToDevice);
	if (!CheckForError(cudaStatus))
	{
		MemoryReleaseAllFromBack(mem);
		return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
	}

	trace.push_back(std::make_pair(
		"Copy satellites to device (ms)",
		std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
	);

	//	PrintTime("Allocation", start);

	start = std::chrono::system_clock::now();
	// Solver
	int keplerSolversMinBlockSize;
	int keplerSolversThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(
		&keplerSolversMinBlockSize,
		&keplerSolversThreadBlockSize,
		CreateKeplerSolverBasesKernel,
		0,
		0);

	keplerSolversMinBlockSize = std::ceil(static_cast<float>(numSpaceObjects) / keplerSolversThreadBlockSize);

	CreateKeplerSolverBasesKernel << < keplerSolversMinBlockSize, keplerSolversThreadBlockSize >> > (
		devSpaceObjects,
		numSpaceObjects,
		devKeplerSolvers);

	if (!CheckForError(cudaDeviceSynchronize()))
	{
		ErrorPrint("Kepler solver could not be created");
		MemoryReleaseAllFromBack(mem);
		return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});

	}

	trace.push_back(std::make_pair(
		"Create kepler solver base (ms)",
		std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
	);

	const unsigned long long samplesPerSpaceObject = ceil(static_cast<double>(totalPropagationSamplesPerSpaceObject) / static_cast<double>(neededComputationRounds));

	// -- Sort to bins --
	int gridInsertMinBlockSize;
	int gridInsertThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(&gridInsertMinBlockSize, &gridInsertThreadBlockSize, SortIntoGridKernel, 0, 0);
	auto gridInsertStats = RefineKernelLaunchParameters(gridInsertMinBlockSize, gridInsertThreadBlockSize, numSpaceObjects,
		samplesPerSpaceObject);

	// -- Collision detection --
	int gridCollisionDetectionMinBlockSize;
	int gridCollisionDetectionThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(&gridCollisionDetectionMinBlockSize, &gridCollisionDetectionThreadBlockSize,
		CollisionDetectionKernel, 0, 0);
	auto gridCollisionDetectionStats = RefineKernelLaunchParameters(gridCollisionDetectionMinBlockSize,
		gridCollisionDetectionThreadBlockSize, numSpaceObjects,
		samplesPerSpaceObject * 27);


	InfoPrint(logLevel, "Parallelisation factor: " + std::to_string(parallelisationFactor));


	// Begin calculations
	DebugPrint(logLevel, "Begin grid computation rounds");
	const SpaceSizeParameter ssp(broadGridCellSize);
	trace.push_back(std::make_pair("Computation rounds", neededComputationRounds));
	trace.push_back(std::make_pair("Grid cell size (KM)", broadGridCellSize));

	for (int i = 0; i < neededComputationRounds; i++)
	{
		const unsigned int globalTimeOffsetSample = i * samplesPerSpaceObject;
		DebugPrint(logLevel, "Process chunk: " + std::to_string(i + 1) + "/" + std::to_string(neededComputationRounds));

		start = std::chrono::system_clock::now();
		DebugPrint(logLevel, "Invoke sort into grid kernel");
		SortIntoGridKernel << <gridInsertStats.CudaBlocks, gridInsertStats.CudaThreadsPerBlock >> > (
			devGridHashtable,
			singleGridHashtableSize,
			devSpaceObjects,
			numSpaceObjects,
			samplesPerSpaceObject,
			gridInsertStats.SamplesPerThread,
			gridInsertStats.UsedThreads,
			devKeplerSolvers,
			devBinValues,
			globalTimeOffsetSample,
			totalPropagationSamplesPerSpaceObject,
			ssp,
			secondsPerSample
			);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Could not sort data into grid in round " + std::to_string(i));
			MemoryReleaseAllFromBack(mem);
			return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
		}

		trace.push_back(std::make_pair(
			"Sort into grid kernel (ms) " + std::to_string(i),
			std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
		);

		start = std::chrono::system_clock::now();
		DebugPrint(logLevel, "Invoke collision detection kernel");
		CollisionDetectionKernel << <gridCollisionDetectionStats.CudaBlocks, gridCollisionDetectionStats.CudaThreadsPerBlock >>
		> (
			devGridHashtable,
			singleGridHashtableSize,
			devBinValues,
			numSpaceObjects,
			gridCollisionDetectionStats.SamplesPerThread,
			samplesPerSpaceObject,
			gridCollisionDetectionStats.UsedThreads,
			devCollisionHashtable,
			numGridHashtableConjunctions,
			globalTimeOffsetSample,
			totalPropagationSamplesPerSpaceObject,
			devSpaceObjects,
			ssp,
			secondsToPropagate,
			secondsPerSample,nullptr);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Could not perform conjunction detection in grid " + std::to_string(i));
			MemoryReleaseAllFromBack(mem);
			return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
		}

		cudaMemset(devGridHashtable, 0xff, sizeof(GridHashtableItem) * singleGridHashtableSize * parallelisationFactor);

		trace.push_back(std::make_pair(
			"Collision detection in grid kernel (ms) " + std::to_string(i),
			std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
		);
	}


	MemoryReleaseFromBack(mem, singleGridHashtableSize * parallelisationFactor * sizeof(GridHashtableItem));
	MemoryReleaseFromBack(mem, parallelisationFactor * numSpaceObjects * sizeof(GridBin));


	// -- Narrow phase detection --

	// Allocate counter of coplanar, non-coplanar pairs
	unsigned long long* devNumberOfCoplanarConjunctions = reinterpret_cast<unsigned long long*>(MemoryAllocFromFront(mem, sizeof(unsigned long long)));
	cudaMemset(devNumberOfCoplanarConjunctions, 0, sizeof(unsigned long long));
	unsigned long long* devNumberOfNonCoplanarConjunctions = reinterpret_cast<unsigned long long*>(MemoryAllocFromFront(mem, sizeof(unsigned long long)));
	cudaMemset(devNumberOfNonCoplanarConjunctions, 0, sizeof(unsigned long long));
	unsigned long long* devResultOffset = reinterpret_cast<unsigned long long*>(MemoryAllocFromFront(mem, sizeof(unsigned long long)));
	cudaMemset(devResultOffset, 0, sizeof(unsigned long long));

	// Allocate conjunctions time ranges
	const unsigned long long conjunctionTimeRanges = (static_cast<double>(GetFreeMemory(mem)) / 3.0) / sizeof(ConjunctionTimeRange);

	// Allocate non coplanar conjunction space
	unsigned long long maxNumConjunctionTimeRangesNonCoplanar = conjunctionTimeRanges * 0.7;
	unsigned long long devConjunctionTimeRangesNonCoplanarSize = maxNumConjunctionTimeRangesNonCoplanar * sizeof(ConjunctionTimeRange);
	ConjunctionTimeRange* devConjunctionTimeRangesNonCoplanar = reinterpret_cast<ConjunctionTimeRange*>(MemoryAllocFromFront(mem, devConjunctionTimeRangesNonCoplanarSize));

	cudaStatus = cudaMemset(devConjunctionTimeRangesNonCoplanar, 0xff, devConjunctionTimeRangesNonCoplanarSize);
	if (cudaStatus != cudaSuccess)
	{
		ErrorPrint("Memset the non coplanar array to empty failed");
		return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
	}

	// Allocate  coplanar conjunction space
	unsigned long long maxNumConjunctionTimeRangesCoplanar = conjunctionTimeRanges - maxNumConjunctionTimeRangesNonCoplanar;
	unsigned long long devConjunctionTimeRangesCoplanarSize = maxNumConjunctionTimeRangesCoplanar * sizeof(ConjunctionTimeRange);
	ConjunctionTimeRange* devConjunctionTimeRangesCoplanar = reinterpret_cast<ConjunctionTimeRange*>(MemoryAllocFromFront(mem, devConjunctionTimeRangesCoplanarSize));

	cudaStatus = cudaMemset(devConjunctionTimeRangesCoplanar, 0xff, devConjunctionTimeRangesCoplanarSize);
	if (cudaStatus != cudaSuccess)
	{
		ErrorPrint("Memset the coplanar array to empty failed");
		MemoryReleaseAllFromBack(mem);
		return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
	}

	start = std::chrono::system_clock::now();
	// Execute non coplanar / coplanar filter
	int coplanarNonCoplanarMinBlockSize;
	int coplanarNonCoplanarThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(
		&coplanarNonCoplanarMinBlockSize,
		&coplanarNonCoplanarThreadBlockSize,
		CoplanarNonCoplanarFilterKernel,
		0,
		0);

	// Based on the grid conjunctions launch n blocks

	DebugPrint(logLevel, "Invoke coplanar/non-coplanar filter kernel");
	int coplanarNonCoplanarBlockSize = ceil(static_cast<float>(numGridHashtableConjunctions) / coplanarNonCoplanarThreadBlockSize);
	CoplanarNonCoplanarFilterKernel << <coplanarNonCoplanarBlockSize, coplanarNonCoplanarThreadBlockSize >> > (
		devCollisionHashtable,
		numGridHashtableConjunctions,
		devSpaceObjects,
		secondsToPropagate,
		maxMissDistance,
		devConjunctionTimeRangesCoplanar,
		maxNumConjunctionTimeRangesCoplanar,
		devNumberOfCoplanarConjunctions,
		devConjunctionTimeRangesNonCoplanar,
		maxNumConjunctionTimeRangesNonCoplanar,
		devNumberOfNonCoplanarConjunctions
		);

	if (!CheckForError(cudaDeviceSynchronize()))
	{
		ErrorPrint("Coplanar/NonCoplanar filter failed");
		MemoryReleaseAllFromBack(mem);
		return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
	}

	trace.push_back(std::make_pair(
		"Coplanar/NonCoplanar filter kernel (ms)",
		std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
	);

	// Recieve number of coplanar conjunctions
	unsigned long long* coplanarConjunctionsCountPtr = static_cast<unsigned long long*>(malloc(sizeof(unsigned long long)));
	cudaMemcpy(coplanarConjunctionsCountPtr, devNumberOfCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
	unsigned  long long coplanarConjunctionsCount = *coplanarConjunctionsCountPtr;

	unsigned long long* ncoplanarConjunctionsCountPtr = static_cast<unsigned long long*>(malloc(sizeof(unsigned long long)));
	cudaMemcpy(ncoplanarConjunctionsCountPtr, devNumberOfNonCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
	unsigned long long ncoplanarConjunctionsCount = *ncoplanarConjunctionsCountPtr;
	if (coplanarConjunctionsCount > maxNumConjunctionTimeRangesCoplanar ||
		ncoplanarConjunctionsCount + coplanarConjunctionsCount > maxNumConjunctionTimeRangesNonCoplanar)
	{
		MemoryReleaseFromBack(mem, devConjunctionTimeRangesCoplanarSize);
		MemoryReleaseFromBack(mem, devConjunctionTimeRangesNonCoplanarSize);

		maxNumConjunctionTimeRangesNonCoplanar = ncoplanarConjunctionsCount + coplanarConjunctionsCount;
		devConjunctionTimeRangesNonCoplanarSize = maxNumConjunctionTimeRangesNonCoplanar * sizeof(ConjunctionTimeRange);
		devConjunctionTimeRangesNonCoplanar = reinterpret_cast<ConjunctionTimeRange*>(MemoryAllocFromFront(mem, devConjunctionTimeRangesNonCoplanarSize));
		cudaMemset(devConjunctionTimeRangesNonCoplanar, 0xff, devConjunctionTimeRangesNonCoplanarSize);

		maxNumConjunctionTimeRangesCoplanar = coplanarConjunctionsCount;
		devConjunctionTimeRangesCoplanarSize = maxNumConjunctionTimeRangesCoplanar * sizeof(ConjunctionTimeRange);
		devConjunctionTimeRangesCoplanar = reinterpret_cast<ConjunctionTimeRange*>(MemoryAllocFromFront(mem, devConjunctionTimeRangesCoplanarSize));
		cudaMemset(devConjunctionTimeRangesCoplanar, 0xff, devConjunctionTimeRangesCoplanarSize);

		cudaMemset(devNumberOfCoplanarConjunctions, 0, sizeof(unsigned long long));
		cudaMemset(devNumberOfNonCoplanarConjunctions, 0, sizeof(unsigned long long));
		CoplanarNonCoplanarFilterKernel << <coplanarNonCoplanarBlockSize, coplanarNonCoplanarThreadBlockSize >> > (
			devCollisionHashtable,
			numGridHashtableConjunctions,
			devSpaceObjects,
			secondsToPropagate,
			maxMissDistance,
			devConjunctionTimeRangesCoplanar,
			maxNumConjunctionTimeRangesCoplanar,
			devNumberOfCoplanarConjunctions,
			devConjunctionTimeRangesNonCoplanar,
			maxNumConjunctionTimeRangesNonCoplanar,
			devNumberOfNonCoplanarConjunctions);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Coplanar/NonCoplanar filter retry failed");
			MemoryReleaseAllFromBack(mem);
			return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
		}

		cudaMemcpy(coplanarConjunctionsCountPtr, devNumberOfCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
		cudaMemcpy(ncoplanarConjunctionsCountPtr, devNumberOfNonCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
		coplanarConjunctionsCount = *coplanarConjunctionsCountPtr;
		ncoplanarConjunctionsCount = *ncoplanarConjunctionsCountPtr;
		if (coplanarConjunctionsCount > maxNumConjunctionTimeRangesCoplanar ||
			ncoplanarConjunctionsCount + coplanarConjunctionsCount > maxNumConjunctionTimeRangesNonCoplanar)
		{
			ErrorPrint("Conjunction time-range capacity exceeded");
			MemoryReleaseAllFromBack(mem);
			return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
		}
	}

	trace.push_back(std::make_pair("Conjunction Result non coplanar (B)", devConjunctionTimeRangesNonCoplanarSize));
	trace.push_back(std::make_pair("Conjunction Result coplanar (B)", devConjunctionTimeRangesCoplanarSize));

	trace.push_back(std::make_pair("Coplanar", coplanarConjunctionsCount));
	trace.push_back(std::make_pair("Non Coplanar", ncoplanarConjunctionsCount));


	// Preprocess coplanar conjunctions
	if (coplanarConjunctionsCount > 0)
	{
		start = std::chrono::system_clock::now();

		// Find minimum of coplanar orbits by sampling
		const unsigned long long numMaxCoplanarMinimaPairs = 2 * coplanarConjunctionsCount;
		const unsigned long long devCoplanarMinimaPairsSize = numMaxCoplanarMinimaPairs * sizeof(CoplanarMinimaPair);
		CoplanarMinimaPair* devCoplanarMinimaPairsHashset = reinterpret_cast<CoplanarMinimaPair*>(MemoryAllocFromFront(mem, devCoplanarMinimaPairsSize));
		cudaMemset(devCoplanarMinimaPairsHashset, 0xff, devCoplanarMinimaPairsSize);

		int coplanarMinimumKernelMinBlockSize;
		int coplanarMinimumKernelThreadBlockSize;
		cudaOccupancyMaxPotentialBlockSize(
			&coplanarMinimumKernelMinBlockSize,
			&coplanarMinimumKernelThreadBlockSize,
			CoplanarMinimumKernel,
			0,
			0);

		DebugPrint(logLevel, "Invoke coplanar minimum kernel");
		int coplanarMinimumKernelBlockSize = ceil(static_cast<float>(2 * coplanarConjunctionsCount) / coplanarMinimumKernelThreadBlockSize);
		CoplanarMinimumKernel << <coplanarMinimumKernelBlockSize, coplanarMinimumKernelThreadBlockSize >> > (
			devSpaceObjects,
			devKeplerSolvers,
			devConjunctionTimeRangesCoplanar,
			coplanarConjunctionsCount,
			devCoplanarMinimaPairsHashset,
			numMaxCoplanarMinimaPairs,
			maxMissDistance
			);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Coplanar minimum kernel failed");
			MemoryReleaseAllFromBack(mem);
			return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
		}

		trace.push_back(std::make_pair(
			"Coplanar minimum kernel (ms)",
			std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
		);

		start = std::chrono::system_clock::now();

		// Transfer the minimum results into a format such that the tca can be determined
		int coplanarTransferMinBlockSize;
		int coplanarTransferThreadBlockSize;
		cudaOccupancyMaxPotentialBlockSize(
			&coplanarTransferMinBlockSize,
			&coplanarTransferThreadBlockSize,
			CoplanarTransferKernel,
			0,
			0);

		DebugPrint(logLevel, "Invoke coplanar transfer kernel");
		int coplanarTransferBlockSize = ceil(static_cast<float>(numMaxCoplanarMinimaPairs) / coplanarTransferThreadBlockSize);
		CoplanarTransferKernel << <coplanarTransferBlockSize, coplanarTransferThreadBlockSize >> > (
			devCoplanarMinimaPairsHashset,
			numMaxCoplanarMinimaPairs,
			devConjunctionTimeRangesNonCoplanar,
			devNumberOfNonCoplanarConjunctions
			);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Coplanar transfer kernel failed");
			MemoryReleaseAllFromBack(mem);
			return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
		}

		// Free coplanar minimum hashset memory
		MemoryReleaseFromBack(mem, devCoplanarMinimaPairsSize);

		trace.push_back(std::make_pair(
			"Coplanar transfer kernel (ms)",
			std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
		);
	}
	else
	{
		trace.push_back(std::make_pair("Coplanar minimum kernel (ms)", 0));
		trace.push_back(std::make_pair("Coplanar transfer kernel (ms)", 0));
	}

	// Release coplanar memory since its combined with non coplanar values
	MemoryReleaseFromBack(mem, devConjunctionTimeRangesCoplanarSize);

	// Get total number of conjunctions
	unsigned long long* conjunctionsCountPtr = static_cast<unsigned long long*>(malloc(sizeof(unsigned long long)));
	cudaMemcpy(conjunctionsCountPtr, devNumberOfNonCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
	unsigned long long conjunctionsCount = *conjunctionsCountPtr;



	// Allocate memory for final results
	const unsigned long long devSpaceObjectDistancePairsSize = conjunctionsCount * sizeof(SpaceObjectConjunction);
	SpaceObjectConjunction* devSpaceObjectDistancePairs = reinterpret_cast<SpaceObjectConjunction*>(MemoryAllocFromFront(
		mem, devSpaceObjectDistancePairsSize));

	cudaStatus = cudaMemset(devSpaceObjectDistancePairs, 0xff, devSpaceObjectDistancePairsSize);
	if (cudaStatus != cudaSuccess)
	{
		ErrorPrint("Memset conjunction result failed");
		MemoryReleaseAllFromBack(mem);
		return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
	}

	// Find tca of non coplanar and coplanar
	int findTcaMinBlockSize;
	int findTcaThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(
		&findTcaMinBlockSize,
		&findTcaThreadBlockSize,
		FindTcaKernel,
		0,
		0);

	start = std::chrono::system_clock::now();
	DebugPrint(logLevel, "Invoke find tca transfer kernel");
	int findTcaBlockSize = ceil(static_cast<float>(conjunctionsCount) / findTcaThreadBlockSize);
	FindTcaKernel << <findTcaBlockSize, findTcaThreadBlockSize >> > (
		devConjunctionTimeRangesNonCoplanar,
		conjunctionsCount,
		secondsToPropagate,
		devSpaceObjects,
		devKeplerSolvers,
		maxMissDistance,
		devSpaceObjectDistancePairs,
		devResultOffset
		);

	if (!CheckForError(cudaDeviceSynchronize()))
	{
		ErrorPrint("TCA kernel failed");
		MemoryReleaseAllFromBack(mem);
		return std::make_tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(nullptr, -1, {});
	}

	trace.push_back(std::make_pair(
		"Find tca kernel (ms)",
		std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
	);


	unsigned long long* resultOffsetPtr = static_cast<unsigned long long*>(malloc(sizeof(unsigned long long)));
	cudaMemcpy(resultOffsetPtr, devResultOffset, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
	unsigned long long resultOffset = *resultOffsetPtr;

	start = std::chrono::system_clock::now();
	// Copy results back to system ram
	SpaceObjectConjunction* tcaResult = static_cast<SpaceObjectConjunction*>(malloc(resultOffset * sizeof(SpaceObjectConjunction)));
	cudaMemcpy(tcaResult, devSpaceObjectDistancePairs, resultOffset * sizeof(SpaceObjectConjunction), cudaMemcpyDeviceToHost);

	trace.push_back(std::make_pair(
		"Copy results to CPU (ms)",
		std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - start).count())
	);


	MemoryReleaseAllFromBack(mem);
	free(resultOffsetPtr);
	free(coplanarConjunctionsCountPtr);
	free(conjunctionsCountPtr);

	// Ensure gpu memory is released correctly
	EnsureNoMemoryUsage(mem);

	DebugPrint(logLevel, "Done");

	trace.push_back(std::make_pair(
		"Total time (ms)",
		std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - totalTimeStart).count())
	);

	trace.push_back(std::make_pair("Result size", resultOffset));

	return std::tuple<SpaceObjectConjunction*, int, std::vector<std::pair<std::string, unsigned long long>>>(
		tcaResult, resultOffset, trace);
}

std::pair<SpaceObjectConjunction*, int> DetectCollisions(
	SimpleCudaMemoryPool* mem,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numSpaceObjects,
	const unsigned int secondsToPropagate,
	const float maxMissDistance,
	const int logLevel)
{
	InfoPrint(logLevel, "Process " + std::to_string(numSpaceObjects) + " satellites");
	EnsureNoMemoryUsage(mem);

	// -- Single round calculations --
	const unsigned int singleGridHashtableSize = numSpaceObjects * 2;
	const long long rsGridTimestepHashTableSize = sizeof(GridHashtableItem) * singleGridHashtableSize;
	const long long rsSpaceObjectsSize = sizeof(SpaceObjectOrbitInformation) * numSpaceObjects;
	const long long rsHashTableSpaceObjectsSize = sizeof(GridBin) * numSpaceObjects;
	const long long rsKeplerSolverBase = sizeof(ContourKeplerSolver) * numSpaceObjects;

	int everyNSeconds = 10;  // Every 10 seconds
	float samplesPerSecond = 1.0 / everyNSeconds;
	float secondsPerSample = 1.0 / samplesPerSecond;
	int broadGridCellSize = maxMissDistance + 0.5 * 15 * secondsPerSample;

	unsigned long long numGridHashtableConjunctions = 0;
	long long parallelisationFactor = 0;
	unsigned long long rsCollisionsHashtableSize = 0;

	for (int i = 15; i > 0; i--)
	{
		everyNSeconds = i;  // Every 10 seconds
		secondsPerSample = everyNSeconds;
		samplesPerSecond = 1.0 / everyNSeconds;
		broadGridCellSize = maxMissDistance + 0.5 * 15 * secondsPerSample;

		numGridHashtableConjunctions = 4 * std::max(100000.0, 2.14e-9 * pow(numSpaceObjects, 2) * pow(secondsPerSample, 5.0 / 3.0) * secondsToPropagate * maxMissDistance);

		rsCollisionsHashtableSize = sizeof(CollisionHashtableItem) * numGridHashtableConjunctions;
		if (rsCollisionsHashtableSize > static_cast<long long>(mem->mainMemorySize) ||
			rsSpaceObjectsSize + rsCollisionsHashtableSize + rsKeplerSolverBase > static_cast<long long>(mem->mainMemorySize))
			continue;

		// ParallelisationFactor = Samples that can be calculated in one pass
		parallelisationFactor =
			(static_cast<long long>(mem->mainMemorySize) - rsSpaceObjectsSize - rsCollisionsHashtableSize - rsKeplerSolverBase) /
			(rsHashTableSpaceObjectsSize + rsGridTimestepHashTableSize);

		if (parallelisationFactor >= 512)
			break;

		InfoPrint(logLevel, "The conjunction hashmap will take to much space. Therefore the cell size is reduced to " + std::to_string(broadGridCellSize) + "km");
	}

	if (parallelisationFactor <= 0)
		throw std::invalid_argument("Fatal Error: Not enough gpu memory to process a single timestep. Buy more g-ram");


	// Calculates the
	const long long totalPropagationSamplesPerSpaceObject = secondsToPropagate * samplesPerSecond;
	const long long neededComputationRounds = std::max(
		std::ceil(
			static_cast<float>(totalPropagationSamplesPerSpaceObject) / static_cast<float>(parallelisationFactor)),
		1.0f);

	if (neededComputationRounds > 1)
	{
		InfoPrint(logLevel, "To many spacecrafts to process in a single computation round");
		InfoPrint(logLevel, "Performing multiple computation rounds");
	}

	// Allocation of cuda device data
	SpaceObjectOrbitInformation* devSpaceObjects = reinterpret_cast<SpaceObjectOrbitInformation*>(MemoryAllocFromFront(
		mem, numSpaceObjects * sizeof(SpaceObjectOrbitInformation)));
	ContourKeplerSolver* devKeplerSolvers = reinterpret_cast<ContourKeplerSolver*>(MemoryAllocFromFront(
		mem, numSpaceObjects * sizeof(ContourKeplerSolver)));
	CollisionHashtableItem* devCollisionHashtable = reinterpret_cast<CollisionHashtableItem*>(MemoryAllocFromFront(
		mem, sizeof(CollisionHashtableItem) * numGridHashtableConjunctions));
	GridBin* devBinValues = reinterpret_cast<GridBin*>(MemoryAllocFromFront(
		mem, parallelisationFactor * numSpaceObjects * sizeof(GridBin)));
	GridHashtableItem* devGridHashtable = reinterpret_cast<GridHashtableItem*>(MemoryAllocFromFront(
		mem, singleGridHashtableSize * parallelisationFactor * sizeof(GridHashtableItem)));

	cudaMemset(devCollisionHashtable, 0xff, sizeof(CollisionHashtableItem) * numGridHashtableConjunctions);
	cudaMemset(devGridHashtable, 0xff, singleGridHashtableSize * parallelisationFactor * sizeof(GridHashtableItem));

	// Copy space objects to gpu
	auto cudaStatus = cudaMemcpy(devSpaceObjects, spaceObjects, numSpaceObjects * sizeof(SpaceObjectOrbitInformation),
		cudaMemcpyHostToDevice);
	if (!CheckForError(cudaStatus))
	{
		MemoryReleaseAllFromBack(mem);
		return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
	}

	//	PrintTime("Allocation", start);

	// Solver
	int keplerSolversMinBlockSize;
	int keplerSolversThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(
		&keplerSolversMinBlockSize,
		&keplerSolversThreadBlockSize,
		CreateKeplerSolverBasesKernel,
		0,
		0);

	keplerSolversMinBlockSize = std::ceil(static_cast<float>(numSpaceObjects) / keplerSolversThreadBlockSize);

	CreateKeplerSolverBasesKernel << < keplerSolversMinBlockSize, keplerSolversThreadBlockSize >> > (
		devSpaceObjects,
		numSpaceObjects,
		devKeplerSolvers);

	if (!CheckForError(cudaDeviceSynchronize()))
	{
		ErrorPrint("Kepler solver could not be created");
		MemoryReleaseAllFromBack(mem);
		return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
	}

	const unsigned long long samplesPerSpaceObject = ceil(static_cast<double>(totalPropagationSamplesPerSpaceObject) / static_cast<double>(neededComputationRounds));

	// -- Sort to bins --
	int gridInsertMinBlockSize;
	int gridInsertThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(&gridInsertMinBlockSize, &gridInsertThreadBlockSize, SortIntoGridKernel, 0, 0);
	auto gridInsertStats = RefineKernelLaunchParameters(gridInsertMinBlockSize, gridInsertThreadBlockSize, numSpaceObjects,
		samplesPerSpaceObject);

	// -- Collision detection --
	int gridCollisionDetectionMinBlockSize;
	int gridCollisionDetectionThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(&gridCollisionDetectionMinBlockSize, &gridCollisionDetectionThreadBlockSize,
		CollisionDetectionKernel, 0, 0);
	auto gridCollisionDetectionStats = RefineKernelLaunchParameters(gridCollisionDetectionMinBlockSize,
		gridCollisionDetectionThreadBlockSize, numSpaceObjects,
		samplesPerSpaceObject * 27);


	InfoPrint(logLevel, "Parallelisation factor: " + std::to_string(parallelisationFactor));
	auto start = std::chrono::system_clock::now();

	// Begin calculations
	DebugPrint(logLevel, "Begin grid computation rounds");
	const SpaceSizeParameter ssp(broadGridCellSize);
	for (int i = 0; i < neededComputationRounds; i++)
	{
		const unsigned int globalTimeOffsetSample = i * samplesPerSpaceObject;
		DebugPrint(logLevel, "Process chunk: " + std::to_string(i + 1) + "/" + std::to_string(neededComputationRounds));

		DebugPrint(logLevel, "Invoke sort into grid kernel");
		SortIntoGridKernel << <gridInsertStats.CudaBlocks, gridInsertStats.CudaThreadsPerBlock >> > (
			devGridHashtable,
			singleGridHashtableSize,
			devSpaceObjects,
			numSpaceObjects,
			samplesPerSpaceObject,
			gridInsertStats.SamplesPerThread,
			gridInsertStats.UsedThreads,
			devKeplerSolvers,
			devBinValues,
			globalTimeOffsetSample,
			totalPropagationSamplesPerSpaceObject,
			ssp,
			secondsPerSample
			);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Could not sort data into grid in round " + std::to_string(i));
			MemoryReleaseAllFromBack(mem);
			return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
		}

		DebugPrint(logLevel, "Invoke collision detection kernel");
		CollisionDetectionKernel << <gridCollisionDetectionStats.CudaBlocks, gridCollisionDetectionStats.CudaThreadsPerBlock >>
		> (
			devGridHashtable,
			singleGridHashtableSize,
			devBinValues,
			numSpaceObjects,
			gridCollisionDetectionStats.SamplesPerThread,
			samplesPerSpaceObject,
			gridCollisionDetectionStats.UsedThreads,
			devCollisionHashtable,
			numGridHashtableConjunctions,
			globalTimeOffsetSample,
			totalPropagationSamplesPerSpaceObject,
			devSpaceObjects,
			ssp,
			secondsToPropagate,
			secondsPerSample, nullptr);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Could not perform conjunction detection in grid " + std::to_string(i));
			MemoryReleaseAllFromBack(mem);
			return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
		}

		cudaMemset(devGridHashtable, 0xff, sizeof(GridHashtableItem) * singleGridHashtableSize * parallelisationFactor);
	}


	MemoryReleaseFromBack(mem, singleGridHashtableSize * parallelisationFactor * sizeof(GridHashtableItem));
	MemoryReleaseFromBack(mem, parallelisationFactor * numSpaceObjects * sizeof(GridBin));


	// -- Narrow phase detection --

	// Allocate counter of coplanar, non-coplanar pairs
	unsigned long long* devNumberOfCoplanarConjunctions = reinterpret_cast<unsigned long long*>(MemoryAllocFromFront(mem, sizeof(unsigned long long)));
	cudaMemset(devNumberOfCoplanarConjunctions, 0, sizeof(unsigned long long));
	unsigned long long* devNumberOfNonCoplanarConjunctions = reinterpret_cast<unsigned long long*>(MemoryAllocFromFront(mem, sizeof(unsigned long long)));
	cudaMemset(devNumberOfNonCoplanarConjunctions, 0, sizeof(unsigned long long));
	unsigned long long* devResultOffset = reinterpret_cast<unsigned long long*>(MemoryAllocFromFront(mem, sizeof(unsigned long long)));
	cudaMemset(devResultOffset, 0, sizeof(unsigned long long));
	
	// Allocate conjunctions time ranges
	const unsigned long long conjunctionTimeRanges = (static_cast<double>(GetFreeMemory(mem)) / 3.0) / sizeof(ConjunctionTimeRange);

	// Allocate non coplanar conjunction space
	unsigned long long maxNumConjunctionTimeRangesNonCoplanar = conjunctionTimeRanges * 0.7;
	unsigned long long devConjunctionTimeRangesNonCoplanarSize = maxNumConjunctionTimeRangesNonCoplanar * sizeof(ConjunctionTimeRange);
	ConjunctionTimeRange* devConjunctionTimeRangesNonCoplanar = reinterpret_cast<ConjunctionTimeRange*>(MemoryAllocFromFront(mem, devConjunctionTimeRangesNonCoplanarSize));

	cudaStatus = cudaMemset(devConjunctionTimeRangesNonCoplanar, 0xff, devConjunctionTimeRangesNonCoplanarSize);
	if (cudaStatus != cudaSuccess)
	{
		ErrorPrint("Memset the non coplanar array to empty failed");
		return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
	}

	// Allocate  coplanar conjunction space
	unsigned long long maxNumConjunctionTimeRangesCoplanar = conjunctionTimeRanges - maxNumConjunctionTimeRangesNonCoplanar;
	unsigned long long devConjunctionTimeRangesCoplanarSize = maxNumConjunctionTimeRangesCoplanar * sizeof(ConjunctionTimeRange);
	ConjunctionTimeRange* devConjunctionTimeRangesCoplanar = reinterpret_cast<ConjunctionTimeRange*>(MemoryAllocFromFront(mem, devConjunctionTimeRangesCoplanarSize));

	cudaStatus = cudaMemset(devConjunctionTimeRangesCoplanar, 0xff, devConjunctionTimeRangesCoplanarSize);
	if (cudaStatus != cudaSuccess)
	{
		ErrorPrint("Memset the coplanar array to empty failed");
		MemoryReleaseAllFromBack(mem);
		return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
	}

	// Execute non coplanar / coplanar filter
	int coplanarNonCoplanarMinBlockSize;
	int coplanarNonCoplanarThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(
		&coplanarNonCoplanarMinBlockSize,
		&coplanarNonCoplanarThreadBlockSize,
		CoplanarNonCoplanarFilterKernel,
		0,
		0);

	// Based on the grid conjunctions launch n blocks

	DebugPrint(logLevel, "Invoke coplanar/non-coplanar filter kernel");
	int coplanarNonCoplanarBlockSize = ceil(static_cast<float>(numGridHashtableConjunctions) / coplanarNonCoplanarThreadBlockSize);
	CoplanarNonCoplanarFilterKernel << <coplanarNonCoplanarBlockSize, coplanarNonCoplanarThreadBlockSize >> > (
		devCollisionHashtable,
		numGridHashtableConjunctions,
		devSpaceObjects,
		secondsToPropagate,
		maxMissDistance,
		devConjunctionTimeRangesCoplanar,
		maxNumConjunctionTimeRangesCoplanar,
		devNumberOfCoplanarConjunctions,
		devConjunctionTimeRangesNonCoplanar,
		maxNumConjunctionTimeRangesNonCoplanar,
		devNumberOfNonCoplanarConjunctions
		);

	if (!CheckForError(cudaDeviceSynchronize()))
	{
		ErrorPrint("Coplanar/NonCoplanar filter failed");
		MemoryReleaseAllFromBack(mem);
		return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
	}

	// Recieve number of coplanar conjunctions
	unsigned long long* coplanarConjunctionsCountPtr = static_cast<unsigned long long*>(malloc(sizeof(unsigned long long)));
	cudaMemcpy(coplanarConjunctionsCountPtr, devNumberOfCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
	unsigned long long coplanarConjunctionsCount = *coplanarConjunctionsCountPtr;
	unsigned long long* ncoplanarConjunctionsCountPtr = static_cast<unsigned long long*>(malloc(sizeof(unsigned long long)));
	cudaMemcpy(ncoplanarConjunctionsCountPtr, devNumberOfNonCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
	unsigned long long ncoplanarConjunctionsCount = *ncoplanarConjunctionsCountPtr;
	if (coplanarConjunctionsCount > maxNumConjunctionTimeRangesCoplanar ||
		ncoplanarConjunctionsCount + coplanarConjunctionsCount > maxNumConjunctionTimeRangesNonCoplanar)
	{
		MemoryReleaseFromBack(mem, devConjunctionTimeRangesCoplanarSize);
		MemoryReleaseFromBack(mem, devConjunctionTimeRangesNonCoplanarSize);

		maxNumConjunctionTimeRangesNonCoplanar = ncoplanarConjunctionsCount + coplanarConjunctionsCount;
		devConjunctionTimeRangesNonCoplanarSize = maxNumConjunctionTimeRangesNonCoplanar * sizeof(ConjunctionTimeRange);
		devConjunctionTimeRangesNonCoplanar = reinterpret_cast<ConjunctionTimeRange*>(MemoryAllocFromFront(mem, devConjunctionTimeRangesNonCoplanarSize));
		cudaMemset(devConjunctionTimeRangesNonCoplanar, 0xff, devConjunctionTimeRangesNonCoplanarSize);

		maxNumConjunctionTimeRangesCoplanar = coplanarConjunctionsCount;
		devConjunctionTimeRangesCoplanarSize = maxNumConjunctionTimeRangesCoplanar * sizeof(ConjunctionTimeRange);
		devConjunctionTimeRangesCoplanar = reinterpret_cast<ConjunctionTimeRange*>(MemoryAllocFromFront(mem, devConjunctionTimeRangesCoplanarSize));
		cudaMemset(devConjunctionTimeRangesCoplanar, 0xff, devConjunctionTimeRangesCoplanarSize);

		cudaMemset(devNumberOfCoplanarConjunctions, 0, sizeof(unsigned long long));
		cudaMemset(devNumberOfNonCoplanarConjunctions, 0, sizeof(unsigned long long));
		CoplanarNonCoplanarFilterKernel << <coplanarNonCoplanarBlockSize, coplanarNonCoplanarThreadBlockSize >> > (
			devCollisionHashtable,
			numGridHashtableConjunctions,
			devSpaceObjects,
			secondsToPropagate,
			maxMissDistance,
			devConjunctionTimeRangesCoplanar,
			maxNumConjunctionTimeRangesCoplanar,
			devNumberOfCoplanarConjunctions,
			devConjunctionTimeRangesNonCoplanar,
			maxNumConjunctionTimeRangesNonCoplanar,
			devNumberOfNonCoplanarConjunctions);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Coplanar/NonCoplanar filter retry failed");
			MemoryReleaseAllFromBack(mem);
			return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
		}

		cudaMemcpy(coplanarConjunctionsCountPtr, devNumberOfCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
		cudaMemcpy(ncoplanarConjunctionsCountPtr, devNumberOfNonCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
		coplanarConjunctionsCount = *coplanarConjunctionsCountPtr;
		ncoplanarConjunctionsCount = *ncoplanarConjunctionsCountPtr;
		if (coplanarConjunctionsCount > maxNumConjunctionTimeRangesCoplanar ||
			ncoplanarConjunctionsCount + coplanarConjunctionsCount > maxNumConjunctionTimeRangesNonCoplanar)
		{
			ErrorPrint("Conjunction time-range capacity exceeded");
			MemoryReleaseAllFromBack(mem);
			return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
		}
	}

	// Preprocess coplanar conjunctions
	if (coplanarConjunctionsCount > 0)
	{
		// Find minimum of coplanar orbits by sampling
		const unsigned long long numMaxCoplanarMinimaPairs = 2 * coplanarConjunctionsCount;
		const unsigned long long devCoplanarMinimaPairsSize = numMaxCoplanarMinimaPairs * sizeof(CoplanarMinimaPair);
		CoplanarMinimaPair* devCoplanarMinimaPairsHashset = reinterpret_cast<CoplanarMinimaPair*>(MemoryAllocFromFront(mem, devCoplanarMinimaPairsSize));
		cudaMemset(devCoplanarMinimaPairsHashset, 0xff, devCoplanarMinimaPairsSize);

		int coplanarMinimumKernelMinBlockSize;
		int coplanarMinimumKernelThreadBlockSize;
		cudaOccupancyMaxPotentialBlockSize(
			&coplanarMinimumKernelMinBlockSize,
			&coplanarMinimumKernelThreadBlockSize,
			CoplanarMinimumKernel,
			0,
			0);

		DebugPrint(logLevel, "Invoke coplanar minimum kernel");
		int coplanarMinimumKernelBlockSize = ceil(static_cast<float>(2 * coplanarConjunctionsCount) / coplanarMinimumKernelThreadBlockSize);
		CoplanarMinimumKernel << <coplanarMinimumKernelBlockSize, coplanarMinimumKernelThreadBlockSize >> > (
			devSpaceObjects,
			devKeplerSolvers,
			devConjunctionTimeRangesCoplanar,
			coplanarConjunctionsCount,
			devCoplanarMinimaPairsHashset,
			numMaxCoplanarMinimaPairs,
			maxMissDistance
			);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Coplanar minimum kernel failed");
			MemoryReleaseAllFromBack(mem);
			return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
		}

		// Transfer the minimum results into a format such that the tca can be determined
		int coplanarTransferMinBlockSize;
		int coplanarTransferThreadBlockSize;
		cudaOccupancyMaxPotentialBlockSize(
			&coplanarTransferMinBlockSize,
			&coplanarTransferThreadBlockSize,
			CoplanarTransferKernel,
			0,
			0);

		DebugPrint(logLevel, "Invoke coplanar transfer kernel");
		int coplanarTransferBlockSize = ceil(static_cast<float>(numMaxCoplanarMinimaPairs) / coplanarTransferThreadBlockSize);
		CoplanarTransferKernel << <coplanarTransferBlockSize, coplanarTransferThreadBlockSize >> > (
			devCoplanarMinimaPairsHashset,
			numMaxCoplanarMinimaPairs,
			devConjunctionTimeRangesNonCoplanar,
			devNumberOfNonCoplanarConjunctions
			);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			ErrorPrint("Coplanar transfer kernel failed");
			MemoryReleaseAllFromBack(mem);
			return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
		}

		// Free coplanar minimum hashset memory
		MemoryReleaseFromBack(mem, devCoplanarMinimaPairsSize);
	}

	// Release coplanar memory since its combined with non coplanar values
	MemoryReleaseFromBack(mem, devConjunctionTimeRangesCoplanarSize);

	// Get total number of conjunctions
	unsigned long long* conjunctionsCountPtr = static_cast<unsigned long long*>(malloc(sizeof(unsigned long long)));
	cudaMemcpy(conjunctionsCountPtr, devNumberOfNonCoplanarConjunctions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
	unsigned long long conjunctionsCount = *conjunctionsCountPtr;

	// Allocate memory for final results
	const unsigned long long devSpaceObjectDistancePairsSize = conjunctionsCount * sizeof(SpaceObjectConjunction);
	SpaceObjectConjunction* devSpaceObjectDistancePairs = reinterpret_cast<SpaceObjectConjunction*>(MemoryAllocFromFront(
		mem, devSpaceObjectDistancePairsSize));

	cudaStatus = cudaMemset(devSpaceObjectDistancePairs, 0xff, devSpaceObjectDistancePairsSize);
	if (cudaStatus != cudaSuccess)
	{
		ErrorPrint("Memset conjunction result failed");
		MemoryReleaseAllFromBack(mem);
		return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
	}

	// Find tca of non coplanar and coplanar
	int findTcaMinBlockSize;
	int findTcaThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(
		&findTcaMinBlockSize,
		&findTcaThreadBlockSize,
		FindTcaKernel,
		0,
		0);

	DebugPrint(logLevel, "Invoke find tca transfer kernel");
	int findTcaBlockSize = ceil(static_cast<float>(conjunctionsCount) / findTcaThreadBlockSize);
	FindTcaKernel << <findTcaBlockSize, findTcaThreadBlockSize >> > (
		devConjunctionTimeRangesNonCoplanar,
		conjunctionsCount,
		secondsToPropagate,
		devSpaceObjects,
		devKeplerSolvers,
		maxMissDistance,
		devSpaceObjectDistancePairs,
		devResultOffset
		);

	if (!CheckForError(cudaDeviceSynchronize()))
	{
		ErrorPrint("TCA kernel failed");
		MemoryReleaseAllFromBack(mem);
		return std::make_pair<SpaceObjectConjunction*, int>(nullptr, -1);
	}

	// Copy results back to system ram
	unsigned long long* resultOffsetPtr = static_cast<unsigned long long*>(malloc(sizeof(unsigned long long)));
	cudaMemcpy(resultOffsetPtr, devResultOffset, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
	unsigned long long resultOffset = *resultOffsetPtr;

	SpaceObjectConjunction* tcaResult = static_cast<SpaceObjectConjunction*>(malloc(resultOffset * sizeof(SpaceObjectConjunction)));
	cudaMemcpy(tcaResult, devSpaceObjectDistancePairs, resultOffset * sizeof(SpaceObjectConjunction), cudaMemcpyDeviceToHost);

	// Clean up
	MemoryReleaseAllFromBack(mem);
	free(resultOffsetPtr);
	free(coplanarConjunctionsCountPtr);
	free(conjunctionsCountPtr);

	// Ensure gpu memory is released correctly
	EnsureNoMemoryUsage(mem);

	DebugPrint(logLevel, "Done");
	return std::pair<SpaceObjectConjunction*, int>(tcaResult, resultOffset);
}

std::vector<SpaceObjectConjunction> FilterRawConjunctions(std::pair<SpaceObjectConjunction*, int> rawCollisions)
{
	const auto singleCollisionsHashtableSize = rawCollisions.second;
	const auto rawConjunctions = rawCollisions.first;

	std::vector<SpaceObjectConjunction> conjunctions;
	conjunctions.reserve(singleCollisionsHashtableSize);

	std::unordered_map<unsigned long long, std::pair<float, int>> duplicateReducer;
	duplicateReducer.reserve(singleCollisionsHashtableSize);

	for (unsigned int i = 0; i < singleCollisionsHashtableSize; i++)
	{
		auto rawConjunction = rawConjunctions[i];
		if (rawConjunction.SpaceObject1Id == KeyEmpty32)
			continue;

		unsigned long long conjunctionKey =
			static_cast<unsigned long long>(rawConjunction.SpaceObject1Id) << (25 + 14) |
			static_cast<unsigned long long>(rawConjunction.SpaceObject2Id) << (14) |
			static_cast<unsigned long long>(rawConjunction.Seconds / 60);



		// Check if key is already in map
		// if key is not in map the conjunction is not saved
		auto duplicateReducerIterator = duplicateReducer.find(conjunctionKey);
		if (duplicateReducerIterator == duplicateReducer.end())
		{
			duplicateReducer[conjunctionKey] = std::make_pair(rawConjunction.EuclideanDistance, conjunctions.size());
			conjunctions.push_back(rawConjunction);
			continue;
		}

		// If conjunction is in map we check if we have a better result
		const auto saved_distance = duplicateReducerIterator->second.first;
		if (saved_distance > rawConjunction.EuclideanDistance)
		{
			conjunctions[duplicateReducerIterator->second.second] = rawConjunction;
		}
	}

	return conjunctions;
}

std::tuple<double*, unsigned int, unsigned int> Propagate(
	SimpleCudaMemoryPool* mem,
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numSpaceObjects,
	const unsigned int secondsToPropagate,
	const float samplesPerSecond)
{
	EnsureNoMemoryUsage(mem);

	// -- Settings --
	const unsigned int secondsToPropagatePerSpaceObject = secondsToPropagate;
	const unsigned int totalPropagationSamplesPerSpaceObject = secondsToPropagatePerSpaceObject * samplesPerSecond;

	const unsigned int rsSpaceObjectsSize = sizeof(SpaceObjectOrbitInformation) * numSpaceObjects;
	const unsigned int rsAnomaliesSize = sizeof(double) * numSpaceObjects;
	const unsigned int rsKeplerSolverBase = sizeof(ContourKeplerSolver) * numSpaceObjects;

	// ParallelisationFactor = Samples that can be calculated in one pass
	unsigned int parallelisationFactor = (mem->mainMemorySize - rsSpaceObjectsSize - rsKeplerSolverBase) / (
		rsAnomaliesSize);

	if (parallelisationFactor <= 0)
		throw std::invalid_argument("Fatal Error: Not enough gpu memory to process a single timestep. Buy more g-ram");

	if (parallelisationFactor > totalPropagationSamplesPerSpaceObject)
		parallelisationFactor = totalPropagationSamplesPerSpaceObject;


	const float secondsPerSample = 1.0 / samplesPerSecond;
	const unsigned int neededComputationRounds = std::max(
		std::ceil(
			static_cast<float>(totalPropagationSamplesPerSpaceObject) / static_cast<float>(parallelisationFactor)),
		1.0f);

	// Reserve RAM for the result
	double* propagationResults = static_cast<double*>(malloc(
		numSpaceObjects * totalPropagationSamplesPerSpaceObject * sizeof(double)));

	// Reserve memory on the gpu
	SpaceObjectOrbitInformation* devSpaceObjects = reinterpret_cast<SpaceObjectOrbitInformation*>(MemoryAllocFromFront(
		mem, numSpaceObjects * sizeof(SpaceObjectOrbitInformation)));
	ContourKeplerSolver* devKeplerSolvers = reinterpret_cast<ContourKeplerSolver*>(MemoryAllocFromFront(
		mem, numSpaceObjects * sizeof(ContourKeplerSolver)));
	double* devAnomalies = reinterpret_cast<double*>(MemoryAllocFromFront(
		mem, parallelisationFactor * numSpaceObjects * sizeof(double)));

	// Copy space objects to gpu
	const auto cudaStatus = cudaMemcpy(devSpaceObjects, spaceObjects, numSpaceObjects * sizeof(SpaceObjectOrbitInformation),
		cudaMemcpyHostToDevice);
	if (!CheckForError(cudaStatus))
	{
		MemoryReleaseAllFromBack(mem);
		return std::make_tuple(nullptr, -1, -1);
	}

	// Create Kepler solver base
	int keplerSolversMinBlockSize;
	int keplerSolversThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(
		&keplerSolversMinBlockSize,
		&keplerSolversThreadBlockSize,
		CreateKeplerSolverBasesKernel,
		0,
		0);

	keplerSolversMinBlockSize = std::ceil(static_cast<float>(numSpaceObjects) / keplerSolversThreadBlockSize);

	CreateKeplerSolverBasesKernel << < keplerSolversMinBlockSize, keplerSolversThreadBlockSize >> > (
		devSpaceObjects,
		numSpaceObjects,
		devKeplerSolvers);

	if (!CheckForError(cudaDeviceSynchronize()))
	{
		MemoryReleaseAllFromBack(mem);
		return std::make_tuple(nullptr, -1, -1);
	}


	// Propagation
	const unsigned long long samplesPerSpaceObject = ceil(static_cast<double>(totalPropagationSamplesPerSpaceObject) / static_cast<double>(neededComputationRounds));

	// -- Propagation stats --
	int propagationMinBlockSize;
	int propagationThreadBlockSize;
	cudaOccupancyMaxPotentialBlockSize(&propagationMinBlockSize, &propagationThreadBlockSize, PropagateKernel, 0, 0);
	auto propagationStats = RefineKernelLaunchParameters(propagationMinBlockSize, propagationThreadBlockSize, numSpaceObjects,
		samplesPerSpaceObject);

	// -- Begin iterative propagation calculation --
	for (int i = 0; i < neededComputationRounds; i++)
	{
		const unsigned int globalTimeOffsetSample = i * samplesPerSpaceObject;
		std::cout << "Process chunk: " << i + 1 << "/" << neededComputationRounds << std::endl;

		// Calculate positions by propagating satellites
		PropagateKernel << < propagationStats.CudaBlocks, propagationStats.CudaThreadsPerBlock >> > (
			devKeplerSolvers,
			numSpaceObjects,
			samplesPerSpaceObject,
			secondsPerSample,
			propagationStats.SamplesPerThread,
			globalTimeOffsetSample,
			devAnomalies,
			propagationStats.UsedThreads,
			totalPropagationSamplesPerSpaceObject);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			MemoryReleaseAllFromBack(mem);
			return std::make_tuple(nullptr, -1, -1);
		}

		double* propagationResultsOffset = propagationResults + i * parallelisationFactor * numSpaceObjects;
		const long size = min(
			numSpaceObjects * totalPropagationSamplesPerSpaceObject - parallelisationFactor * numSpaceObjects * i,
			parallelisationFactor * numSpaceObjects
		);
		cudaMemcpy(propagationResultsOffset, devAnomalies, size * sizeof(double), cudaMemcpyDeviceToHost);

		if (!CheckForError(cudaDeviceSynchronize()))
		{
			MemoryReleaseAllFromBack(mem);
			return std::make_tuple(nullptr, -1, -1);
		}
	}

	MemoryReleaseAllFromBack(mem);
	return std::make_tuple(propagationResults, numSpaceObjects, totalPropagationSamplesPerSpaceObject);
}
