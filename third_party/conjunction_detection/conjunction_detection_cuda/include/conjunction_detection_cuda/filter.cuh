#ifndef CONJUNCTION_DETECTION_CUDA_FILTER_CUH
#define CONJUNCTION_DETECTION_CUDA_FILTER_CUH

#include "propagator.cuh"
#include <cmath>
#include <cstdio>
#include "keplerian_coordinates.cuh"
#include "coplanar_conjunction.cuh"
#include "cuda_runtime.h"

/// <summary>
/// Kernel to differentiate between coplanar and not coplanar orbits.
/// For non coplanar orbits the orbits path and the time filter will be directly applied
/// </summary>
/// <param name="collisionHashTable">Conjunction hashmap</param>
/// <param name="collisionHashtableSize">Number of elements in the conjunction hashmap</param>
/// <param name="spaceObjectInformations">Array of space object information</param>
/// <param name="totalSimulationSeconds">Total seconds</param>
/// <param name="screeningThreshold">Screening threshold</param>
/// <param name="coplanarConjunctionTimes">Result array where coplanar conjunction times are stored</param>
/// <param name="numberOfCoplanarConjunctions">Result pointer to increment the number of coplanar conjunctions</param>
/// <param name="nonCoplanarConjunctionTimes">Result array where non coplanar conjunction times are stored</param>
/// <param name="numberOfNonCoplanarConjunctions">Result pointer to increment the number of non coplanar conjunctions</param>
/// <returns>Values stored in coplanarConjunctionTimes, numberOfCoplanarConjunctions, nonCoplanarConjunctionTimes, numberOfNonCoplanarConjunctions</returns>
__global__ void CoplanarNonCoplanarFilterKernel(
	const CollisionHashtableItem* collisionHashTable,
	const unsigned long long collisionHashtableSize,
	const SpaceObjectOrbitInformation* spaceObjectInformations,
	const unsigned int totalSimulationSeconds,
	const float screeningThreshold,
	ConjunctionTimeRange* coplanarConjunctionTimes,
	const unsigned long long maxNumCoplanarConjunctions,
	unsigned long long* numberOfCoplanarConjunctions,
	ConjunctionTimeRange* nonCoplanarConjunctionTimes,
	const unsigned long long maxNumNonCoplanarConjunctions,
	unsigned long long* numberOfNonCoplanarConjunctions
);

#endif 
