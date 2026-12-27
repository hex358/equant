#ifndef CONJUNCTION_DETECTION_CUDA_TCA_SEARCH_CUH
#define CONJUNCTION_DETECTION_CUDA_TCA_SEARCH_CUH

#include <cmath>
#include <cstdio>
#include "propagator.cuh"
#include "keplerian_coordinates.cuh"
#include "coplanar_conjunction.cuh"
#include "coplanar_pair_minima.cuh"
#include "cuda_runtime.h"

/// <summary>
/// Calculates the tca by executing brents minima search
/// </summary>
/// <param name="conjunctions">Conjunction time ranges array</param>
/// <param name="numberOfConjunctions">Number of elements in the conjunction time ranges array</param>
/// <param name="totalSecondsToPropagate">Total simulation seconds</param>
/// <param name="spaceObjectOrbitInformations">Array of informations about the space objects</param>
/// <param name="keplerSolvers">Kepler solvers array</param>
/// <param name="screeningThreshold">Screening threshold</param>
/// <param name="tcaCollisions">Result array of conjunctions</param>
/// <returns></returns>
__global__ void FindTcaKernel(
	ConjunctionTimeRange* conjunctions,
	const unsigned long long numberOfConjunctions,
	const unsigned int totalSecondsToPropagate,
	const SpaceObjectOrbitInformation* spaceObjectOrbitInformations,
	const ContourKeplerSolver* keplerSolvers,
	const float screeningThreshold,
	SpaceObjectConjunction* tcaCollisions,
	unsigned long long* conjunctionCounter);

/// <summary>
/// Calculates the minimum between coplanar space objects
/// </summary>
/// <param name="spaceObjectOrbitInformations">Array of informations about the space objects</param>
/// <param name="keplerSolvers">Kepler solvers array</param>
/// <param name="coplanarConjunctionTimes">Array of coplanar conjunction times</param>
/// <param name="coplanarConjunctionTimesSize">Number of elements in the array of coplanar conjunction times</param>
/// <param name="coplanarPairMinimasHashtable">Hashmap to insert minimas of the coplanar conjunctions</param>
/// <param name="maxNumCoplanarPairMinimasHashtable">Max number of elements that can take place in the hashmap</param>
/// <param name="screeningThreshold">Screening threshold in km</param>
/// <returns></returns>
__global__ void CoplanarMinimumKernel(
	const SpaceObjectOrbitInformation* spaceObjectOrbitInformations,
	const ContourKeplerSolver* keplerSolvers,
	const ConjunctionTimeRange* coplanarConjunctionTimes,
	const unsigned int coplanarConjunctionTimesSize,
	CoplanarMinimaPair* coplanarPairMinimasHashtable,
	const unsigned int maxNumCoplanarPairMinimasHashtable,
    const float screeningThreshold
);

/// <summary>
/// Transfers coplanar orbits into conjunction time ranges s.t. the tca search can take place.
/// Elements are added to the conjunction times array.
/// </summary>
/// <param name="coplanarPairMinimasHashtable">Hashmap of the minimas of the coplanar conjunctions</param>
/// <param name="maxNumCoplanarPairMinimasHashtable">Max number of elements that can take place in the hashmap</param>
/// <param name="conjunctionTimes">Conjunction times array to store informations</param>
/// <param name="numberOfConjunctions">Current number of elements that is stored in the conjunction times array</param>
/// <returns></returns>
__global__ void CoplanarTransferKernel(
	const CoplanarMinimaPair* coplanarPairMinimasHashtable,
	const unsigned int maxNumCoplanarPairMinimasHashtable,
	ConjunctionTimeRange* conjunctionTimes,
	unsigned long long* numberOfConjunctions
);

#endif 
