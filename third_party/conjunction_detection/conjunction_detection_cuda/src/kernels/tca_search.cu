#include "conjunction_detection_cuda/propagator.cuh"
#include <cmath>
#include <conjunction_detection_cuda/grid.cuh>
#include <cstdio>
#include <device_launch_parameters.h>
#include "conjunction_detection_cuda/keplerian_coordinates.cuh"
#include "conjunction_detection_cuda/cartesian_coordinates.cuh"
#include "conjunction_detection_cuda/space_object_distance_pair.cuh"
#include "conjunction_detection_cuda/coplanar_conjunction.cuh"
#include "conjunction_detection_cuda/tca_search.cuh"
#include "conjunction_detection_cuda/coplanar_pair_minima.cuh"

#include <cassert>

#include "cuda_runtime.h"

struct CoplanarMinimaPair;

/// <summary>
/// Calculate the state vector from the true anomaly
/// </summary>
/// <param name="spaceObject">Space object</param>
/// <param name="trueAnomaly">True anomaly</param>
/// <returns></returns>
__device__ CartesianVelocityCoordinates keplerianToCartesianIncludingVelocity(
	const SpaceObjectOrbitInformation& spaceObject, const double trueAnomaly)
{
	const double p = spaceObject.Sma * (1 - spaceObject.Ecc * spaceObject.Ecc); // Orbit parameter
	const double u = trueAnomaly + spaceObject.ArgP; // Argument of lat
	const double r = p / (1 + spaceObject.Ecc * cos(trueAnomaly));
	const double vr = sqrt(EarthGravitationalConstant / p) * spaceObject.Ecc * sin(trueAnomaly);
	const double vf = sqrt(EarthGravitationalConstant * p) / r;

	const double cosRaan = cos(spaceObject.Raan);
	const double cosU = cos(u);
	const double sinRaan = sin(spaceObject.Raan);
	const double sinU = sin(u);
	const double sinI = sin(spaceObject.Inc);
	const double cosI = cos(spaceObject.Inc);
	const double cosITimesSinU = cosI * sinU;

	const double rx = r * (cosRaan * cosU - sinRaan * cosITimesSinU);
	const double ry = r * (sinRaan * cosU + cosRaan * cosITimesSinU);
	const double rz = r * sin(spaceObject.Inc) * sinU;

	const double vx = vr * rx / r - vf * (cosRaan * sinU + sinRaan * cosU * cosI);
	const double vy = vr * ry / r - vf * (sinRaan * sinU - cosRaan * cosU * cosI);
	const double vz = vr * sinI * sinU + vf * sinI * cosU;

	return CartesianVelocityCoordinates(rx, ry, rz, vx, vy, vz);
}

/// <summary>
/// Propagate, then calculate state vectors and euclidean distance 
/// </summary>
/// <param name="cksSat1">Contour kepler solver for space object 1</param>
/// <param name="cksSat2">Contour kepler solver for space object 2</param>
/// <param name="spaceObject1">Space object 1</param>
/// <param name="spaceObject2">Space object 2</param>
/// <param name="seconds">Second to propagate</param>
/// <returns></returns>
__device__ SpaceObjectConjunction calculateEuclideanDistance(
	const ContourKeplerSolver& cksSat1,
	const ContourKeplerSolver& cksSat2,
	const SpaceObjectOrbitInformation& spaceObject1,
	const SpaceObjectOrbitInformation& spaceObject2,
	const double seconds)
{
	const double spaceObject1MeanAnomaly = MeanAnomalyFromTime(cksSat1, seconds) + spaceObject1.ConstellationMeanAnomalyOffset;
	const double spaceObject2MeanAnomaly = MeanAnomalyFromTime(cksSat2, seconds) + spaceObject2.ConstellationMeanAnomalyOffset;;

	const double spaceObject1TrueAnomaly = TrueAnomalyFromMeanAnomaly(
		cksSat1, spaceObject1MeanAnomaly);
	const double spaceObject2TrueAnomaly = TrueAnomalyFromMeanAnomaly(
		cksSat2, spaceObject2MeanAnomaly);

	const CartesianVelocityCoordinates spaceObject1Coordinates = keplerianToCartesianIncludingVelocity(
		spaceObject1, spaceObject1TrueAnomaly);
	const CartesianVelocityCoordinates spaceObject2Coordinates = keplerianToCartesianIncludingVelocity(
		spaceObject2, spaceObject2TrueAnomaly);

	const double euclidDistance = sqrt(
		pow(spaceObject1Coordinates.X - spaceObject2Coordinates.X, 2.0) +
		pow(spaceObject1Coordinates.Y - spaceObject2Coordinates.Y, 2.0) +
		pow(spaceObject1Coordinates.Z - spaceObject2Coordinates.Z, 2.0)
	);

	return SpaceObjectConjunction(
		spaceObject1MeanAnomaly,
		spaceObject1TrueAnomaly,
		spaceObject1Coordinates,
		spaceObject2MeanAnomaly,
		spaceObject2TrueAnomaly,
		spaceObject2Coordinates,
		seconds,
		euclidDistance
	);
}

/// <summary>
/// Excecutes brents minima search
/// </summary>
/// <param name="cksSat1">Contour kepler solver for space object 1</param>
/// <param name="cksSat2">Contour kepler solver for space object 2</param>
/// <param name="spaceObject1">Space object 1</param>
/// <param name="spaceObject2">Space object 2</param>
/// <param name="maxSecond">Maximum second</param>
/// <param name="minSecond">Minimum second</param>
/// <param name="maxIterations">Max iterations</param>
/// <param name="tolerance">Tollerance</param>
/// <returns></returns>
__device__ SpaceObjectConjunction brentsMinimaSearch(
	const ContourKeplerSolver& cksSat1,
	const ContourKeplerSolver& cksSat2,
	const SpaceObjectOrbitInformation& spaceObject1,
	const SpaceObjectOrbitInformation& spaceObject2,
	double maxSecond,
	double minSecond,
	int maxIterations,
	double tolerance)
{
	// From Boost
	// https://github.com/boostorg/math/blob/b2538faaf9802af8e856c603b9001e33db826676/include/boost/math/tools/minima.hpp

	double x;  // minima so far
	double w;  // second best point
	double v;  // previous value of w
	double u;  // most recent evaluation point
	double delta;  // The distance moved in the last step
	double delta2; // The distance moved in the step before last
	double fu, fv, fw, fx;  // function evaluations at u, v, w, x
	double mid; // midpoint of min and max
	double fract1, fract2;  // minimal relative movement in x

	static const double golden = 0.3819660f;  // golden ratio, don't need too much precision here!

	x = w = v = maxSecond;
	SpaceObjectConjunction fxDistancePair = calculateEuclideanDistance(cksSat1, cksSat2, spaceObject1, spaceObject2, x);
	fw = fv = fx = fxDistancePair.EuclideanDistance;
	delta2 = delta = 0;

	unsigned int count = maxIterations;

	do
	{
		// get midpoint
		mid = (minSecond + maxSecond) / 2;
		// work out if we're done already:
		fract1 = tolerance * fabs(x) + tolerance / 4;
		fract2 = 2 * fract1;
		if (fabs(x - mid) <= (fract2 - (maxSecond - minSecond) / 2))
			break;

		if (fabs(delta2) > fract1)
		{
			// try and construct a parabolic fit:
			double r = (x - w) * (fx - fv);
			double q = (x - v) * (fx - fw);
			double p = (x - v) * q - (x - w) * r;
			q = 2 * (q - r);
			if (q > 0)
				p = -p;
			q = fabs(q);
			double td = delta2;
			delta2 = delta;
			// determine whether a parabolic step is acceptable or not:
			if ((fabs(p) >= fabs(q * td / 2)) || (p <= q * (minSecond - x)) || (p >= q * (maxSecond - x)))
			{
				// nope, try golden section instead
				delta2 = (x >= mid) ? minSecond - x : maxSecond - x;
				delta = golden * delta2;
			}
			else
			{
				// whew, parabolic fit:
				delta = p / q;
				u = x + delta;
				if (((u - minSecond) < fract2) || ((maxSecond - u) < fract2))
					delta = (mid - x) < 0 ? (double)-fabs(fract1) : (double)fabs(fract1);
			}
		}
		else
		{
			// golden section:
			delta2 = (x >= mid) ? minSecond - x : maxSecond - x;
			delta = golden * delta2;
		}
		// update current position:
		u = (fabs(delta) >= fract1)
			    ? double(x + delta)
			    : (delta > 0 ? double(x + fabs(fract1)) : double(x - fabs(fract1)));
		SpaceObjectConjunction fuDistancePair = calculateEuclideanDistance(
			cksSat1, cksSat2, spaceObject1, spaceObject2, u);
		fu = fuDistancePair.EuclideanDistance;
		if (fu <= fx)
		{
			// good new point is an improvement!
			// update brackets:
			if (u >= x)
				minSecond = x;
			else
				maxSecond = x;
			// update control points:
			v = w;
			w = x;
			x = u;
			fv = fw;
			fw = fx;
			fx = fu;
			fxDistancePair = fuDistancePair;
		}
		else
		{
			// Oh dear, point u is worse than what we have already,
			// even so it *must* be better than one of our endpoints:
			if (u < x)
				minSecond = u;
			else
				maxSecond = u;
			if ((fu <= fw) || (w == x))
			{
				// however it is at least second best:
				v = w;
				w = u;
				fv = fw;
				fw = fu;
			}
			else if ((fu <= fv) || (v == x) || (v == w))
			{
				// third best:
				v = u;
				fv = fu;
			}
		}

	} while (--count);

	maxIterations -= count;
	//printf("%d", count);

	return fxDistancePair;
}

__global__ void FindTcaKernel(
	ConjunctionTimeRange* conjunctions,
	const unsigned long long numberOfConjunctions,
	const unsigned int totalSecondsToPropagate,
	const SpaceObjectOrbitInformation* spaceObjectOrbitInformations,
	const ContourKeplerSolver* keplerSolvers,
	const float screeningThreshold,
	SpaceObjectConjunction* tcaCollisions,
	unsigned long long* conjunctionCounter)
{
	const unsigned int threadId = blockIdx.x * blockDim.x + threadIdx.x;
	if (threadId >= numberOfConjunctions)
		return;

	ConjunctionTimeRange* collision = &conjunctions[threadId];
	const unsigned int spaceObject2Id = collision->SpaceObject1Id;
	const unsigned int spaceObject1Id = collision->SpaceObject2Id;
	const SpaceObjectOrbitInformation spaceObject1 = spaceObjectOrbitInformations[spaceObject1Id];
	const SpaceObjectOrbitInformation spaceObject2 = spaceObjectOrbitInformations[spaceObject2Id];
	const ContourKeplerSolver keplerSolverBaseSat1 = keplerSolvers[spaceObject1Id];
	const ContourKeplerSolver keplerSolverBaseSat2 = keplerSolvers[spaceObject2Id];
		
	auto tcaObject = brentsMinimaSearch(
		keplerSolverBaseSat1,
		keplerSolverBaseSat2,
		spaceObject1,
		spaceObject2,
		collision->EndTime,
		collision->StartTime,
		2000,
		1e-8);

	if (tcaObject.EuclideanDistance > screeningThreshold)
		return;

	tcaObject.SpaceObject1Id = spaceObject1Id;
	tcaObject.SpaceObject2Id = spaceObject2Id;
	tcaObject.IsCoplanar = collision->IsCoplanar;
	
	// Copy values to global memory
	const auto loc = atomicAdd(conjunctionCounter, 1);	
	tcaCollisions[loc] = tcaObject;
}

// 64 bit Murmur3 hash
// https://github.com/PeterScott/murmur3/blob/master/murmur3.c
__device__ unsigned int hash64x(unsigned long long valueToHash, const unsigned int hashTableCapacity)
{
	valueToHash ^= valueToHash >> 33;
	valueToHash *= 0xff51afd7ed558ccdLLU;
	valueToHash ^= valueToHash >> 33;
	valueToHash *= 0xc4ceb9fe1a85ec53LLU;
	valueToHash ^= valueToHash >> 33;

	// Take subset
	return valueToHash % hashTableCapacity;
}

__global__ void CoplanarTransferKernel(
	const CoplanarMinimaPair* coplanarPairMinimasHashtable,
	const unsigned int maxNumCoplanarPairMinimasHashtable,
	ConjunctionTimeRange* conjunctionTimes,
	unsigned  long long* numberOfConjunctions
)
{
	const unsigned int threadId = blockIdx.x * blockDim.x + threadIdx.x;

	if (threadId >= maxNumCoplanarPairMinimasHashtable)
		return;

	const CoplanarMinimaPair pair = coplanarPairMinimasHashtable[threadId];
	if (pair.Key == KeyEmpty64)	
		return;

	const unsigned long long spaceObject1Id = pair.Key >> 32;
	const unsigned long long spaceObject2Id = static_cast<unsigned int>(pair.Key);
	const unsigned int time = static_cast<unsigned int>(pair.DistanceAndTime);

	const auto location = atomicAdd(numberOfConjunctions, 1);	
	conjunctionTimes[location] = ConjunctionTimeRange(spaceObject1Id, spaceObject2Id, time - 1, time + 1,0,0, true);
}

__global__ void CoplanarMinimumKernel(
	const SpaceObjectOrbitInformation* spaceObjectOrbitInformations,
	const ContourKeplerSolver* keplerSolvers,
	const ConjunctionTimeRange* coplanarConjunctionTimes,
	const unsigned int coplanarConjunctionTimesSize,
	CoplanarMinimaPair* coplanarPairMinimasHashtable,
	const unsigned int maxNumCoplanarPairMinimasHashtable,
	const float screeningThreshold
)
{
	const unsigned int threadId = blockIdx.x * blockDim.x + threadIdx.x;

	if (threadId >= coplanarConjunctionTimesSize)
		return;

	const auto conjunction = coplanarConjunctionTimes[threadId];
	// Check if value is filled 
	if (conjunction.SpaceObject1Id == 0xffffffff)
		return;

	const int spaceObject1Id = conjunction.SpaceObject1Id;
	const int spaceObject2Id = conjunction.SpaceObject2Id;
	const SpaceObjectOrbitInformation spaceObject1 = spaceObjectOrbitInformations[spaceObject1Id];
	const SpaceObjectOrbitInformation spaceObject2 = spaceObjectOrbitInformations[spaceObject2Id];
	const ContourKeplerSolver keplerSolverBaseSat1 = keplerSolvers[spaceObject1Id];
	const ContourKeplerSolver keplerSolverBaseSat2 = keplerSolvers[spaceObject2Id];

	// Search in interval
	float minDistance = 15*2+screeningThreshold;
	int minDistanceTime = 99999999;
	
	for (int second = conjunction.StartTime; second <= conjunction.EndTime; second += 1)
	{
		auto distanceInfo = calculateEuclideanDistance(
			keplerSolverBaseSat1,
			keplerSolverBaseSat2, 
			spaceObject1, 
			spaceObject2,
			second);
		
		if (distanceInfo.EuclideanDistance < minDistance)
		{
			minDistance = distanceInfo.EuclideanDistance;
			minDistanceTime = second;
		}
	}

	if (minDistance > 15*2+screeningThreshold)
        return;

	unsigned long long distanceAndTime = static_cast<unsigned long long>(minDistance * 100) << 32 | static_cast<unsigned long long>(minDistanceTime);
	unsigned long long key = static_cast<unsigned long long>(spaceObject1Id) << 32 | static_cast<unsigned long long>(spaceObject2Id);
	unsigned int slot = hash64x(key, maxNumCoplanarPairMinimasHashtable);

	for (int i = 0; i < maxNumCoplanarPairMinimasHashtable; i++)
	{
		unsigned long long prev = atomicCAS(&coplanarPairMinimasHashtable[slot].Key, KeyEmpty64, key);

		// Check if already in table
		if (prev == key || prev == KeyEmpty64)
		{
			// Then we may have a smaller/larger sample. Therefore swap it
			atomicMin(&coplanarPairMinimasHashtable[slot].DistanceAndTime, distanceAndTime);
			return;
		}

		slot = (slot + 1) % maxNumCoplanarPairMinimasHashtable;
	}


	printf("PANIC: Coplanar Hashset full! Result will be incomplete \n");
	assert(false);
}