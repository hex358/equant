#include "conjunction_detection_cuda/propagator.cuh"
#include <cmath>
#include <cstdio>
#include <device_launch_parameters.h>
#include "conjunction_detection_cuda/keplerian_coordinates.cuh"
#include <ctime>
#include "conjunction_detection_cuda/filter.cuh"
#include "conjunction_detection_cuda/coplanar_conjunction.cuh"
#include "cuda_runtime.h"
#include "conjunction_detection_cuda/grid.cuh"
#include "conjunction_detection_cuda/tuple.cuh"
#include "conjunction_detection_cuda/vector3.cuh"

/// <summary>
/// Calculate vector of angular momentum
/// </summary>
/// <param name="spaceObject">Space object informations</param>
/// <returns>Vector of angular momentum</returns>
__device__ Vector vectorOfAngularMomentum(const SpaceObjectOrbitInformation& spaceObject)
{
	const auto inclinationSin = std::sin(spaceObject.Inc);
	const auto x = inclinationSin * std::sin(spaceObject.Raan);
	const auto y = -inclinationSin * std::cos(spaceObject.Raan);
	const auto z = std::cos(spaceObject.Inc);

	return Vector(x, y, z);
}

/// <summary>
/// Calculate euclidean norm of vector
/// </summary>
/// <param name="a">Vector</param>
/// <returns>Euclidean norm</returns>
__device__ double vectorNorm(const Vector& a)
{
	return  std::sqrt(a.X * a.X + a.Y * a.Y + a.Z * a.Z);
}

/// <summary>
/// Convert vector to unit vector
/// </summary>
/// <param name="a">Vector</param>
/// <returns>Unit vector</returns>
__device__ Vector toUnitVector(const Vector& a)
{
	const auto norm = vectorNorm(a);
	return Vector(a.X / norm, a.Y / norm, a.Z / norm);
}

/// <summary>
/// Get angle between two vectors in rad
/// </summary>
/// <param name="a">Vector 1</param>
/// <param name="b">Vector 2</param>
/// <returns>Radian angle</returns>
__device__ double radianAngle(const Vector& a, const Vector& b) {
	const auto unitVectorA = toUnitVector(a);
	const auto unitVectorB = toUnitVector(b);

	const auto einsum = unitVectorA.X * unitVectorB.X + unitVectorA.Y * unitVectorB.Y + unitVectorA.Z * unitVectorB.Z;
	const auto angle = std::acos(einsum);
	return angle;
}

/// <summary>
/// Determine if two space objects are coplanar
/// </summary>
/// <param name="spaceObject1">Space object 1 informations</param>
/// <param name="spaceObject2">Space object 2 informations</param>
/// <param name="boundingSphere">Bounding sphere (half of screening threshold)</param>
/// <returns>Is coplanar?</returns>
__device__ bool isCoplanar(
	const SpaceObjectOrbitInformation& spaceObject1,
	const SpaceObjectOrbitInformation& spaceObject2,
	const double boundingSphere)
{
	const auto angularMomentumSat1 = vectorOfAngularMomentum(spaceObject1);
	const auto angularMomentumSat2 = vectorOfAngularMomentum(spaceObject2);

	auto alpha = radianAngle(angularMomentumSat1, angularMomentumSat2);
	if (alpha > PI / 2.0)
		alpha = PI - alpha;

	const auto alphaMax = 2 * std::asin(
		(boundingSphere + boundingSphere) / static_cast<double>(spaceObject1.Sma + spaceObject2.Sma)
	);

	return alpha < alphaMax;
}

/// <summary>
/// Apply the apogee perigee filter
/// </summary>
/// <param name="spaceObject1">Space object 1 informations</param>
/// <param name="spaceObject2">Space object 2 informations</param>
/// <param name="boundingSphere">Bounding sphere (half of screening threshold)</param>
/// <returns>Pass filter?</returns>
__device__ bool apogeePerigeeFilter(
	const SpaceObjectOrbitInformation& spaceObject1,
	const SpaceObjectOrbitInformation& spaceObject2,
	const float boundingSphere)
{
	const double rApogeeSat1 = spaceObject1.Sma * (1 + spaceObject1.Ecc);
	const double rApogeeSat2 = spaceObject2.Sma * (1 + spaceObject2.Ecc);
	const double rPerigeeSat1 = spaceObject1.Sma * (1 - spaceObject1.Ecc);
	const double rPerigeeSat2 = spaceObject2.Sma * (1 - spaceObject2.Ecc);

	return
		(rPerigeeSat1 - boundingSphere <= rApogeeSat2 + boundingSphere &&
			rPerigeeSat2 - boundingSphere <= rApogeeSat1 + boundingSphere);
}

/// <summary>
/// Calculate vector cross product
/// </summary>
/// <param name="a">Vector 1</param>
/// <param name="b">Vector 2</param>
/// <returns></returns>
__device__ Vector crossProduct(const Vector& a, const Vector& b)
{
	const auto x = a.Y * b.Z - a.Z * b.Y;
	const auto y = a.Z * b.X - a.X * b.Z;
	const auto z = a.X * b.Y - a.Y * b.X;

	return Vector(x, y, z);
}

/// <summary>
/// Multiply the x,y,z components of both vectors with each other and sum up
/// </summary>
/// <param name="a">Vector 1</param>
/// <param name="b">Vector 2</param>
/// <returns></returns>
__device__ double vectorMultAndSum(const Vector& a, const Vector& b)
{
	return a.X * b.X + a.Y * b.Y + a.Z * b.Z;
}


/// <summary>
/// Multiply the x,y,z components of both vectors with each other and multiply with a constant. Then sum up.
/// </summary>
/// <param name="a">Vector 1</param>
/// <param name="b">Vector 2</param>
/// <param name="c">Constant</param>
/// <returns></returns>
__device__ double vectorMultAndSumConst(const Vector& a, const  Vector& b, const int c)
{
	return a.X * b.X * c + a.Y * b.Y * c + a.Z * b.Z * c;
}

/// <summary>
/// Calculate the vector pointing to perigee
/// </summary>
/// <param name="spaceObject">Space object information</param>
/// <returns></returns>
__device__ Vector perigeePointingVector(const SpaceObjectOrbitInformation& spaceObject)
{
	const auto cosArgP = std::cos(spaceObject.ArgP);
	const auto sinArgP = std::sin(spaceObject.ArgP);
	const auto cosRaan = std::cos(spaceObject.Raan);
	const auto sinRaan = std::sin(spaceObject.Raan);
	const auto cosInc = std::cos(spaceObject.Inc);
	const auto sinInc = std::sin(spaceObject.Inc);

	const auto x = cosArgP * cosRaan - sinArgP * cosInc * sinRaan;
	const auto y = cosArgP * sinRaan + sinArgP * cosInc * cosRaan;
	const auto z = sinArgP * sinInc;

	return Vector(x, y, z);
}

/// <summary>
/// Multiply each component of the vector with a scalar
/// </summary>
/// <param name="a">Vector</param>
/// <param name="scalar">Scalar</param>
/// <returns></returns>
__device__ Vector multiplyVectorAndSkalar(const Vector& a, const int scalar)
{
	return Vector(scalar * a.X, scalar * a.Y, scalar * a.Z);
}

/// <summary>
/// Calculate the true anomaly of the orbit path
/// </summary>
/// <param name="r1"></param>
/// <param name="r2"></param>
/// <param name="perigeeVector"></param>
/// <param name="intersectionVector"></param>
/// <param name="intersectionVectorNorm"></param>
/// <param name="angularMomentum">Vector of angular momentum</param>
/// <param name="sign">+1 / -1</param>
/// <returns></returns>
__device__ double trueAnomalyFromOrbitPath(
	const double r1,
	const double r2,
	const Vector& perigeeVector,
	const  Vector& intersectionVector,
	const double intersectionVectorNorm,
	const Vector& angularMomentum,
	const double sign)
{
	auto trueAnomaly = std::acos(vectorMultAndSumConst(perigeeVector, intersectionVector, sign) / intersectionVectorNorm);
	const auto testVector = multiplyVectorAndSkalar(crossProduct(perigeeVector, intersectionVector), sign);
	const auto dotProduct = vectorMultAndSum(angularMomentum, testVector);
	if (dotProduct < -1e-10)
		trueAnomaly = 2 * PI - trueAnomaly;

	return trueAnomaly;
}

/// <summary>
/// Takes arccos input arg1 and arcsin input arg2 (can be passed as 1D NumPy arrays) and determines the two solutions in
/// the interval[0, 2 * PI] respectively.The common solution of arccosand arcsin is determined by forming the differences
/// of the solutionsand returning the solution with the smallest difference.
/// </summary>
/// <param name="arg1"></param>
/// <param name="arg2"></param>
/// <returns></returns>
__device__ double getSinCosIntersection(const double arg1, const double arg2)
{
	// arg1 & arg2 is clipped to always be between -1 and 1 to avoid numerical inaccuracies
	const auto delta1 = std::acos(arg1);
	const auto delta2 = 2 * PI - delta1;
	const auto delta3 = std::fmod(std::asin(arg2), 2 * PI);
	const auto delta4 = std::fmod(PI - delta3, 2 * PI);

	// differences of solution pairs
	const auto diff1 = abs(delta1 - delta3);
	const auto diff2 = abs(delta1 - delta4);
	const auto diff3 = abs(delta2 - delta3);
	const auto diff4 = abs(delta2 - delta4);

	// determining the solution pairs with the smallest difference
	auto delta = diff1 <= diff2 ? (delta1 + delta3) / 2.0 : (delta1 + delta4) / 2.0;
	const auto diff12Min = diff1 < diff2 ? diff1 : diff2;

	delta = diff12Min <= diff3 ? delta : (delta2 + delta3) / 2.0;
	const auto diff123Min = diff12Min < diff3 ? diff12Min : diff3;
	delta = diff123Min <= diff4 ? delta : (delta2 + delta4) / 2.0;

	return delta;
}

/// <summary>
/// Calculation of true anomaly windows for satellites involved in the conjunctions of 'comb' (compare Woodburn, Dichmann, 1998).
/// At the bounds of the true anomaly windows the distance from the satellite at this position to the other orbit
/// (perpendicular to orbit plane of other satellite) is exactly the conjunction screening threshold.
/// </summary>
/// <param name="spaceObject">Space object</param>
/// <param name="boundingSphere">Bounding sphere</param>
/// <param name="sinIr">Norm of angular momentum</param>
/// <param name="trueAnomaly">True anomaly at intersection line</param>
/// <returns>Relative true anomaly window (lower bound, upper bound)</returns>
__device__ Tuple getAnomalyWindowFromTrueAnomaly(
	const SpaceObjectOrbitInformation& spaceObject,
	const double boundingSphere,
	const double sinIr,
	const double trueAnomaly)
{
	const auto part1 = ((spaceObject.Sma * (1 - spaceObject.Ecc * spaceObject.Ecc)) / (boundingSphere * 2)) * sinIr;
	const auto part2 = spaceObject.Ecc * std::sin(trueAnomaly);
	const auto A1 = part1 + part2;
	const auto A2 = -part1 + part2;
	const auto B = -spaceObject.Ecc * trueAnomaly;
	const auto C1 = std::sqrt(A1 * A1 + B * B);
	const auto C2 = std::sqrt(A2 * A2 + B * B);
	const auto delta1 = getSinCosIntersection(A1 / C1, B / C1);
	const auto delta2 = getSinCosIntersection(A2 / C2, B / C2);

	/// Relative true anomaly from the true anomaly at the intersection line to the lower bound of the true anomaly window
	const auto uRNeg = -delta2 + PI - std::asin(1 / C1);
	/// Relative true anomaly from the true anomaly at the intersection line to the upper bound of the true anomaly window
	const auto uRPos = std::fmod((-delta1 + std::asin(1 / C1)), 2 * PI);

	return Tuple(uRNeg, uRPos);
}

/// <summary>
/// Get time when space object is at true anomaly
/// </summary>
/// <param name="spaceObject">Space object</param>
/// <param name="trueAnomaly">True anomaly</param>
/// <returns>Time in seconds</returns>
__device__ double timePropagation(const SpaceObjectOrbitInformation& spaceObject, const double trueAnomaly) {

	auto arctan_part = atan(sqrt((1 - spaceObject.Ecc) / (1 + spaceObject.Ecc)) * tan(trueAnomaly / 2));
	if (arctan_part < 0)
		arctan_part = arctan_part + PI;

	return sqrt(pow(spaceObject.Sma, 3) / EarthGravitationalConstant) *
		(2 * arctan_part -
			(spaceObject.Ecc * sqrt(1 - pow(spaceObject.Ecc, 2)) * sin(trueAnomaly)) /
			(1 + spaceObject.Ecc * cos(trueAnomaly))
			);
}

/// <summary>
/// Convert anomaly window to time window
/// </summary>
/// <param name="spaceObject">Space object</param>
/// <param name="orbitPeroid">Orbit period of space object</param>
/// <param name="anomalyWindow">Anomaly window</param>
/// <param name="trueAnomaly">True anomaly</param>
/// <returns>Time window where the conjunction can occur</returns>
__device__ Tuple getTimeWindowFromAnomalyWindow(
	const SpaceObjectOrbitInformation& spaceObject,
	const double orbitPeroid,
	const Tuple anomalyWindow,
	const double trueAnomaly)
{
	const auto tp0 = timePropagation(spaceObject, spaceObject.F);
	const auto tStart = timePropagation(spaceObject, trueAnomaly + anomalyWindow.A) - tp0;
	auto tEnd = timePropagation(spaceObject, trueAnomaly + anomalyWindow.B) - tp0;

	/*if (tStart < 0)
	{
		tEnd = tEnd + orbitPeroid;
		tStart = tStart + orbitPeroid;
	}*/

	if (tEnd < tStart)
		tEnd = tEnd + orbitPeroid;

	return Tuple(tStart, tEnd);
}

/// <summary>
/// Get time conjunction time intervals
/// </summary>
/// <param name="spaceObjectId1">Space object id 1</param>
/// <param name="spaceObjectId2">Space object id 2</param>
/// <param name="spaceObjectId1NumberOfConstellationSats">Space object 1 number of objects in constellation</param>
/// <param name="spaceObjectId2NumberOfConstellationSats">Space object 1 number of objects in constellation</param>
/// <param name="orbitPeriodSat1">Orbit period of space object 1</param>
/// <param name="timeWindowA">Time window of space object 1</param>
/// <param name="orbitPeriodSat2">Orbit period of space object 2</param>
/// <param name="timeWindowB">Time window of space object 2</param>
/// <param name="nonCoplanarConjunctionTimes">Result array where the final time spans for further tca search are stored</param>
/// <param name="numberOfNonCoplanarConjunctions">Result pointer to track the position of elements in the result array</param>
/// <param name="maxTimeSeconds">Simulation time in seconds</param>
/// <returns></returns>
__device__ void getCommonResidenceIntervals(
	const int spaceObjectId1,
	const int spaceObjectId2,
	const double spaceObjectId1NumberOfConstellationSats,
	const double spaceObjectId2NumberOfConstellationSats,
	const double orbitPeriodSat1,
	const Tuple& timeWindowA,
	const double orbitPeriodSat2,
	const Tuple& timeWindowB,
	ConjunctionTimeRange* nonCoplanarConjunctionTimes,
	const unsigned long long maxNumNonCoplanarConjunctions,
	unsigned long long* numberOfNonCoplanarConjunctions,
	const double maxTimeSeconds)
{
	const double timeshiftSat1 = orbitPeriodSat1 / spaceObjectId1NumberOfConstellationSats;
	const double timeshiftSat2 = orbitPeriodSat2 / spaceObjectId2NumberOfConstellationSats;
	auto currentStart1 = timeWindowA.A;
	auto currentEnd1 = timeWindowA.B;
	auto currentStart2 = timeWindowB.A;
	auto currentEnd2 = timeWindowB.B;


	/*const int debug_sat1 = 632;
	const int debug_sat2 = 1111;
	if ((spaceObjectId1 == debug_sat1 || spaceObjectId2 == debug_sat1) && (spaceObjectId1 == debug_sat2 || spaceObjectId2 == debug_sat2))
	{
		printf("NONCOPL Found!\n");
	}*/


	for (int i = 0; i < 10; i++)
	{
		if (currentStart1 > maxTimeSeconds || currentStart2 > maxTimeSeconds)
			break;

		const double l = currentStart1 > currentStart2 ? currentStart1 : currentStart2;
		const double r = currentEnd1 < currentEnd2 ? currentEnd1 : currentEnd2;

		if (l < r && r > 0)
		{
			// Get position in array to store information about the time window
			const auto loc = atomicAdd(numberOfNonCoplanarConjunctions, 1);
			if (loc < maxNumNonCoplanarConjunctions)
			{
				// Edit the conjunction time structure at this location
				nonCoplanarConjunctionTimes[loc].StartTime = l;
				nonCoplanarConjunctionTimes[loc].SpaceObject1Id = spaceObjectId1;
				nonCoplanarConjunctionTimes[loc].SpaceObject2Id = spaceObjectId2;
				nonCoplanarConjunctionTimes[loc].EndTime = r;
				nonCoplanarConjunctionTimes[loc].SpaceObject1TimeShift = spaceObjectId1NumberOfConstellationSats > 1 ? fmod(currentStart1 - timeWindowA.A, orbitPeriodSat1) : 0;
				nonCoplanarConjunctionTimes[loc].SpaceObject2TimeShift = spaceObjectId2NumberOfConstellationSats > 1 ? fmod(currentStart2 - timeWindowB.A, orbitPeriodSat2) : 0;
				nonCoplanarConjunctionTimes[loc].IsCoplanar = false;
			}
		}

		if (currentEnd1 < currentEnd2)
		{
			currentStart1 += timeshiftSat1;
			currentEnd1 += timeshiftSat1;
		}
		else
		{
			currentStart2 += timeshiftSat2;
			currentEnd2 += timeshiftSat2;
		}
	}
}

/// <summary>
/// Apply orbit path filter and time filter to build up an array containing all times 
/// </summary>
/// <param name="spaceObject1Id">Id of space object 1</param>
/// <param name="spaceObject2Id">Id of space object 2</param>
/// <param name="spaceObject1">Space object 1</param>
/// <param name="spaceObject2">Space object 2</param>
/// <param name="boundingSphere">Bounding sphere</param>
/// <param name="totalPropagationTime">Total simulation time</param>
/// <param name="nonCoplanarConjunctionTimes">Result array to store time ranges that are used during tca search</param>
/// <param name="numberOfNonCoplanarConjunctions">Pointer to track the location of elements in the result array</param>
/// <returns></returns>
__device__ void orbitPathFilter(
	const unsigned int spaceObject1Id,
	const unsigned int spaceObject2Id,
	const SpaceObjectOrbitInformation& spaceObject1,
	const SpaceObjectOrbitInformation& spaceObject2,
	const double boundingSphere,
	const int totalPropagationTime,
	ConjunctionTimeRange* nonCoplanarConjunctionTimes,
	const unsigned long long maxNumNonCoplanarConjunctions,
	unsigned long long* numberOfNonCoplanarConjunctions)
{
	const auto perigeePointingVectorA = perigeePointingVector(spaceObject1);
	const auto perigeePointingVectorB = perigeePointingVector(spaceObject2);
	const auto angularMomentumSat1 = vectorOfAngularMomentum(spaceObject1);
	const auto angularMomentumSat2 = vectorOfAngularMomentum(spaceObject2);

	// Intersection vector
	const auto vectorToIntersectionLine = crossProduct(angularMomentumSat1, angularMomentumSat2);
	// Intersection vector norm
	const auto vectorToIntersectionLineNorm = vectorNorm(vectorToIntersectionLine);

	// Calculate the orbit radius in intersection 
	// - Intersection point A for Satellite 1
	const auto rA1 = (spaceObject1.Sma * (1 - spaceObject1.Ecc * spaceObject1.Ecc) * vectorToIntersectionLineNorm) /
		(vectorToIntersectionLineNorm + spaceObject1.Ecc * vectorMultAndSum(perigeePointingVectorA, vectorToIntersectionLine));

	// - Intersection point B for Satellite 1
	const auto rB1 = (spaceObject1.Sma * (1 - spaceObject1.Ecc * spaceObject1.Ecc) * vectorToIntersectionLineNorm) /
		(vectorToIntersectionLineNorm - spaceObject1.Ecc * vectorMultAndSum(perigeePointingVectorA, vectorToIntersectionLine));

	// - Intersection point A for Satellite 2
	const auto rA2 = (spaceObject2.Sma * (1 - spaceObject2.Ecc * spaceObject2.Ecc) * vectorToIntersectionLineNorm) /
		(vectorToIntersectionLineNorm + spaceObject2.Ecc * vectorMultAndSum(perigeePointingVectorB, vectorToIntersectionLine));

	// - Intersection point B for Satellite 2
	const auto rB2 = (spaceObject2.Sma * (1 - spaceObject2.Ecc * spaceObject2.Ecc) * vectorToIntersectionLineNorm) /
		(vectorToIntersectionLineNorm - spaceObject2.Ecc * vectorMultAndSum(perigeePointingVectorB, vectorToIntersectionLine));

	const double threshold = boundingSphere * 4;

	// Conjunction occurs if the difference between the radius is smaller than the threshold
	const auto conjunctionInPointA = (abs(rA1 - rA2) - threshold) <= 0;
	const auto conjunctionInPointB = (abs(rB1 - rB2) - threshold) <= 0;

	// Analyse further in case of a conjunction
	if (conjunctionInPointA || conjunctionInPointB)
	{
		const auto sinIR = vectorNorm(crossProduct(angularMomentumSat1, angularMomentumSat2));
		const auto orbitPeriodSat1 = PITimes2 * std::sqrt(pow(spaceObject1.Sma, 3) / EarthGravitationalConstant);
		const auto orbitPeriodSat2 = PITimes2 * std::sqrt(pow(spaceObject2.Sma, 3) / EarthGravitationalConstant);

		if (conjunctionInPointA)
		{
			// Get true anomaly from orbit path filter
			const auto fA = trueAnomalyFromOrbitPath(rA1, rA2, perigeePointingVectorA, vectorToIntersectionLine, vectorToIntersectionLineNorm, angularMomentumSat1, 1);
			const auto fB = trueAnomalyFromOrbitPath(rB1, rB2, perigeePointingVectorB, vectorToIntersectionLine, vectorToIntersectionLineNorm, angularMomentumSat2, 1);

			// Calculate the anomaly windows where the conjunction must occur
			const auto anomalyWindowA = getAnomalyWindowFromTrueAnomaly(spaceObject1, boundingSphere, sinIR, fA);
			const auto anomalyWindowB = getAnomalyWindowFromTrueAnomaly(spaceObject2, boundingSphere, sinIR, fB);

			// Convert the anomaly window to a time time
			const auto timeWindowA = getTimeWindowFromAnomalyWindow(spaceObject1, orbitPeriodSat1, anomalyWindowA, fA);
			const auto timeWindowB = getTimeWindowFromAnomalyWindow(spaceObject2, orbitPeriodSat2, anomalyWindowB, fB);

			// Determine intervals where both satellites are in
			getCommonResidenceIntervals(
				spaceObject1Id,
				spaceObject2Id,
				spaceObject1.NumberOfSatsInConstellation,
				spaceObject2.NumberOfSatsInConstellation,
				orbitPeriodSat1,
				timeWindowA,
				orbitPeriodSat2,
				timeWindowB,
				nonCoplanarConjunctionTimes,
				maxNumNonCoplanarConjunctions,
				numberOfNonCoplanarConjunctions,
				totalPropagationTime);
		}

		if (conjunctionInPointB)
		{
			// Get true anomaly from orbit path filter
			const auto fA = trueAnomalyFromOrbitPath(rA1, rA2, perigeePointingVectorA, vectorToIntersectionLine, vectorToIntersectionLineNorm, angularMomentumSat1, -1);
			const auto fB = trueAnomalyFromOrbitPath(rB1, rB2, perigeePointingVectorB, vectorToIntersectionLine, vectorToIntersectionLineNorm, angularMomentumSat2, -1);

			// Calculate the anomaly windows where the conjunction must occur
			const auto anomalyWindowA = getAnomalyWindowFromTrueAnomaly(spaceObject1, boundingSphere, sinIR, fA);
			const auto anomalyWindowB = getAnomalyWindowFromTrueAnomaly(spaceObject2, boundingSphere, sinIR, fB);

			// Convert the anomaly window to a time time
			const auto timeWindowA = getTimeWindowFromAnomalyWindow(spaceObject1, orbitPeriodSat1, anomalyWindowA, fA);
			const auto timeWindowB = getTimeWindowFromAnomalyWindow(spaceObject2, orbitPeriodSat2, anomalyWindowB, fB);

			// Determine intervals where both satellites are in
			getCommonResidenceIntervals(
				spaceObject1Id,
				spaceObject2Id,
				spaceObject1.NumberOfSatsInConstellation,
				spaceObject2.NumberOfSatsInConstellation,
				orbitPeriodSat1,
				timeWindowA,
				orbitPeriodSat2,
				timeWindowB,
				nonCoplanarConjunctionTimes,
				maxNumNonCoplanarConjunctions,
				numberOfNonCoplanarConjunctions,
				totalPropagationTime);
		}
	}
}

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
)
{
	const unsigned long long threadId =
		static_cast<unsigned long long>(blockIdx.x) *
		static_cast<unsigned long long>(blockDim.x) +
		static_cast<unsigned long long>(threadIdx.x);

	if (threadId >= collisionHashtableSize)
		return;

	const CollisionHashtableItem* collision = &collisionHashTable[threadId];
	if (collision->Key == KeyEmpty64)
		return;

	const unsigned int spaceObject2Id = (collision->Key & 0x7FFFFFC000) >> 14;
	const unsigned int spaceObject1Id = collision->Key >> (25 + 14);
	const SpaceObjectOrbitInformation spaceObject1 = spaceObjectInformations[spaceObject1Id];
	const SpaceObjectOrbitInformation spaceObject2 = spaceObjectInformations[spaceObject2Id];

	if (spaceObject1.NumberOfSatsInConstellation > 1 && 
		spaceObject2.NumberOfSatsInConstellation > 1 &&
		spaceObject1.ConstellationId == spaceObject2.ConstellationId)
		return;

	const float boundingSphere = screeningThreshold / 2.0;
	if (!apogeePerigeeFilter(spaceObject1, spaceObject2, boundingSphere))
		return;

	if (!isCoplanar(spaceObject1, spaceObject2, boundingSphere))
	{
		orbitPathFilter(
			spaceObject1Id,
			spaceObject2Id,
			spaceObject1,
			spaceObject2,
			boundingSphere,
			totalSimulationSeconds,
			nonCoplanarConjunctionTimes,
			maxNumNonCoplanarConjunctions,
			numberOfNonCoplanarConjunctions);
	}
	else
	{
		auto lastValue = -1;


		const unsigned short secondsCoveredByASingleBit = ceil(static_cast<double>(totalSimulationSeconds) / 64);

		const unsigned int maxIntervalSeconds = 5 * 60;
		unsigned int lastStartTime = 0;

		// 0 = Same or neighbor grid
		// 1 = No Conjunction

		const auto timeframeBits = collision->TimeBits;

		for (short bit = 0; bit < 64; bit++)
		{
			const unsigned int time = min(bit * secondsCoveredByASingleBit, totalSimulationSeconds);

			const unsigned short bitValue = (timeframeBits >> bit) & 1;
			if (bitValue == 1)
			{
				// Indicates new start
				if (lastValue == 0)
				{
					const float duration = time - lastStartTime;
					const unsigned int steps = (duration / static_cast<float>(maxIntervalSeconds)) + 0.5;
					for (unsigned int step = 1; step <= steps; step++)
					{
						const auto newEndTime = min(step * maxIntervalSeconds, time);
						const auto loc = atomicAdd(numberOfCoplanarConjunctions, 1);
						if (loc < maxNumCoplanarConjunctions)
						{
							coplanarConjunctionTimes[loc].StartTime = lastStartTime;
							coplanarConjunctionTimes[loc].SpaceObject1Id = spaceObject1Id;
							coplanarConjunctionTimes[loc].SpaceObject2Id = spaceObject2Id;
							coplanarConjunctionTimes[loc].EndTime = newEndTime;
							coplanarConjunctionTimes[loc].IsCoplanar = true;
						}
						lastStartTime = newEndTime;
					}
				}
			}
			else
			{
				if (lastValue != 0)
				{
					// Start of time span
					lastStartTime = time;
				}
			}

			lastValue = bitValue;
		}


		if (lastValue == 0)
		{
			const unsigned int time = totalSimulationSeconds;
			const float duration = time - lastStartTime;
			const unsigned int steps = (duration / static_cast<float>(maxIntervalSeconds)) + 0.5;
			//const unsigned int steps = ceil(duration / static_cast<float>(maxIntervalSeconds));
			for (unsigned int step = 1; step <= steps; step++)
			{
				const auto newEndTime = min(step * maxIntervalSeconds, time);
				const auto loc = atomicAdd(numberOfCoplanarConjunctions, 1);
				if (loc < maxNumCoplanarConjunctions)
				{
					coplanarConjunctionTimes[loc].StartTime = lastStartTime;
					coplanarConjunctionTimes[loc].SpaceObject1Id = spaceObject1Id;
					coplanarConjunctionTimes[loc].SpaceObject2Id = spaceObject2Id;
					coplanarConjunctionTimes[loc].EndTime = newEndTime;
					coplanarConjunctionTimes[loc].IsCoplanar = true;
				}
				lastStartTime = newEndTime;
			}
		}
	}
}
