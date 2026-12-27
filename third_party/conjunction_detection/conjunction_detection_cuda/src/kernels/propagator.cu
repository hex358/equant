
#include "conjunction_detection_cuda/propagator.cuh"
#include <cmath>
#include <cstdio>
#include <device_launch_parameters.h>
#include "conjunction_detection_cuda/keplerian_coordinates.cuh"
#include "cuda_runtime.h"

/// <summary>
/// Calculate time of the space object at its true anomaly
/// </summary>
/// <param name="spaceObject">Space object</param>
/// <returns>Time in seconds</returns>
__device__ double timePropagation(const SpaceObjectOrbitInformation& spaceObject) {
	return sqrt(pow(spaceObject.Sma, 3) / EarthGravitationalConstant) *
		(2 * atan2(
			1.0,
			pow((sqrt((1 - spaceObject.Ecc) / (1 + spaceObject.Ecc)) *
				tan(spaceObject.F / 2)), -1)) -
			(spaceObject.Ecc * sqrt(1 - pow(spaceObject.Ecc, 2)) * sin(spaceObject.F)) /
			(1 + spaceObject.Ecc * cos(spaceObject.F))
			);
}

/// <summary>
/// Calculate orbit period
/// </summary>
/// <param name="semiMajorAxis">Semi major axis</param>
/// <returns>Orbit period</returns>
__device__ double calculateOrbitPeriod(const double semiMajorAxis) {
	return PITimes2 * sqrt(pow(semiMajorAxis, 3) / EarthGravitationalConstant);
}

__device__ inline void Solve(
	const double eccentricity,
	const double* inputMeanAnomalies,
	double* outputEccentricityAnomalies,
	const int numAnomalies,
	const unsigned long long anomalyOffsetSamplesToStartWith,
	const unsigned long long numberOfSpaceObjects,
	const unsigned long long anomalyOffsetSpaceObject) {

	// Solve Kepler's equation via the contour integration method of Philcox et al. (2021)
	// This uses techniques described in Ullisch (2020) to solve the `geometric goat problem'.
	// N_it specifies the number of grid-points.

	double exp2R[SolverContourMaxPoints];
	double exp2I[SolverContourMaxPoints];
	double exp4R[SolverContourMaxPoints];
	double exp4I[SolverContourMaxPoints];
	double coshI[SolverContourMaxPoints];
	double sinhI[SolverContourMaxPoints];
	double ecosR[SolverContourMaxPoints];
	double esinR[SolverContourMaxPoints];


	double ft_gx2, ft_gx1, this_ell, freq, zR, zI, cosC, sinC, esinRadius, ecosRadius, center, result;
	double fxR, fxI, ftmp, tmpcosh, tmpsinh, tmpcos, tmpsin;

	// Define sampling points (actually use one more than this)
	std::size_t N_it = SolverContourIterations;
	std::size_t N_fft = (N_it - 1) * 2;

	// Define contour radius
	double radius = eccentricity / 2;

	// Generate e^{ikx} sampling points and precompute real and imaginary parts
	double cf, sf;
#pragma unroll
	for (std::size_t jj = 0; jj < SolverContourMaxPoints; jj++) {
		// NB: j = jj+1
		freq = 2.0 * PI * (jj + 1) / N_fft;
		cf = cos(freq);
		sf = sin(freq);
		exp2R[jj] = cf;
		exp2I[jj] = sf;
		exp4R[jj] = cf * cf - sf * sf;
		exp4I[jj] = 2.0 * cf * sf;
		coshI[jj] = cosh(radius * exp2I[jj]);
		sinhI[jj] = sinh(radius * exp2I[jj]);
		ecosR[jj] = eccentricity * cos(radius * exp2R[jj]);
		esinR[jj] = eccentricity * sin(radius * exp2R[jj]);
	}

	// Precompute e sin(e/2) and e cos(e/2)
	esinRadius = eccentricity * sin(radius);
	ecosRadius = eccentricity * cos(radius);

	// Iterate over array of mean anomalies

	for (std::size_t i = 0; i < numAnomalies; i++) {
		const unsigned long long anomalyOffset = (anomalyOffsetSamplesToStartWith + i) * numberOfSpaceObjects + anomalyOffsetSpaceObject;



		/*if (anomalyOffset == 10000)
		{
			int x = 100;
		}*/

		this_ell = inputMeanAnomalies[anomalyOffset];

		// Define contour center for each ell and precompute sin(center), cos(center)
		if (this_ell < PI)
			center = this_ell + eccentricity / 2;
		else
			center = this_ell - eccentricity / 2;

		sinC = sin(center);
		cosC = cos(center);
		result = center;

		// Accumulate Fourier coefficients
		// NB: we halve the range by symmetry, absorbing factor of 2 into ratio

		///////////////
		// Separate out j = 0 piece, which is simpler

		// Compute z in real and imaginary parts (zI = 0 here)
		zR = center + radius;

		// Compute e*sin(zR) from precomputed quantities
		tmpsin = sinC * ecosRadius + cosC * esinRadius; // sin(zR)

		// Compute f(z(x)) in real and imaginary parts (fxI = 0)
		fxR = zR - tmpsin - this_ell;

		// Add to array, with factor of 1/2 since an edge
		ft_gx2 = 0.5 / fxR;
		ft_gx1 = 0.5 / fxR;

		///////////////
		// Compute for j = 1 to N_points
		// NB: j = jj+1
#pragma unroll
		for (std::size_t jj = 0; jj < SolverContourMaxPoints; jj++) {

			// Compute z in real and imaginary parts
			zR = center + radius * exp2R[jj];
			zI = radius * exp2I[jj];

			// Compute f(z(x)) in real and imaginary parts
			// can use precomputed cosh / sinh / cos / sin for this!
			tmpcosh = coshI[jj]; // cosh(zI)
			tmpsinh = sinhI[jj]; // sinh(zI)
			tmpsin = sinC * ecosR[jj] + cosC * esinR[jj]; // e sin(zR)
			tmpcos = cosC * ecosR[jj] - sinC * esinR[jj]; // e cos(zR)

			fxR = zR - tmpsin * tmpcosh - this_ell;
			fxI = zI - tmpcos * tmpsinh;

			// Compute 1/f(z) and append to array
			ftmp = fxR * fxR + fxI * fxI;
			fxR /= ftmp;
			fxI /= ftmp;

			ft_gx2 += (exp4R[jj] * fxR + exp4I[jj] * fxI);
			ft_gx1 += (exp2R[jj] * fxR + exp2I[jj] * fxI);
		}

		///////////////
		// Separate out j = N_it piece, which is simpler

		// Compute z in real and imaginary parts (zI = 0 here)
		zR = center - radius;

		// Compute sin(zR) from precomputed quantities
		tmpsin = sinC * ecosRadius - cosC * esinRadius; // sin(zR)

		// Compute f(z(x)) in real and imaginary parts (fxI = 0 here)
		fxR = zR - tmpsin - this_ell;

		// Fix: If fxr is 0 the following values will be inf and nan
		if (fxR == 0) {
			fxR = 1e-14;
		}

		// Add to sum, with 1/2 factor for edges
		ft_gx2 += 0.5 / fxR;
		ft_gx1 += -0.5 / fxR;


		const double eccentricAnomaly = result + radius * ft_gx2 / ft_gx1;
		const double trueAnomaly = EccentricAnomaly2TrueAnomaly(eccentricAnomaly, eccentricity);

		/*if (anomalyOffset == 619369)
		{
			printf("Called %llu %llu %llu %llu %f \n", anomalyOffsetSamplesToStartWith, i, numberOfSpaceObjects, anomalyOffsetSpaceObject, trueAnomaly);
			int x = 0;
		}
		*/
		///////////////
		// Compute E(ell)
		outputEccentricityAnomalies[anomalyOffset] = trueAnomaly;
	}
}

__device__ inline void Mean2TrueAnomaly(
	const double eccentricity,
	double* inputMeanAnomalies,
	double* outputTrueAnomalies,
	const unsigned int numInputAnomalies,
	const  unsigned long long anomalyOffsetSamplesToStartWith,
	const  unsigned long long numberOfSpaceObjects,
	const  unsigned long long anomalyOffsetSpaceObject) {

	Solve(eccentricity,
		inputMeanAnomalies,
		outputTrueAnomalies,
		numInputAnomalies,
		anomalyOffsetSamplesToStartWith,
		numberOfSpaceObjects,
		anomalyOffsetSpaceObject
	);
}




/// <summary>
/// Creates a kepler solver base for a single space object
/// </summary>
/// <param name="spaceObject">Space object</param>
/// <returns>Kepler solver base</returns>
__device__ ContourKeplerSolver CreateKeplerSolverBase(const SpaceObjectOrbitInformation& spaceObject)
{
	ContourKeplerSolver contourData;
	contourData.eccentricity = spaceObject.Ecc;

	contourData.orbitPeriod = calculateOrbitPeriod(spaceObject.Sma);
	contourData.futureMeanAnomalyBase = PITimes2 / contourData.orbitPeriod;
	contourData.timeSincePerigeePassage = timePropagation(spaceObject);

	// Define sampling points (actually use one more than this)
	std::size_t N_it = SolverContourIterations;
	std::size_t N_fft = (N_it - 1) * 2;

	// Define contour radius
	contourData.radius = contourData.eccentricity / 2;

#pragma unroll
	for (std::size_t jj = 0; jj < SolverContourMaxPoints; jj++) {
		// NB: j = jj+1
		const double freq = 2.0 * PI * (jj + 1) / N_fft;
		double cf = cos(freq);
		double sf = sin(freq);
		contourData.exp2R[jj] = cf;
		contourData.exp2I[jj] = sf;
		contourData.exp4R[jj] = cf * cf - sf * sf;
		contourData.exp4I[jj] = 2.0 * cf * sf;
		contourData.coshI[jj] = cosh(contourData.radius * contourData.exp2I[jj]);
		contourData.sinhI[jj] = sinh(contourData.radius * contourData.exp2I[jj]);
		contourData.ecosR[jj] = contourData.eccentricity * cos(contourData.radius * contourData.exp2R[jj]);
		contourData.esinR[jj] = contourData.eccentricity * sin(contourData.radius * contourData.exp2R[jj]);
	}

	// Precompute e sin(e/2) and e cos(e/2)
	contourData.esinRadius = contourData.eccentricity * sin(contourData.radius);
	contourData.ecosRadius = contourData.eccentricity * cos(contourData.radius);

	return contourData;
}

/// <summary>
/// Creates a kepler solver base that is used to propapagte objects
/// </summary>
/// <param name="spaceObjects">Space objects array</param>
/// <param name="numberOfSpaceObjects">Max number of elements in space object array</param>
/// <param name="solverBases">Array to store a kepler base for each space object</param>
/// <returns></returns>
__global__ void CreateKeplerSolverBasesKernel(
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numberOfSpaceObjects,
	ContourKeplerSolver* solverBases
)
{
	const unsigned int threadId = blockIdx.x * blockDim.x + threadIdx.x;

	if (threadId >= numberOfSpaceObjects)
		return;

	solverBases[threadId] = CreateKeplerSolverBase(spaceObjects[threadId]);
}


/// <summary>
/// Calculates the true anomaly for a timespan at a given sampling rate
/// Anomalies array structure:
/// | Sat1Sample1 | Sat1Sample2 | Sat1SampleN | Sat2Sample1 | Sat2Sample2 | Sat2SampleN | SatNSample1 | SatNSample2 | SatNSampleN |
/// </summary>
/// <param name="spaceObjects">Array of space objects</param>
/// <param name="numberOfSpaceObjects">Number of space objects = size of spaceObjects</param>
/// <param name="threadsPerSpaceObject">How many threads work on a single space object</param>
/// <param name="samplesPerSpaceObject">How many samples to take from a single space object</param>
/// <param name="secondsPerPropagationSample">How many seconds equal one sample</param>
/// <param name="propagationSamplesPerThread">How many samples should a single thread calculate</param>
/// <param name="globalTimeOffsetSample">Offset to a later point in time. Does not affect anomaly position</param>
/// <param name="anomalies">Anomaly array (Output)</param>
/// <returns></returns>
__global__ void
PropagateKernel(
	const ContourKeplerSolver* keplerSolver,
	const unsigned int numberOfSpaceObjects,
	const unsigned int samplesPerSpaceObject,
	const float secondsPerPropagationSample,
	const unsigned int propagationSamplesPerThread,
	const unsigned int globalTimeOffsetSample,
	double* anomalies,
	const unsigned int threads,
	const unsigned int totalSamplesPerSpaceObject) {

	const unsigned int threadId = blockIdx.x * blockDim.x + threadIdx.x;

	if (threadId >= threads)
		return;

	for (unsigned long long i = 0; i < propagationSamplesPerThread; i++)
	{
		const unsigned long long offset = (threadId + i * threads);
		const unsigned long long spaceObjectIdx = offset % numberOfSpaceObjects;
		const unsigned long long sampleIdx = offset / numberOfSpaceObjects;
		const unsigned int absoluteSample = (globalTimeOffsetSample + sampleIdx);

		if (sampleIdx >= samplesPerSpaceObject || absoluteSample >= totalSamplesPerSpaceObject)
			break;

		const unsigned long long anomalyIdx =
			static_cast<long long>(numberOfSpaceObjects) *
			static_cast<long long>(sampleIdx) +
			static_cast<long long>(spaceObjectIdx);

		auto solver = keplerSolver[spaceObjectIdx];
		const double futureSecond = absoluteSample * secondsPerPropagationSample;
		const double meanAnomaly = MeanAnomalyFromTime(solver, futureSecond);
		const double trueAnomaly = TrueAnomalyFromMeanAnomaly(solver, meanAnomaly);

		anomalies[anomalyIdx] = trueAnomaly;
	}
}
