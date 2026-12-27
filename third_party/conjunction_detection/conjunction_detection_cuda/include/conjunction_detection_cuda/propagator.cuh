#ifndef CONJUNCTION_DETECTION_CUDA_PROPAGATOR_CUH
#define CONJUNCTION_DETECTION_CUDA_PROPAGATOR_CUH

#include <utility>
#include "keplerian_coordinates.cuh"
#include "cartesian_coordinates.cuh"
#include "coplanar_conjunction.cuh"
#include "space_object_distance_pair.cuh"

#define EarthGravitationalConstant 3.986004418e5
#define PI 3.14159265358979323846
#define PITimes2 6.28318530717958647692
#define SolverContourIterations 10
#define SolverContourMaxPoints 8

struct CollisionHashtableItem;


/// <summary>
/// Data which is filled during the initalisation of the contour kepler solver for a space object.
/// The true anomaly can be calculated faster later on.
/// </summary>
struct ContourKeplerSolver
{
	double exp2R[SolverContourMaxPoints];
	double exp2I[SolverContourMaxPoints];
	double exp4R[SolverContourMaxPoints];
	double exp4I[SolverContourMaxPoints];
	double coshI[SolverContourMaxPoints];
	double sinhI[SolverContourMaxPoints];
	double ecosR[SolverContourMaxPoints];
	double esinR[SolverContourMaxPoints];
	double radius;
	double esinRadius;
	double ecosRadius;
	double eccentricity;
	double orbitPeriod;
	double futureMeanAnomalyBase;
	double timeSincePerigeePassage;
};

__device__ unsigned int max(unsigned int a, unsigned int b);
__device__ unsigned int min(unsigned int a, unsigned int b);

/// <summary>
/// Convert eccentric anomaly to true anomaly
/// </summary>
/// <param name="eccentricAnomaly">Eccentric anomaly</param>
/// <param name="eccentricity">Orbit ecentricity</param>
/// <returns>True anomaly</returns>
__device__  inline  double EccentricAnomaly2TrueAnomaly(const double eccentricAnomaly, const double eccentricity) {
    const double ce = cos(eccentricAnomaly);
    const double se = sin(eccentricAnomaly);

    const double sf = sqrt(1 - eccentricity * eccentricity) * se;
    const double cf = ce - eccentricity;
    return fmod(atan2(sf, cf), 2 * PI);
}

/// <summary>
/// Convert mean anomaly to true anomaly
/// </summary>
/// <param name="cks">Contour kepler solver</param>
/// <param name="meanAnomaly">Mean anomaly</param>
/// <returns>True anomaly f</returns>
__device__ inline  double TrueAnomalyFromMeanAnomaly(const ContourKeplerSolver& cks, const double meanAnomaly)
{
    double this_ell = meanAnomaly;

    double ft_gx2, ft_gx1, zR, zI, cosC, sinC, center, result;
    double fxR, fxI, ftmp, tmpcosh, tmpsinh, tmpcos, tmpsin;

    // Define contour center for each ell and precompute sin(center), cos(center)
    if (this_ell < PI)
        center = this_ell + cks.eccentricity / 2;
    else
        center = this_ell - cks.eccentricity / 2;

    sinC = sin(center);
    cosC = cos(center);
    result = center;

    // Accumulate Fourier coefficients
    // NB: we halve the range by symmetry, absorbing factor of 2 into ratio

    ///////////////
    // Separate out j = 0 piece, which is simpler

    // Compute z in real and imaginary parts (zI = 0 here)
    zR = center + cks.radius;

    // Compute e*sin(zR) from precomputed quantities
    tmpsin = sinC * cks.ecosRadius + cosC * cks.esinRadius; // sin(zR)

    // Compute f(z(x)) in real and imaginary parts (fxI = 0)
    fxR = zR - tmpsin - this_ell;

    // Fix: If fxr is 0 the following values will be inf and nan
    if (fxR == 0) {
        fxR = 1e-14;
    }

    // Add to array, with factor of 1/2 since an edge
    ft_gx2 = 0.5 / fxR;
    ft_gx1 = 0.5 / fxR;

    ///////////////
    // Compute for j = 1 to N_points
    // NB: j = jj+1
#pragma unroll
    for (std::size_t jj = 0; jj < SolverContourMaxPoints; jj++) {

        // Compute z in real and imaginary parts
        zR = center + cks.radius * cks.exp2R[jj];
        zI = cks.radius * cks.exp2I[jj];

        // Compute f(z(x)) in real and imaginary parts
        // can use precomputed cosh / sinh / cos / sin for this!
        tmpcosh = cks.coshI[jj]; // cosh(zI)
        tmpsinh = cks.sinhI[jj]; // sinh(zI)
        tmpsin = sinC * cks.ecosR[jj] + cosC * cks.esinR[jj]; // e sin(zR)
        tmpcos = cosC * cks.ecosR[jj] - sinC * cks.esinR[jj]; // e cos(zR)

        fxR = zR - tmpsin * tmpcosh - this_ell;
        fxI = zI - tmpcos * tmpsinh;

        // Compute 1/f(z) and append to array
        ftmp = fxR * fxR + fxI * fxI;
        fxR /= ftmp;
        fxI /= ftmp;

        ft_gx2 += (cks.exp4R[jj] * fxR + cks.exp4I[jj] * fxI);
        ft_gx1 += (cks.exp2R[jj] * fxR + cks.exp2I[jj] * fxI);
    }

    ///////////////
    // Separate out j = N_it piece, which is simpler

    // Compute z in real and imaginary parts (zI = 0 here)
    zR = center - cks.radius;

    // Compute sin(zR) from precomputed quantities
    tmpsin = sinC * cks.ecosRadius - cosC * cks.esinRadius; // sin(zR)

    // Compute f(z(x)) in real and imaginary parts (fxI = 0 here)
    fxR = zR - tmpsin - this_ell;

    // Fix: If fxr is 0 the following values will be inf and nan
    if (fxR == 0) {
        fxR = 1e-14;
    }

    // Add to sum, with 1/2 factor for edges
    ft_gx2 += 0.5 / fxR;
    ft_gx1 += -0.5 / fxR;

    const double eccentricAnomaly = result + cks.radius * ft_gx2 / ft_gx1;
    const double trueAnomaly = EccentricAnomaly2TrueAnomaly(eccentricAnomaly, cks.eccentricity);

    return trueAnomaly;
}

/// <summary>
/// Calculate mean anomaly from time
/// </summary>
/// <param name="cks">Contour kepler solver</param>
/// <param name="seconds">Seconds</param>
/// <returns>Mean anomaly</returns>
__device__ inline  double MeanAnomalyFromTime(const ContourKeplerSolver& cks, const double seconds)
{
    const double futureOrbitPeriod = cks.timeSincePerigeePassage + seconds;
    const double futureMeanAnomaly = cks.futureMeanAnomalyBase * futureOrbitPeriod;
    return futureMeanAnomaly;
}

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
	const unsigned int totalSamplesPerSpaceObject);

/// <summary>
/// Creates for each space object a kepler solver base that contains information such that
/// the true anomaly can be calculated faster later on
/// </summary>
/// <param name="spaceObjects">Space objects array</param>
/// <param name="numberOfSpaceObjects">Number of elements in the space object array</param>
/// <param name="solverBases">Target where the solver information are stored.</param>
/// <returns></returns>
__global__ void CreateKeplerSolverBasesKernel(
	const SpaceObjectOrbitInformation* spaceObjects,
	const unsigned int numberOfSpaceObjects,
	ContourKeplerSolver* solverBases
	);

#endif 
