#ifndef CONJUNCTION_DETECTION_CUDA_KEPLERIAN_COORDINATES_CUH
#define CONJUNCTION_DETECTION_CUDA_KEPLERIAN_COORDINATES_CUH

#include "cartesian_coordinates.cuh"

/// <summary>
/// Information about a space object
/// </summary>
struct SpaceObjectOrbitInformation {
    SpaceObjectOrbitInformation() = default;

    SpaceObjectOrbitInformation(
        const double sma,
        const double ecc,
        const double inc,
        const double raan,
        const double argP,
        const double f,
        const double constellationMeanAnomalyOffset,
        const double numberOfSatsInConstellation,
        const int constellationId) : Sma(sma),
        Ecc(ecc),
        Inc(inc),
        Raan(raan),
        ArgP(argP),
        F(f),
        ConstellationMeanAnomalyOffset(constellationMeanAnomalyOffset),
        NumberOfSatsInConstellation(numberOfSatsInConstellation),
        ConstellationId(constellationId) {};
   

    /// <summary>
    /// Semi Major Axis of the orbit in [km]
    /// </summary>
    double Sma;

    /// <summary>
    // Eccentricity of the orbit
    /// </summary>
    double Ecc;

    /// <summary>
    // Inclination of the orbit in [rad]
    /// </summary>
    double Inc;

    /// <summary>
    // Right ascension of the ascending node in [rad]
    /// </summary>
    double Raan;

    /// <summary>
    // Argument of perigee of the orbit in [rad]
    /// </summary>
    double ArgP;

    /// <summary>
    // True anomaly of the Satellite in [rad]
    /// </summary>
    double F;

    /// <summary>
    // Mean anomaly offset of the Satellite in a constellation [rad]
    /// </summary>
    double ConstellationMeanAnomalyOffset;

    /// <summary>
    // Number of sats in constellation
    /// </summary>
    int NumberOfSatsInConstellation;

    /// <summary>
    /// Id of the constellation
    /// </summary>
    int ConstellationId;
};


#endif 
