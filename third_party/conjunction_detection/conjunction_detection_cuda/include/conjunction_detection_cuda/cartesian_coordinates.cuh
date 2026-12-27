#ifndef CONJUNCTION_DETECTION_CUDA_CARTESIAN_COORDINATES_CUH
#define CONJUNCTION_DETECTION_CUDA_CARTESIAN_COORDINATES_CUH

#include <cuda_runtime.h>

/// <summary>
/// Cartesian coordinates
/// </summary>
struct CartesianCoordinates {
    CartesianCoordinates() = default;
    __device__ CartesianCoordinates(const float x, const float y, const float z) : X(x), Y(y), Z(z) {}

    /// <summary>
    /// X Position in cartesian coordinate system
    /// </summary>
    float X;

    /// <summary>
    /// Y Position in cartesian coordinate system
    /// </summary>
    float Y;
  
    /// <summary>
    /// Z Position in cartesian coordinate system
    /// </summary>
    float Z;
};

/// <summary>
/// Cartesian coordinates including velocity informations
/// </summary>
struct CartesianVelocityCoordinates : public CartesianCoordinates {  
    CartesianVelocityCoordinates() = default;
    __device__ CartesianVelocityCoordinates(const float x, const float y, const float z, const float vx, const float vy, const float vz) : CartesianCoordinates(x, y, z), VX(vx), VY(vy), VZ(vz) {}

    /// <summary>
    // Velocity at X Position in cartesian coordinate system
    /// </summary>
    float VX;

    /// <summary>
    // Velocity at Y Position in cartesian coordinate system
    /// </summary>
    float VY;

    /// <summary>
    // Velocity at Z Position in cartesian coordinate system
    /// </summary>
    float VZ;
};

#endif 
