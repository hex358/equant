#ifndef CONJUNCTION_DETECTION_CUDA_VECTOR3_CUH
#define CONJUNCTION_DETECTION_CUDA_VECTOR3_CUH

#include <cuda_runtime.h>

/// <summary>
/// Simple 3d vector
/// </summary>
struct Vector
{
	__device__ Vector(const double x, const double y, const double z)
		: X(x),
		Y(y),
		Z(z)
	{
	}

	double X;
	double Y;
	double Z;
};

#endif