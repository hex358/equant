#ifndef CONJUNCTION_DETECTION_CUDA_TUPLE_CUH
#define CONJUNCTION_DETECTION_CUDA_TUPLE_CUH

#include <cuda_runtime.h>

/// <summary>
/// Simple data structure to store two double values A and B
/// </summary>
struct Tuple
{
	__device__ Tuple(const double a, const double b)
		: A(a),
		  B(b)
	{
	}

    double A;
    double B;
};

#endif